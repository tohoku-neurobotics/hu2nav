# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


"""Launch Isaac Sim Simulator first."""

import argparse
import sys
import math

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip


# add argparse arguments
parser = argparse.ArgumentParser(description="Train a hierarchical RL agent for humanoid social navigation.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument("--video_interval", type=int, default=2000, help="Interval between video recordings (in steps).")
parser.add_argument("--num_envs", type=int, default=128, help="Number of environments to simulate.")
# VAIMP-Nav-Distill-v0
parser.add_argument("--task", type=str, default="VAIMP-Nav-MultiGait-Distill-v0", help="Name of task, w/o Distill.")
parser.add_argument("--gait", type=str, default="walk", choices=["walk", "run"],
                    help="Locomotion gait at or above the rotation threshold (below it, turn in place).")
parser.add_argument("--seed", type=int, default=1, help="Seed used for the environment")
parser.add_argument("--max_iterations", type=int, default=6000, help="RL Policy training iterations.")
parser.add_argument("--nav_warm_start", action="store_true", default=True, help="Load pre-trained navigation policy as warm-start.")

# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()

# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Check for minimum supported RSL-RL version."""

import importlib.metadata as metadata
import platform

from packaging import version

# check minimum supported rsl-rl version
RSL_RL_VERSION = "3.0.1"
installed_version = metadata.version("rsl-rl-lib")
if version.parse(installed_version) < version.parse(RSL_RL_VERSION):
    if platform.system() == "Windows":
        cmd = [r".\isaaclab.bat", "-p", "-m", "pip", "install", f"rsl-rl-lib=={RSL_RL_VERSION}"]
    else:
        cmd = ["./isaaclab.sh", "-p", "-m", "pip", "install", f"rsl-rl-lib=={RSL_RL_VERSION}"]
    print(
        f"Please install the correct version of RSL-RL.\nExisting version is: '{installed_version}'"
        f" and required version is: '{RSL_RL_VERSION}'.\nTo install the correct version, run:"
        f"\n\n\t{' '.join(cmd)}\n"
    )
    exit(1)

"""Rest everything follows."""

import gymnasium as gym
import os
import torch
from datetime import datetime
import numpy as np
from collections import deque
import time

from rsl_rl.utils import check_nan

from learn.runners import OnPolicyRunnerLoco, DistillationRunnerLoco
from learn.env_wrapper import LocoEnvWrapper, gait_view_indices

from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.dict import print_dict

from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, handle_deprecated_rsl_rl_cfg

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils.hydra import hydra_task_config

import humanoid.tasks  # noqa: F401

from policy.on_policy_runner_humanoid_lidar import OnPolicyRunnerHumanoid
from environment.env_wrapper import MultiEnvManager

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False

# navigation period is 0.2s and locomotion period is 0.02s, so 0.2/0.02=20 locomotion observations are used
N_LOCO = 10  
# time_step and init robot pose refers to environment/env.py
NAV_TIME_STEP = 0.2
OFFSET_X = 4.0
HIDDEN_SIZE = 256
# below this navigation linear velocity command, the locomotion policy turns in place with zero linear
# velocity, because low-speed rotation while walking is unsafe for hardware (feet self-collision)
ROTATION_LINEAR_VEL_THRESHOLD = 0.3
# motion primitive ids in VAIMP-Nav-MultiGait-Distill-v0
WALK_PRIM_ID = 0
RUN_PRIM_ID = 1
TURN_LEFT_PRIM_ID = 2
TURN_RIGHT_PRIM_ID = 3
MOVING_PRIM_ID = {"walk": WALK_PRIM_ID, "run": RUN_PRIM_ID}[args_cli.gait]

def select_gait(commands_nav):
    """(vx, vy, wz) navigation commands -> locomotion commands and motion primitive (gait) ids."""
    use_turn = commands_nav[:, 0] < ROTATION_LINEAR_VEL_THRESHOLD
    commands_loco = commands_nav.clone()
    commands_loco[use_turn, 0] = 0.0
    turn_prim_ids = torch.where(commands_loco[:, 2] < 0.0, TURN_RIGHT_PRIM_ID, TURN_LEFT_PRIM_ID)
    prim_ids = torch.where(use_turn, turn_prim_ids, MOVING_PRIM_ID)
    return commands_loco, prim_ids

def get_student_hidden_state(runner):
    hidden_states = runner.alg.student.get_hidden_state()
    if hidden_states is None:
        return torch.zeros(args_cli.num_envs, HIDDEN_SIZE, device=args_cli.device)
    return hidden_states[0].squeeze(0)

def quadruped_w_2_init(robot_global_pose_isaac, init_quadruped_pose_w):
    dx = robot_global_pose_isaac[:, 0] - init_quadruped_pose_w[:, 0]
    dy = robot_global_pose_isaac[:, 1] - init_quadruped_pose_w[:, 1]
    c_theta = torch.cos(init_quadruped_pose_w[:, 2])
    s_theta = torch.sin(init_quadruped_pose_w[:, 2])
    x = dy * s_theta + dx * c_theta
    y = dy * c_theta - dx * s_theta
    theta = robot_global_pose_isaac[:, 2] - init_quadruped_pose_w[:, 2]
    theta[theta < -math.pi] += (math.pi * 2.0)
    theta[theta > math.pi] -= (math.pi * 2.0)
    return torch.stack([x, y, theta], dim=1)

def compute_init_quadruped_pose_w(robot_global_pose_isaac):
    init_x = robot_global_pose_isaac[:, 0] + OFFSET_X * torch.cos(robot_global_pose_isaac[:, 2])
    init_y = robot_global_pose_isaac[:, 1] + OFFSET_X * torch.sin(robot_global_pose_isaac[:, 2])
    return torch.stack([init_x, init_y, robot_global_pose_isaac[:, 2]], dim=1)

@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlOnPolicyRunnerCfg):

    run_date_and_time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    # *********************** locomotion ***********************
    # override configurations with non-hydra CLI arguments
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    agent_cfg.max_iterations = (
        args_cli.max_iterations if args_cli.max_iterations is not None else agent_cfg.max_iterations
    )

    # handle deprecated configurations
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, installed_version)

    # set the environment seed
    # note: certain randomizations occur in the environment initialization so we set the seed here
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    # specify directory for logging experiments
    log_root_path_loco = os.path.join("logs", "loco", agent_cfg.experiment_name)
    log_root_path_loco = os.path.abspath(log_root_path_loco)
    print(f"[INFO] Logging locomotion experiment in directory: {log_root_path_loco}")
    log_dir_loco = os.path.join(log_root_path_loco, run_date_and_time)

    # set the log directory for the environment (works for all environment types)
    env_cfg.log_dir = log_dir_loco
    # create isaac environment
    env_loco = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env_loco.unwrapped, DirectMARLEnv):
        env_loco = multi_agent_to_single_agent(env_loco)
            
    # wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir_loco, "videos", "train"),
            "step_trigger": lambda step: step % args_cli.video_interval == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env_loco = gym.wrappers.RecordVideo(env_loco, **video_kwargs)

    env_loco = LocoEnvWrapper(env_loco, clip_actions=agent_cfg.clip_actions)
    runner_loco = DistillationRunnerLoco(env_loco, agent_cfg.to_dict(), device=agent_cfg.device)

    # *************** keep this checkpoint and do not remove ***********************
    # walk-only teacher-student policies used before the multi-gait policy, in logs/rsl_rl/vaimp_distill
    # teacher_student_load_run = '2026-05-02_10-50-02'
    # teacher_student_load_checkpoint = 'model_11600.pt'  # walk original
    # teacher_student_load_run = '2026-08-29_08-15-37_run_no_mask_1_0'
    # teacher_student_load_checkpoint = 'model_14980.pt'
    # teacher_student_load_run = '2026-09-03_07-09-58'
    # teacher_student_load_checkpoint = 'model_14960.pt'
    # teacher_student_load_run = '2026-09-18_21-40-56_global_mask_v1'  # global mask walk v1,
    # teacher_student_load_checkpoint = 'model_14920.pt'
    # *************** keep this checkpoint and do not remove ***********************

    # pre-trained multi-gait (walk, run, turn left, turn right) teacher and student policy without terrain observation
    teacher_student_policy_root_path = os.path.join("logs", "rsl_rl", "vaimp_multigait_distill")
    # TODO: set after training VAIMP-MultiGait-v0 and VAIMP-MultiGait-Distill-v0
    teacher_student_load_run = ''
    teacher_student_load_checkpoint = ''
    teacher_student_checkpoint = os.path.join(teacher_student_policy_root_path, teacher_student_load_run, teacher_student_load_checkpoint)
    if not os.path.isfile(teacher_student_checkpoint):
        raise FileNotFoundError(f"Multi-gait teacher-student checkpoint not found: '{teacher_student_checkpoint}'")
    print(f"[INFO] Loading pre-trained multi-gait teacher-student model checkpoint from: {teacher_student_checkpoint}")
    runner_loco.load(teacher_student_checkpoint)
    policy_loco = runner_loco.get_inference_policy(device=args_cli.device)
    print(f"[INFO] Gait at or above {ROTATION_LINEAR_VEL_THRESHOLD} m/s: {args_cli.gait}, below: turn in place")

    # the navigation policy sees the locomotion observation without the gait block
    # (motion primitive one-hot + motionless flag), so it does not depend on the gait
    num_motion_prims = env_loco.unwrapped.motion_prim.num_motion_prims
    policy_gait_start = 3 + 3 + env_cfg.num_joints + env_cfg.num_joints + 3  # after the 3 velocity commands
    humanoid_obs_indices = gait_view_indices(env_cfg.observation_space, policy_gait_start, num_motion_prims, None).to(args_cli.device)
    humanoid_shape = (len(humanoid_obs_indices),)
    # write git state to logs
    runner_loco.add_git_repo_to_log(__file__)
    # *********************** locomotion ***********************


    # *********************** navigation ***********************
    env_nav = MultiEnvManager(seed=args_cli.seed, num_envs=args_cli.num_envs)
    # specify directory for logging experiments
    log_root_path_nav = os.path.join("logs", "nav", "humanoid_lidar")
    log_root_path_nav = os.path.abspath(log_root_path_nav)
    print(f"[INFO] Logging navigation experiment in directory: {log_root_path_nav}")
    log_dir_nav = os.path.join(log_root_path_nav, run_date_and_time)
    # create runner
    runner_nav = OnPolicyRunnerHumanoid(env_nav, (humanoid_shape[0] + HIDDEN_SIZE,), log_dir=log_dir_nav, 
                                        device=args_cli.device, seed=args_cli.seed)
    if args_cli.nav_warm_start:
        nav_warm_start_path = "./logs/run_xxx/crowd_navigation_lidar/2026-06-26_11-13-55/model_2580.pt"
        print('[INFO] Loading pre-trained navigation policy:', nav_warm_start_path)
        runner_nav.load_warm_start(nav_warm_start_path)
    else:
        nav_path = "./logs/nav/humanoid_lidar/2026-03-25_08-03-31/model_220.pt"
        print('[INFO] Loading re-trained navigation policy:', nav_path)
        runner_nav.load(nav_path)
    # *********************** navigation ***********************


    # *********************** co-train locomotion and navigation ***********************
    obs_dict_loco, extras_loco = env_loco.reset()
    robot_global_pose_isaac = extras_loco['robot_pose'].clone()
    init_quadruped_pose_w = compute_init_quadruped_pose_w(robot_global_pose_isaac)
    global_quadruped_pose_nav = quadruped_w_2_init(robot_global_pose_isaac, init_quadruped_pose_w)
  
    # zero commands at reset: turn-in-place gait, standing still
    prim_ids = torch.full((args_cli.num_envs,), TURN_LEFT_PRIM_ID, dtype=torch.long, device=args_cli.device)
    env_loco.unwrapped.set_commands(torch.zeros(args_cli.num_envs, 3, device=args_cli.device), prim_ids)
    obs_dict_loco = env_loco.get_observations().to(args_cli.device)
    humanoid_hidden_states = get_student_hidden_state(runner_loco)
    humanoid_obs = obs_dict_loco['policy'][:, humanoid_obs_indices]

    obs_dict_nav, _ = runner_nav.env.reset()

    runner_nav.alg.actor_critic.train() # switch to train mode (for dropout for example)
    lidar = obs_dict_nav['lidar']
    goal_action = obs_dict_nav['goal_action']
    robot_state = obs_dict_nav['robot']
    obstacle_states = obs_dict_nav['obstacles']
    previous_robot_state = obs_dict_nav['robot']
    previous_obstacle_states = obs_dict_nav['obstacles']
    humanoid = torch.cat((humanoid_obs, humanoid_hidden_states), dim=-1)
    lidar = torch.from_numpy(lidar).to(args_cli.device).float()
    goal_action = torch.from_numpy(goal_action).to(args_cli.device).float()
    robot_state = torch.from_numpy(robot_state).to(args_cli.device).float()
    obstacle_states = torch.from_numpy(obstacle_states).to(args_cli.device).float()
    previous_robot_state = torch.from_numpy(previous_robot_state).to(args_cli.device).float()
    previous_obstacle_states = torch.from_numpy(previous_obstacle_states).to(args_cli.device).float()
    
    rewbuffer = deque(maxlen=100)
    lenbuffer = deque(maxlen=100)
    cur_reward_sum = torch.zeros(args_cli.num_envs, dtype=torch.float, device=args_cli.device)
    cur_episode_length = torch.zeros(args_cli.num_envs, dtype=torch.float, device=args_cli.device)

    start_it = runner_nav.current_learning_iteration
    total_it = runner_nav.current_learning_iteration + args_cli.max_iterations

    for it in range(start_it, total_it):
        start_collect = time.time()
        success_env_ids = []
        collison_env_ids = []
        out_area_env_ids = []
        timeout_env_ids = []
        fall_env_ids = []
        with torch.inference_mode():
            # Rollout nav
            for i in range(runner_nav.num_steps_per_env):
                # sample action from navigation policy, and use it to update the commands for locomotion policy
                actions_nav = runner_nav.alg.act(humanoid, lidar, goal_action, robot_state, obstacle_states, 
                                                 previous_robot_state, previous_obstacle_states)
                actions_nav_tensor = torch.from_numpy(actions_nav).to(args_cli.device)
                zeros = torch.zeros(actions_nav_tensor.shape[0], 1, device=args_cli.device)
                # insert a zero column into actions_nav_tensor because the y-direction velocity command is always zero
                commands_nav = torch.cat((actions_nav_tensor[:, :1], zeros, actions_nav_tensor[:, 1:]), dim=1)
                # low linear velocity: turn in place with zero linear velocity, otherwise walk or run
                commands_for_loco, prim_ids = select_gait(commands_nav)
                # set velocity commands and gaits in the env and refresh the observations
                env_loco.unwrapped.set_commands(commands_for_loco, prim_ids)
                obs_dict_loco = env_loco.get_observations().to(args_cli.device)
                # **************************** Rollout loco ****************************
                terminateds_humanoid = torch.zeros(args_cli.num_envs, dtype=torch.bool, device=args_cli.device)
                truncateds_humanoid = torch.zeros(args_cli.num_envs, dtype=torch.bool, device=args_cli.device)
                rewards_loco_sum = torch.zeros(args_cli.num_envs, dtype=torch.bool, device=args_cli.device)
                for j in range(N_LOCO):
                    actions_loco = policy_loco(obs_dict_loco)

                    # Step the environment
                    obs_dict_loco, rewards_loco, terminateds_loco, truncateds_loco, extras_loco = \
                        env_loco.step(actions_loco.to(args_cli.device))
                    # Check for NaN values from the environment
                    if runner_loco.cfg.get("check_for_nan", True):
                        check_nan(obs_dict_loco, rewards_loco, terminateds_loco | truncateds_loco)
                    # Move to device
                    obs_dict_loco, rewards_loco, terminateds_loco, truncateds_loco = (
                        obs_dict_loco.to(args_cli.device), 
                        rewards_loco.to(args_cli.device), 
                        terminateds_loco.to(args_cli.device),
                        truncateds_loco.to(args_cli.device)
                        )
                    rewards_loco_sum = rewards_loco_sum + rewards_loco

                    terminateds_humanoid = terminateds_humanoid | terminateds_loco
                    truncateds_humanoid = truncateds_humanoid | truncateds_loco
                    dones_humanoid = terminateds_humanoid | truncateds_humanoid
                    indices_dones_humanoid = torch.where(dones_humanoid)[0].tolist()
                    # if any dones during N_LOCO steps, zero their commands until the next navigation step
                    dones_loco = terminateds_loco | truncateds_loco
                    if torch.any(dones_loco):
                        policy_loco.reset(dones_loco)
                        commands_for_loco[dones_humanoid, :] = 0.0
                        env_loco.unwrapped.set_commands(commands_for_loco, prim_ids)
                        obs_dict_loco = env_loco.get_observations().to(args_cli.device)

                    humanoid_hidden_states = get_student_hidden_state(runner_loco)
                    humanoid_obs = obs_dict_loco['policy'][:, humanoid_obs_indices]
                robot_global_pose_isaac = extras_loco['robot_pose'].clone()
                if len(indices_dones_humanoid) > 0:
                    init_quadruped_pose_w[indices_dones_humanoid, :] = compute_init_quadruped_pose_w(robot_global_pose_isaac[indices_dones_humanoid, :])
                    global_quadruped_pose_nav[indices_dones_humanoid, :] = quadruped_w_2_init(robot_global_pose_isaac[indices_dones_humanoid, :],
                                                                                              init_quadruped_pose_w[indices_dones_humanoid, :])
                    
                global_quadruped_pose_nav_new = quadruped_w_2_init(robot_global_pose_isaac, init_quadruped_pose_w)
                nav_dx = global_quadruped_pose_nav_new[:, 0] - global_quadruped_pose_nav[:, 0]
                nav_dy = global_quadruped_pose_nav_new[:, 1] - global_quadruped_pose_nav[:, 1]
                nav_dtheta = global_quadruped_pose_nav_new[:, 2] - global_quadruped_pose_nav[:, 2]
                nav_dtheta[nav_dtheta < -math.pi] += (math.pi * 2.0)
                nav_dtheta[nav_dtheta > math.pi] -= (math.pi * 2.0)
                # linear_v, angular_v, x, y, yaw, terminate_humanoid, truncate_humanoid
                actions_nav_tensor_update = torch.zeros(args_cli.num_envs, 7, dtype=torch.float32, device=args_cli.device)
                actions_nav_tensor_update[:, 0] = torch.sqrt(nav_dx ** 2 + nav_dy ** 2) / NAV_TIME_STEP  # linear v
                actions_nav_tensor_update[:, 1] = nav_dtheta / NAV_TIME_STEP    # angular v
                actions_nav_tensor_update[:, 2:5] = global_quadruped_pose_nav_new.clone()
                actions_nav_tensor_update[:, 5] = terminateds_humanoid.float()
                actions_nav_tensor_update[:, 6] = truncateds_humanoid.float()
                
                global_quadruped_pose_nav = global_quadruped_pose_nav_new.clone()
                actions_nav_update = actions_nav_tensor_update.detach().cpu().numpy()
                # **************************** Rollout loco ****************************

                # **************************** Rollout nav ****************************
                obs_dict_nav, rewards_nav, terminateds_nav, truncateds_nav, infos_nav = runner_nav.env.step(actions_nav_update)
                
                previous_robot_state = robot_state.cpu().numpy()
                previous_obstacle_states = obstacle_states.cpu().numpy()

                lidar = obs_dict_nav['lidar']
                goal_action = obs_dict_nav['goal_action']
                robot_state = obs_dict_nav['robot']
                obstacle_states = obs_dict_nav['obstacles']

                # if navigation envs are done, the locomotion envs should be also reset
                reset_mask_nav = np.logical_or(terminateds_nav, truncateds_nav)
                reset_indices_nav = np.where(reset_mask_nav)[0]
                if len(reset_indices_nav) > 0:
                    init_quadruped_pose_w[reset_indices_nav, :] = compute_init_quadruped_pose_w(robot_global_pose_isaac[reset_indices_nav, :])
                    global_quadruped_pose_nav[reset_indices_nav, :] = quadruped_w_2_init(robot_global_pose_isaac[reset_indices_nav, :],
                                                                                         init_quadruped_pose_w[reset_indices_nav, :])
                    previous_robot_state[reset_indices_nav] = robot_state[reset_indices_nav]
                    previous_obstacle_states[reset_indices_nav] = obstacle_states[reset_indices_nav]

                # update nav terminations    
                humanoid = torch.cat((humanoid_obs, humanoid_hidden_states), dim=-1)
                lidar = torch.from_numpy(lidar).to(args_cli.device).float()
                goal_action = torch.from_numpy(goal_action).to(args_cli.device).float()
                robot_state = torch.from_numpy(robot_state).to(args_cli.device).float()
                obstacle_states = torch.from_numpy(obstacle_states).to(args_cli.device).float()
                previous_robot_state = torch.from_numpy(previous_robot_state).to(args_cli.device).float()
                previous_obstacle_states = torch.from_numpy(previous_obstacle_states).to(args_cli.device).float()
                rewards_nav = torch.from_numpy(rewards_nav).to(args_cli.device).float()
                terminateds_nav = torch.from_numpy(terminateds_nav).to(args_cli.device).float()
                # rewards_nav = rewards_nav + rewards_loco_sum * 0.01
                
                runner_nav.alg.process_env_step(rewards_nav, terminateds_nav, infos_nav)

                success_env_ids_temp = np.where(infos_nav['success'])[0]
                collision_env_ids_temp = np.where(infos_nav['collision'])[0]
                out_area_env_ids_temp = np.where(infos_nav['out_area'])[0]
                timeout_env_ids_temp = np.where(infos_nav['timeout'])[0]
                # fall_env_ids_temp = np.where(infos_nav['fall'])[0]
                if 'fall' in infos_nav:
                    # Only consider environments that actually reported 'fall' this step
                    valid_mask = infos_nav['_fall']
                    fall_env_ids_temp = np.where(infos_nav['fall'] & valid_mask)[0]
                else:
                    fall_env_ids_temp = np.array([], dtype=int)

                # print("Available keys in infos_nav:", infos_nav.keys())
                
                for ids_temp in fall_env_ids_temp:
                    if (ids_temp not in success_env_ids) and (ids_temp not in collison_env_ids) and \
                        (ids_temp not in timeout_env_ids) and (ids_temp not in out_area_env_ids):
                        fall_env_ids.append(ids_temp)
                for ids_temp in collision_env_ids_temp:
                    if (ids_temp not in success_env_ids) and (ids_temp not in collison_env_ids) and \
                        (ids_temp not in timeout_env_ids) and (ids_temp not in out_area_env_ids):
                        collison_env_ids.append(ids_temp)
                for ids_temp in out_area_env_ids_temp:
                    if (ids_temp not in success_env_ids) and (ids_temp not in collison_env_ids) and \
                        (ids_temp not in timeout_env_ids) and (ids_temp not in out_area_env_ids):
                        out_area_env_ids.append(ids_temp)
                for ids_temp in timeout_env_ids_temp:
                    if (ids_temp not in success_env_ids) and (ids_temp not in collison_env_ids) and \
                        (ids_temp not in timeout_env_ids) and (ids_temp not in out_area_env_ids):
                        timeout_env_ids.append(ids_temp)
                
                for ids_temp in success_env_ids_temp:
                    if (ids_temp not in success_env_ids) and (ids_temp not in collison_env_ids) and \
                        (ids_temp not in timeout_env_ids) and (ids_temp not in out_area_env_ids):
                        success_env_ids.append(ids_temp)

                if runner_nav.log_dir is not None:
                    cur_reward_sum += rewards_nav
                    cur_episode_length += 1
                    new_ids = reset_mask_nav.nonzero()[0]
                    rewbuffer.extend(cur_reward_sum[new_ids].cpu().numpy().tolist())
                    lenbuffer.extend(cur_episode_length[new_ids].cpu().numpy().tolist())
                    cur_reward_sum[new_ids] = 0
                    cur_episode_length[new_ids] = 0

            stop_collect = time.time()
            collect_time = stop_collect - start_collect

            # Compute returns
            runner_nav.alg.compute_returns(humanoid, lidar, goal_action)
        
        # update navigation policy
        success_rate_train = len(success_env_ids) / args_cli.num_envs
        fall_rate_train = len(fall_env_ids) / args_cli.num_envs
        collision_rate_train = len(collison_env_ids) / args_cli.num_envs
        timeout_rate_train = len(timeout_env_ids) / args_cli.num_envs
        out_area_rate_train = len(out_area_env_ids) / args_cli.num_envs

        t1 = time.time()
        mean_value_loss, mean_surrogate_loss, mean_autoenc_loss = runner_nav.alg.update()
        t2 = time.time()
        learn_time_nav = t2 - t1
        runner_nav.current_learning_iteration = it
        if runner_nav.log_dir is not None:
            runner_nav.log_nav(
                it, total_it, 
                collect_time, learn_time_nav, 
                mean_value_loss, mean_surrogate_loss, mean_autoenc_loss, 
                success_rate_train, fall_rate_train, 
                collision_rate_train, timeout_rate_train, out_area_rate_train,
                rewbuffer,
                lenbuffer,
            )
        # save navigation model
        if it % runner_nav.save_interval == 0:
            runner_nav.save(os.path.join(runner_nav.log_dir, 'model_{}.pt'.format(it)))

    runner_nav.save(os.path.join(runner_nav.log_dir, 'model_{}.pt'.format(runner_nav.current_learning_iteration)))

    # *********************** co-train locomotion and navigation ***********************


    # close the simulator
    env_loco.close()
    env_nav.close()

if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()