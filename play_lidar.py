# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


"""Launch Isaac Sim Simulator first."""

import argparse
import sys

from isaaclab.app import AppLauncher
import math
import statistics as stats

# local imports
import cli_args  # isort: skip


# add argparse arguments
parser = argparse.ArgumentParser(description="Train a hierarchical RL agent for humanoid social navigation.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument("--video_interval", type=int, default=2000, help="Interval between video recordings (in steps).")
parser.add_argument("--num_envs", type=int, default=500, help="Number of environments to simulate.")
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

def humanoid_w_2_init(robot_global_pose_isaac, init_humanoid_pose_w):
    dx = robot_global_pose_isaac[:, 0] - init_humanoid_pose_w[:, 0]
    dy = robot_global_pose_isaac[:, 1] - init_humanoid_pose_w[:, 1]
    c_theta = torch.cos(init_humanoid_pose_w[:, 2])
    s_theta = torch.sin(init_humanoid_pose_w[:, 2])
    x = dy * s_theta + dx * c_theta
    y = dy * c_theta - dx * s_theta
    theta = robot_global_pose_isaac[:, 2] - init_humanoid_pose_w[:, 2]
    theta[theta < -math.pi] += (math.pi * 2.0)
    theta[theta > math.pi] -= (math.pi * 2.0)
    return torch.stack([x, y, theta], dim=1)

def compute_init_humanoid_pose_w(robot_global_pose_isaac):
    init_x = robot_global_pose_isaac[:, 0] + OFFSET_X * torch.cos(robot_global_pose_isaac[:, 2])
    init_y = robot_global_pose_isaac[:, 1] + OFFSET_X * torch.sin(robot_global_pose_isaac[:, 2])
    return torch.stack([init_x, init_y, robot_global_pose_isaac[:, 2]], dim=1)

@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlOnPolicyRunnerCfg):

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
    # specify directory for logging runs: {time-stamp}
    log_dir_loco = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_dir_loco = os.path.join(log_root_path_loco, log_dir_loco)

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

    # wrap around environment for rsl-rl
    env_loco = LocoEnvWrapper(env_loco, clip_actions=agent_cfg.clip_actions)

    # create runner from rsl-rl
    runner_loco = DistillationRunnerLoco(env_loco, agent_cfg.to_dict(), device=agent_cfg.device)
    # walk-only teacher-student policies used before the multi-gait policy
    # loco_path = "./logs/rsl_rl/vaimp_distill/2026-09-03_07-09-58_run_mask_1_0/model_14960.pt"   # run mask 1.0
    # loco_path = "./logs/rsl_rl/vaimp_distill/2026-05-02_10-50-02/model_11600.pt"   # walk 1.0, original

    # *************** keep this checkpoint and do not remove ***********************
    # loco_path = './logs/rsl_rl/vaimp_distill/2026-05-02_10-50-02/model_11600.pt'
    # *************** keep this checkpoint and do not remove ***********************

    # pre-trained multi-gait (walk, run, turn left, turn right) teacher and student policy without terrain observation
    # TODO: set after training VAIMP-MultiGait-v0 and VAIMP-MultiGait-Distill-v0
    loco_path = "./logs/rsl_rl/vaimp_multigait_distill/"
    if not os.path.isfile(loco_path):
        raise FileNotFoundError(f"Multi-gait teacher-student checkpoint not found: '{loco_path}'")
    print(f"[INFO] Loading pre-trained multi-gait teacher-student locomotion policy: {loco_path}")
    runner_loco.load(loco_path)
    # obtain the trained policy for inference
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
    # model_3340, best, keep it
    # success_rate_train:  0.976
    # fall_rate_train:  0.002
    # collision_rate_train:  0.024
    # timeout_rate_train:  0.0
    # out_area_rate_train:  0.0
    # navigation time mean:  22.220901
    # navigation time std:  4.809774970653666
    # nav_path_prefix = "./logs/nav/humanoid_lidar/2026-09-04_09-29-18_run_mask_1_0/model_3340"
    # NOTE: navigation policies trained with the walk-only locomotion policy take a different humanoid input
    # (full locomotion observation); retrain with train_lidar.py for the multi-gait policy
    nav_path_prefix = "./logs/nav/humanoid_lidar/2026-09-17_11-25-05_walk_original/model_3220"
    # create runner
    runner_nav = OnPolicyRunnerHumanoid(env_nav, (humanoid_shape[0] + HIDDEN_SIZE,), device=args_cli.device, seed=args_cli.seed)

    if args_cli.nav_warm_start:
        nav_warm_start_path = "./logs/run_xxx/crowd_navigation_lidar/2026-06-26_11-13-55/model_2580.pt"
        print('[INFO] Loading pre-trained navigation policy:', nav_warm_start_path)
        runner_nav.load_warm_start(nav_warm_start_path)
    else:
        nav_path = nav_path_prefix + ".pt"  # current best 
        print('[INFO] Loading re-trained navigation policy:', nav_path)
        runner_nav.load(nav_path)
    policy_nav = runner_nav.get_inference_policy(device=args_cli.device)
    model_path = './logs/nav/humanoid_lidar/2026-09-04_09-29-18_run_mask_1_0/exported'
    runner_nav.export_policy_to_onnx(model_path)
    runner_nav.export_policy_to_jit(model_path)
    # *********************** navigation ***********************

    # save trajectories, including obstacle position and radius, robot 3D pose, robot proprioceptive observations
    log_trajectories = {'obstacles': [],
                        'robot_3d_pose': [],
                        'robot_prop': []}


    # *********************** co-train locomotion and navigation ***********************
    obs_dict_loco, extras_loco = runner_loco.env.reset()
    robot_global_pose_isaac = extras_loco['robot_pose'].clone()
    robot_global_pose_full_isaac = extras_loco['robot_pose_full'].clone()
    log_trajectories['robot_3d_pose'].append(robot_global_pose_full_isaac.detach().cpu().numpy())
    init_humanoid_pose_w = compute_init_humanoid_pose_w(robot_global_pose_isaac)
    global_humanoid_pose_nav = humanoid_w_2_init(robot_global_pose_isaac, init_humanoid_pose_w)

    runner_loco.alg.train_mode()  # switch to train mode (for dropout for example)
    # zero commands at reset: turn-in-place gait, standing still
    prim_ids = torch.full((args_cli.num_envs,), TURN_LEFT_PRIM_ID, dtype=torch.long, device=args_cli.device)
    env_loco.unwrapped.set_commands(torch.zeros(args_cli.num_envs, 3, device=args_cli.device), prim_ids)
    obs_dict_loco = env_loco.get_observations().to(args_cli.device)
    humanoid_hidden_states = get_student_hidden_state(runner_loco)

    humanoid_obs = obs_dict_loco['policy'][:, humanoid_obs_indices]
   
    obs_dict_nav, _ = runner_nav.env.reset()
    log_trajectories['obstacles'].append(obs_dict_nav['obstacles'])
    runner_nav.alg.actor_critic.train() # switch to train mode (for dropout for example)
    lidar = obs_dict_nav['lidar']
    goal_action = obs_dict_nav['goal_action']
    humanoid = torch.cat((humanoid_obs, humanoid_hidden_states), dim=-1)
 
    lidar = torch.from_numpy(lidar).to(args_cli.device).float()
    goal_action = torch.from_numpy(goal_action).to(args_cli.device).float()

    success_env_ids = []
    collison_env_ids = []
    out_area_env_ids = []
    timeout_env_ids = []
    fall_env_ids = []
    nav_time = 250 * np.ones(args_cli.num_envs, dtype=np.float32)
    with torch.inference_mode():
        # Rollout nav
        for i in range(250):
            # sample action from navigation policy, and use it to update the commands for locomotion policy
            actions_nav = policy_nav(humanoid, lidar, goal_action)
            actions_nav_tensor = torch.from_numpy(actions_nav).to(args_cli.device)
            zeros = torch.zeros(actions_nav_tensor.shape[0], 1, device=args_cli.device)
            commands_nav = torch.cat((actions_nav_tensor[:, :1], zeros, actions_nav_tensor[:, 1:]), dim=1)
            # low linear velocity: turn in place with zero linear velocity, otherwise walk or run
            commands_for_loco, prim_ids = select_gait(commands_nav)
            # set velocity commands and gaits in the env and refresh the observations
            env_loco.unwrapped.set_commands(commands_for_loco, prim_ids)
            obs_dict_loco = env_loco.get_observations().to(args_cli.device)
            log_trajectories['robot_prop'].append(obs_dict_loco['policy'].clone().detach().cpu().numpy())

            # **************************** Rollout loco ****************************
            # accumulate low-level locomotion reward, and add it with high-level navigation reward
            terminateds_humanoid = torch.zeros(args_cli.num_envs, dtype=torch.bool, device=args_cli.device)
            truncateds_humanoid = torch.zeros(args_cli.num_envs, dtype=torch.bool, device=args_cli.device)
            for j in range(N_LOCO):
                actions_loco = policy_loco(obs_dict_loco)
                # Step the environment
                obs_dict_loco, _, terminateds_loco, truncateds_loco, extras_loco = \
                    runner_loco.env.step(actions_loco.to(args_cli.device))
                terminateds_humanoid = terminateds_humanoid | terminateds_loco
                truncateds_humanoid = truncateds_humanoid | truncateds_loco
                
                dones_humanoid = terminateds_humanoid | truncateds_humanoid
                indices_dones_humanoid = torch.where(dones_humanoid)[0].tolist()
                # if any dones during N_LOCO steps, zero their commands until the next navigation step
                dones_loco = (terminateds_loco | truncateds_loco).to(args_cli.device)
                if torch.any(dones_loco):
                    policy_loco.reset(dones_loco)
                    commands_for_loco[dones_humanoid, :] = 0.0
                    env_loco.unwrapped.set_commands(commands_for_loco, prim_ids)
                    obs_dict_loco = env_loco.get_observations().to(args_cli.device)

                humanoid_hidden_states = get_student_hidden_state(runner_loco)
                humanoid_obs = obs_dict_loco['policy'][:, humanoid_obs_indices]

                robot_global_pose_full_isaac = extras_loco['robot_pose_full'].clone()
                log_trajectories['robot_3d_pose'].append(robot_global_pose_full_isaac.detach().cpu().numpy())
                log_trajectories['robot_prop'].append(obs_dict_loco['policy'].clone().detach().cpu().numpy())

            robot_global_pose_isaac = extras_loco['robot_pose']
            if len(indices_dones_humanoid) > 0:
                init_humanoid_pose_w[indices_dones_humanoid, :] = compute_init_humanoid_pose_w(robot_global_pose_isaac[indices_dones_humanoid, :])
                global_humanoid_pose_nav[indices_dones_humanoid, :] = humanoid_w_2_init(robot_global_pose_isaac[indices_dones_humanoid, :],
                                                                                          init_humanoid_pose_w[indices_dones_humanoid, :])
            global_humanoid_pose_nav_new = humanoid_w_2_init(robot_global_pose_isaac, init_humanoid_pose_w)
            nav_dx = global_humanoid_pose_nav_new[:, 0] - global_humanoid_pose_nav[:, 0]
            nav_dy = global_humanoid_pose_nav_new[:, 1] - global_humanoid_pose_nav[:, 1]
            nav_dtheta = global_humanoid_pose_nav_new[:, 2] - global_humanoid_pose_nav[:, 2]
            nav_dtheta[nav_dtheta < -math.pi] += (math.pi * 2.0)
            nav_dtheta[nav_dtheta > math.pi] -= (math.pi * 2.0)
            # linear_v, angular_v, x, y, yaw, terminate_humanoid, truncate_humanoid
            actions_nav_tensor_update = torch.zeros(args_cli.num_envs, 7, dtype=torch.float32, device=args_cli.device)
            actions_nav_tensor_update[:, 0] = torch.sqrt(nav_dx ** 2 + nav_dy ** 2) / NAV_TIME_STEP  # linear v
            actions_nav_tensor_update[:, 1] = nav_dtheta / NAV_TIME_STEP    # angular v
            actions_nav_tensor_update[:, 2:5] = global_humanoid_pose_nav_new.clone()
            actions_nav_tensor_update[:, 5] = terminateds_humanoid.float()
            actions_nav_tensor_update[:, 6] = truncateds_humanoid.float()
            
            global_humanoid_pose_nav = global_humanoid_pose_nav_new.clone()
            actions_nav_update = actions_nav_tensor_update.detach().cpu().numpy()
            # **************************** Rollout loco ****************************

            # **************************** Rollout nav ****************************
            obs_dict_nav, _, terminateds_nav, truncateds_nav, infos_nav = runner_nav.env.step(actions_nav_update)
            log_trajectories['obstacles'].append(obs_dict_nav['obstacles'])

            lidar = obs_dict_nav['lidar']
            goal_action = obs_dict_nav['goal_action']

            # if navigation envs are done, the locomotion envs should be also reset
            reset_mask_nav = np.logical_or(terminateds_nav, truncateds_nav)
            reset_indices_nav = np.where(reset_mask_nav)[0]
            if len(reset_indices_nav) > 0:
                init_humanoid_pose_w[reset_indices_nav, :] = compute_init_humanoid_pose_w(robot_global_pose_isaac[reset_indices_nav, :])
                global_humanoid_pose_nav[reset_indices_nav, :] = humanoid_w_2_init(robot_global_pose_isaac[reset_indices_nav, :],
                                                                                     init_humanoid_pose_w[reset_indices_nav, :])
     
                humanoid_obs[reset_indices_nav, :] = \
                    torch.zeros(len(reset_indices_nav), np.prod(humanoid_shape), dtype=torch.float32, device=args_cli.device)
                humanoid_obs[reset_indices_nav, :] = obs_dict_loco['policy'][reset_indices_nav][:, humanoid_obs_indices]
        

            # update nav terminations    
            humanoid = torch.cat((humanoid_obs, humanoid_hidden_states), dim=-1)

            lidar = torch.from_numpy(lidar).to(args_cli.device).float()
            goal_action = torch.from_numpy(goal_action).to(args_cli.device).float()
            
            # hierarchical RL to compute a new reward for high-level navigation policy
            success_env_ids_temp = np.where(infos_nav['success'])[0]
            collision_env_ids_temp = np.where(infos_nav['collision'])[0]
            out_area_env_ids_temp = np.where(infos_nav['out_area'])[0]
            timeout_env_ids_temp = np.where(infos_nav['timeout'])[0]
            fall_env_ids_temp = np.where(infos_nav['fall'])[0]
            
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
                    nav_time[ids_temp] = (i + 1) * 0.2
        
        success_rate_train = len(success_env_ids) / args_cli.num_envs
        fall_rate_train = len(fall_env_ids) / args_cli.num_envs
        collision_rate_train = len(collison_env_ids) / args_cli.num_envs
        timeout_rate_train = len(timeout_env_ids) / args_cli.num_envs
        out_area_rate_train = len(out_area_env_ids) / args_cli.num_envs
        print('success_rate_train: ', success_rate_train)
        print('fall_rate_train: ', fall_rate_train)
        print('collision_rate_train: ', collision_rate_train)
        print('timeout_rate_train: ', timeout_rate_train)
        print('out_area_rate_train: ', out_area_rate_train)
        if len(success_env_ids) > 0:
            # Filter out all elements equal to 250
            nav_time = nav_time[nav_time != 250]
            print('navigation time mean: ', stats.mean(nav_time))
            print('navigation time std: ', stats.stdev(nav_time))

        np.savez_compressed(nav_path_prefix + '_log_trajectories.npz', **log_trajectories)


    # close the simulator
    env_loco.close()
    env_nav.close()

if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()

# [INFO] Loading pre-trained teacher-student locomotion policy: ./logs/rsl_rl/vaimp_distill/2026-07-01_07-39-25/model_12680.pt
# [INFO] Loading pre-trained navigation policy: ./logs/run_xxx/crowd_navigation_lidar/2026-06-26_11-13-55/model_2580.pt
# success_rate_train:  0.834
# fall_rate_train:  0.062
# collision_rate_train:  0.16
# timeout_rate_train:  0.006
# out_area_rate_train:  0.0

# 5999
# 5980, 0.875
# 5960, 0.892578125
# 5940, 0.904296875
# 5920, 0.87890625
# 5900, 0.896484375
# 5880, 0.87890625
# 5860, 0.90234375
# 5840, 0.890625
# 5820, 0.890625
# 5800, 0.884765625
# 5780, 0.90625
# 5760, 0.8984375
# 5740, 0.88671875
# 5720, 0.896484375
# 5700, 0.892578125
# 5680, 0.90234375
# 5660, 0.890625
# 5640, 0.90234375
# 5620, 0.888671875
# 5600, 0.888671875
# 5580, 0.873046875
# 5560, 0.8828125
# 5540, 0.91015625
# 5520, 0.861328125
# 5500, 0.88671875
# 5480, 0.892578125
# 5460, 0.880859375
# 5440, 0.908203125
# 5420, 0.873046875
# 5400, 0.892578125
# 5380, 0.888671875
# 5360, 0.890625
# 5340, 0.890625
# 5320, 0.890625
# 5300, 0.89453125
# 5280, 0.8828125
# 5260, 0.89453125
# 5240, 0.888671875
# 5220, 0.869140625
# 5200, 0.892578125
# 5180, 0.904296875
# 5160, 0.9140625
# 5140, 0.87890625
# 5120, 0.888671875
# 5100, 0.912109375
# 5080, 0.90234375
# 5260, 0.89453125
# 5040, 0.880859375
# 5020, 0.90234375
# 5000, 0.88671875
# 4980, 0.89453125
# 4960, 0.88671875
# 4940, 0.904296875
# 4920, 0.888671875
# 4900, 0.900390625
# 4880, 0.896484375
# 4860, 0.904296875
# 4840, 0.916015625
# 4820, 0.8828125
# 4800, 0.896484375
# 4780, 0.87890625
# 4760, 0.87890625
# 4740, 0.904296875
# 4720, 0.869140625
# 4700, 0.884765625
# 4680, 0.8984375
# 4660, 0.8984375
# 4640, 0.888671875
# 4620, 0.8984375
# 4600, 0.888671875
# 4580, 0.888671875
# 4560, 0.8984375
# 4540, 0.912109375
# 4520, 0.90625
# 4500, 0.90625
# 4480, 0.90625
# 4460, 0.900390625
# 4440, 0.921875
# 4420, 0.890625
# 4400, 0.90234375
# 4380, 0.8984375
# 4360, 0.91015625
# 4340, 0.90625
# 4320, 0.896484375
# 4300, 0.904296875
# 4280, 0.91015625
# 4260, 0.90234375
# 4240, 0.89453125
# 4220, 0.888671875
# 4200, 0.90625
# 4180, 0.892578125
# 4160, 0.900390625
# 4140, 0.908203125
# 4120, 0.8828125
# 4100, 0.912109375
# 4080, 0.892578125
# 4060, 0.892578125
# 4040, 0.88671875
# 4020, 0.904296875
# 4000, 0.900390625
# 3980, 0.90234375
# 3960, 0.9140625
# 3940, 0.921875
# 3920, 0.9140625
# 3900, 0.919921875
# 3880, 0.912109375
# 3860, 0.900390625
# 3840, 0.919921875
# 3820, 0.888671875
# 3800, 0.888671875
# 3780, 0.896484375
# 3760, 0.921875
# 3740, 0.921875
# 3720, 0.912109375
# 3700, 0.8984375
# 3680, 0.927734375
# 3660, 0.91796875
# 3640, 0.912109375
# 3620, 0.91796875
# 3600, 0.921875
# 3580, 0.931640625
# 3560, 0.916015625
# 3540, 0.91015625
# 3520, 0.90625
# 3500, 0.91015625
# 3480, 0.921875
# 3460, 0.904296875
# 3440, 0.90625
# 3420, 0.92578125
# 3400, 0.92578125
# 3380, 0.923828125
# 3360, 0.91796875
# 3340, 0.91796875
# 3320, 0.90625
# 3300, 0.916015625
# 3280, 0.92578125
# 3260, 0.919921875
# 3240, 0.943359375
# 3220, 0.935546875
# 3200, 0.93359375
# 3180, 0.9453125
# 3160, 0.91796875
# 3140, 0.908203125
# 3120, 0.927734375
# 3100, 0.9296875
# 3080, 0.91796875
# 3060, 0.908203125
# 3040, 0.91015625 
# 3020, 0.931640625
# 3000, 0.935546875
# 2980, 0.939453125
# 2960, 0.9453125
# 2940, 0.93359375
# 2920, 0.9296875
# 2900, 0.91796875
# 2880, 0.919921875
# 2860, 0.92578125
# 2840, 0.9375
# 2820, 0.93359375
# 2800, 0.935546875
# 2780, 0.931640625
# 2760, 0.923828125
# 2740, 0.94140625
# 2720, 0.943359375
# 2700, 0.931640625
# 2680, 0.9140625
# 2660, 0.92578125
# 2640, 0.935546875
# 2620, 0.93359375
# 2600, 0.919921875
# 2580, 0.9296875
# 2560, 0.939453125
# 2540, 0.93359375
# 2520, 0.931640625
# 2500, 0.9296875
# 2480, 0.927734375
# 2460, 0.916015625
# 2440, 0.935546875
# 2420, 0.94140625
# 2400, 0.947265625
# 2380, 0.916015625
# 2360, 0.923828125
# 2340, 0.927734375
# 2320, 0.943359375
# 2300, 0.921875
# 2280, 0.93359375
# 2260, 0.94140625
# 2240, 0.947265625
# 2220, 0.943359375
# 2200, 0.919921875
# 2180, 0.939453125
# 2160, 0.94140625
# 2140, 0.927734375
# 2120, 0.9296875
# 2100, 0.931640625
# 2080, 0.919921875
# 2060, 0.9296875
# 2040, 0.94140625
# 2020, 0.927734375
# 2000, 0.923828125
# 1980, 0.92578125
# 1960, 0.947265625
# 1940, 0.92578125
# 1920, 0.935546875
# 1900, 0.9453125
# 1880, 0.9296875
# 1860, 0.939453125
# 1840, 0.9375
# 1820, 0.927734375
# 1800, 0.9375
# 1780, 0.912109375
# 1760, 0.92578125
# 1740, 0.931640625
# 1720, 0.94140625
# 1700, 0.9375
# 1680, 0.935546875
# 1660, 0.943359375
# 1640, 0.931640625
# 1620, 0.91796875
# 1600, 0.93359375
# 1580, 0.939453125
# 1560, 0.939453125
# 1540, 0.947265625
# 1520, 0.9375
# 1500, 0.93359375
# 1480, 0.943359375
# 1460, 0.94921875
# 1440, 0.947265625
# 1420, 0.9375
# 1400, 0.93359375
# 1380, 0.9375
# 1360, 0.9375
# 1340, 0.939453125
# 1320, 0.947265625
# 1300, 0.9375
# 1280, 0.9453125
# 1260, 0.935546875
# 1240, 0.923828125
# 1220, 0.94140625
# 1200, 0.94140625
# 1180, 0.93359375
# 1160, 0.939453125
# 1140, 0.947265625
# 1120, 0.943359375
# 1100, 0.94140625
# 1080, 0.939453125
# 1260, 0.94140625
# 1040, 0.93359375
# 1020, 0.916015625
# 1000, 0.927734375
# 980, 0.935546875
# 960, 0.919921875
# 940, 0.94140625
# 920, 0.935546875
# 900, 0.9296875
# 880, 0.92578125
# 860, 0.91796875
# 840, 0.931640625
# 820, 0.931640625
# 800, 0.91796875
# 780, 0.9140625
# 760, 0.904296875
# 740, 0.900390625
# 720, 0.91796875
# 700, 0.912109375
# 680, 0.890625
# 660, 0.91796875
# 640, 0.900390625
# 620, 0.90234375
# 600, 0.904296875
# 580, 0.90625
# 560, 0.904296875
# 540, 0.91015625
# 520, 0.892578125
# 500, 0.875
# 480, 0.884765625
# 460, 0.8828125
# 440, 0.876953125
# 420, 0.880859375
# 400, 0.87890625
# 380, 0.884765625
# 360, 0.84765625
# 340, 0.86328125
# 320, 0.8125
# 300, 0.828125
# 280, 0.8125
# 260, 0.802734375
# 240, 0.806640625
# 220, 0.80078125
# 200, 0.75
# 180, 0.78125
# 160, 0.74609375
# 140, 0.724609375
# 120, 0.673828125
# 100, 0.654296875
# 80, 0.654296875
# 60, 0.62890625
# 40, 0.611328125
# 20, 0.59375
# 0, 0.578125
# ./logs/nav/asymmetric_rl/2026-06-15_18-48-30/
