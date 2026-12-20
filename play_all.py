# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


"""Launch Isaac Sim Simulator first."""

import argparse
import sys

from isaaclab.app import AppLauncher
import math

# local imports
import cli_args  # isort: skip


# add argparse arguments
parser = argparse.ArgumentParser(description="Train a hierarchical RL agent for humanoid social navigation.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument("--video_interval", type=int, default=2000, help="Interval between video recordings (in steps).")
parser.add_argument("--num_envs", type=int, default=500, help="Number of environments to simulate.")
# VAIMP-Nav-Run-Distill-v0: run student
parser.add_argument("--task", type=str, default="VAIMP-Nav-Run-Distill-v0", help="Name of task, w/o Distill.")
parser.add_argument("--seed", type=int, default=1, help="Seed used for the environment")
parser.add_argument("--max_iterations", type=int, default=6000, help="RL Policy training iterations.")
parser.add_argument("--nav_warm_start", action="store_true", default=False, help="Load pre-trained navigation policy as warm-start.")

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
import glob
import re
from datetime import datetime
import numpy as np
from collections import deque
import time

from rsl_rl.utils import check_nan

from learn.runners import OnPolicyRunnerLoco, DistillationRunnerLoco
from learn.env_wrapper import LocoEnvWrapper
from learn.nav_locomotion import NavLocomotion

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
    # the frozen run student (pre-trained teacher and student policy without terrain observation)

    # loco_path = "./logs/rsl_rl/vaimp_distill/2026-05-02_10-50-02/model_11600.pt"  # walk, original
    # loco_path = "./logs/rsl_rl/vaimp_distill/2026-09-03_07-09-58/model_14960.pt"  # run mask 1.0
    # loco_path = "./logs/rsl_rl/vaimp_distill/2026-09-06_20-57-27/model_14980.pt"  # run mask 0.7
    # loco_path = "./logs/rsl_rl/vaimp_distill/2026-09-05_09-53-17/model_14960.pt"  # walk mask 1.0
    # loco_path = "./logs/rsl_rl/vaimp_distill/2026-09-06_08-20-52/model_14980.pt"  # walk mask 0.7
    # loco_path = "./logs/rsl_rl/vaimp_distill/2026-08-29_08-15-37_run_no_mask_1_0/model_14980.pt"  # run no mask 1.0
    # loco_path = "./logs/rsl_rl/vaimp_distill/2026-09-18_21-40-56_global_mask_v1/model_14920.pt"
    loco_path = "./logs/rsl_rl/vaimp_distill/2026-10-01_15-28-35_run/model_14999.pt"   # run with turning-aware imitation
    # loco_path = "./logs/rsl_rl/vaimp_distill/2026-10-31_14-02-58_walk_blend_armfix_student/model_14999.pt"  # arm-fixed walk blend student
    # loco_path = "./logs/rsl_rl/vaimp_distill/2026-11-03_07-10-00_run_blend_contact_student/model_14999.pt"  # quieter-contact run blend student

    loco = NavLocomotion(env_loco, env_cfg, agent_cfg, loco_path, args_cli.device)
    # the navigation policy sees the locomotion observation without the gait block
    humanoid_shape = (loco.humanoid_obs_dim,)
    # write git state to logs
    loco.runner.add_git_repo_to_log(__file__)
    # *********************** locomotion ***********************

    # navigation environment
    env_nav = MultiEnvManager(seed=args_cli.seed, num_envs=args_cli.num_envs)
    # create runner
    runner_nav = OnPolicyRunnerHumanoid(env_nav, (humanoid_shape[0] + HIDDEN_SIZE,), device=args_cli.device, seed=args_cli.seed)
    
    # checkpoint_dir = './logs/nav/humanoid_lidar/2026-09-15_11-23-53_run_no_mask_1_0/'  
    # checkpoint_dir = './logs/nav/humanoid_lidar/2026-09-17_11-25-05/'  # walk, original
    # NOTE: navigation policies trained with the walk-only locomotion policy take a different humanoid input
    # (full locomotion observation); evaluate ones trained by train_lidar.py with the run student
    # checkpoint_dir = './logs/nav/humanoid_lidar/2026-09-20_22-08-24_global_mask_v1_walk/'  # walk, original
    # checkpoint_dir = './logs/nav/humanoid_lidar/2026-10-06_11-19-46/'  # run student
    # checkpoint_dir = './logs/nav/humanoid_lidar/2026-11-01_15-23-57/'  # walk nav on arm-fixed walk blend student
    # checkpoint_dir = './logs/nav/humanoid_lidar/2026-11-01_15-23-57_candidates/'  # top-4 confirmation at new seeds
    # checkpoint_dir = './logs/nav/humanoid_lidar/2026-11-04_21-34-43/'  # run-contact nav, all checkpoints
    # checkpoint_dir = './logs/nav/humanoid_lidar/2026-11-04_21-34-43_candidates/'  # top-5 confirmation at new seeds
    # checkpoint_dir = './logs/nav/humanoid_lidar/2026-10-06_11-19-46_run_chatter_zero_fall_candidates/'  # chatter nav low-fall candidates
    checkpoint_dir = './logs/nav/humanoid_lidar/2026-11-26_20-55-44_unlock_humanoid/'  # no-warm-start ablation, all checkpoints
    all_files = glob.glob(os.path.join(checkpoint_dir, 'model_*.pt'))

    # 3. Sort them numerically based on the number inside the filename
    def extract_number(filename):
        # Finds all numbers in the filename and converts the first match to an integer
        match = re.search(r'model_(\d+)\.pt', filename)
        return int(match.group(1)) if match else -1

    sorted_checkpoints = sorted(all_files, key=extract_number)

    success_rate_list = []
    timeout_rate_list = []
    collision_rate_list = []
    fall_rate_list = []
    save_interval = 10
    count = 0
    for load_path in sorted_checkpoints:
        # *********************** navigation ***********************
        print(f"Loading: {load_path}")
        runner_nav.load(load_path)
        policy_nav = runner_nav.get_inference_policy(device=args_cli.device)
        # *********************** navigation ***********************

        obs_dict_loco, extras_loco = env_loco.reset()
        robot_global_pose_isaac = extras_loco['robot_pose'].clone()
        init_humanoid_pose_w = compute_init_humanoid_pose_w(robot_global_pose_isaac)
        global_humanoid_pose_nav = humanoid_w_2_init(robot_global_pose_isaac, init_humanoid_pose_w)

        # standing still, fresh recurrent states for every checkpoint's rollout
        obs_dict_loco = loco.reset()
        humanoid_hidden_states = loco.hidden_state()
        humanoid_obs = loco.humanoid_obs(obs_dict_loco)
    
        obs_dict_nav, _ = runner_nav.env.reset()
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
        with torch.no_grad():
            # Rollout nav
            for i in range(250):
                # sample action from navigation policy, and use it to update the commands for locomotion policy
                actions_nav = policy_nav(humanoid, lidar, goal_action)
                actions_nav_tensor = torch.from_numpy(actions_nav).to(args_cli.device)
                zeros = torch.zeros(actions_nav_tensor.shape[0], 1, device=args_cli.device)
                commands_nav = torch.cat((actions_nav_tensor[:, :1], zeros, actions_nav_tensor[:, 1:]), dim=1)
                obs_dict_loco = loco.command(commands_nav)

                # **************************** Rollout loco ****************************
                # accumulate low-level locomotion reward, and add it with high-level navigation reward
                terminateds_humanoid = torch.zeros(args_cli.num_envs, dtype=torch.bool, device=args_cli.device)
                truncateds_humanoid = torch.zeros(args_cli.num_envs, dtype=torch.bool, device=args_cli.device)
                for j in range(N_LOCO):
                    actions_loco = loco.act(obs_dict_loco)
                    # Step the environment
                    obs_dict_loco, _, terminateds_loco, truncateds_loco, extras_loco = \
                        env_loco.step(actions_loco.to(args_cli.device))
                    terminateds_humanoid = terminateds_humanoid | terminateds_loco
                    truncateds_humanoid = truncateds_humanoid | truncateds_loco
                    
                    dones_humanoid = terminateds_humanoid | truncateds_humanoid
                    indices_dones_humanoid = torch.where(dones_humanoid)[0].tolist()
                    # if any dones during N_LOCO steps, stop them until the next navigation command
                    obs_dict_loco = loco.handle_dones(terminateds_loco | truncateds_loco, dones_humanoid, obs_dict_loco)

                    humanoid_hidden_states = loco.hidden_state()
                    humanoid_obs = loco.humanoid_obs(obs_dict_loco)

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

                lidar = obs_dict_nav['lidar']
                goal_action = obs_dict_nav['goal_action']

                # if navigation envs are done, the locomotion envs should be also reset
                reset_mask_nav = np.logical_or(terminateds_nav, truncateds_nav)
                reset_indices_nav = np.where(reset_mask_nav)[0]
                if len(reset_indices_nav) > 0:
                    init_humanoid_pose_w[reset_indices_nav, :] = compute_init_humanoid_pose_w(robot_global_pose_isaac[reset_indices_nav, :])
                    global_humanoid_pose_nav[reset_indices_nav, :] = humanoid_w_2_init(robot_global_pose_isaac[reset_indices_nav, :],
                                                                                        init_humanoid_pose_w[reset_indices_nav, :])
                    if agent_cfg.algorithm.class_name == "Distillation":
                        humanoid_obs[reset_indices_nav, :] = \
                            torch.zeros(len(reset_indices_nav), np.prod(humanoid_shape), dtype=torch.float32, device=args_cli.device)
                        humanoid_obs[reset_indices_nav, :] = loco.humanoid_obs(obs_dict_loco)[reset_indices_nav, :]
                    else:
                        humanoid_obs[reset_indices_nav, :] = loco.humanoid_obs(obs_dict_loco)[reset_indices_nav, :]

                # update nav terminations    
                if agent_cfg.algorithm.class_name == "Distillation":
                    humanoid = torch.cat((humanoid_obs, humanoid_hidden_states), dim=-1)
                else:
                    humanoid = humanoid_obs.detach()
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

            success_rate_list.append(success_rate_train)
            fall_rate_list.append(fall_rate_train)
            timeout_rate_list.append(timeout_rate_train)
            collision_rate_list.append(collision_rate_train)
            count = count + 1
            if count % save_interval == 0:
                success_rate_array = np.array(success_rate_list)
                fall_rate_array = np.array(fall_rate_list)
                timeout_rate_array = np.array(timeout_rate_list)
                collision_rate_array = np.array(collision_rate_list)
                log_training_rate = np.vstack((success_rate_array, fall_rate_array, timeout_rate_array, collision_rate_array))
                np.savetxt(f'log_sweep_unlock_seed{args_cli.seed}.txt', log_training_rate.T)
    success_rate_array = np.array(success_rate_list)
    fall_rate_array = np.array(fall_rate_list)
    timeout_rate_array = np.array(timeout_rate_list)
    collision_rate_array = np.array(collision_rate_list)
    log_training_rate = np.vstack((success_rate_array, fall_rate_array, timeout_rate_array, collision_rate_array))
    # the in-loop save only fires every save_interval checkpoints; write the complete table at the end
    np.savetxt(f'log_sweep_unlock_seed{args_cli.seed}.txt', log_training_rate.T)

    # close the simulator
    env_loco.close()
    env_nav.close()

if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()