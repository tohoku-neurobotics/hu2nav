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
parser.add_argument("--num_envs", type=int, default=128, help="Number of environments to simulate.")
# VAIMP-Nav-Distill-v0
parser.add_argument("--task", type=str, default="VAIMP-Nav-Distill-v0", help="Name of task, w/o Distill.")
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
from datetime import datetime
import numpy as np
from collections import deque
import time

from rsl_rl.utils import check_nan

from learn.runners import OnPolicyRunnerLoco, DistillationRunnerLoco
from learn.env_wrapper import LocoEnvWrapper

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

from policy.on_policy_runner_humanoid import OnPolicyRunnerHumanoid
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
    if agent_cfg.algorithm.class_name == "Distillation":
        humanoid_shape = (env_cfg.observation_space,)
        runner_loco = DistillationRunnerLoco(env_loco, agent_cfg.to_dict(), device=agent_cfg.device)
        # load pre-trained teacher and student policy without terrain observation, 
        # model_14200, model_11600
        loco_path = "./logs/rsl_rl/vaimp_distill/2026-05-02_10-50-02/model_11600.pt"
        print(f"[INFO] Loading pre-trained teacher-student locomotion policy: {loco_path}")
    else:
        humanoid_shape = (env_cfg.observation_space,)
        runner_loco = OnPolicyRunnerLoco(env_loco, agent_cfg.to_dict(), device=agent_cfg.device)
        # load pre-trained locomotion policy with terrain observation, 
        # then co-train with navigation policy
        loco_path = "./logs/rsl_rl/vaimp/2026-04-29_17-06-04/model_8400.pt"
        print(f"[INFO] Loading pre-trained locomotion policy: {loco_path}")
        # load previously trained model
    runner_loco.load(loco_path)
    # obtain the trained policy for inference
    policy_loco = runner_loco.get_inference_policy(device=args_cli.device)
    humanoid_obs = torch.zeros(args_cli.num_envs, np.prod(humanoid_shape), device=args_cli.device)
    humanoid_hidden_states = torch.zeros(args_cli.num_envs, HIDDEN_SIZE, device=args_cli.device)
    # write git state to logs
    runner_loco.add_git_repo_to_log(__file__)
    # *********************** locomotion ***********************


    # *********************** navigation ***********************
    env_nav = MultiEnvManager(seed=args_cli.seed, num_envs=args_cli.num_envs)
    # create runner
    if agent_cfg.algorithm.class_name == "Distillation":
        runner_nav = OnPolicyRunnerHumanoid(env_nav, (humanoid_shape[0] + HIDDEN_SIZE,), device=args_cli.device, seed=args_cli.seed)
    else:
        runner_nav = OnPolicyRunnerHumanoid(env_nav, humanoid_shape, device=args_cli.device, seed=args_cli.seed)
    if args_cli.nav_warm_start:
        nav_warm_start_path = "./logs/run_xxx/crowd_navigation/2026-06-13_12-10-54/model_2880.pt"
        print('[INFO] Loading pre-trained navigation policy:', nav_warm_start_path)
        runner_nav.load_warm_start(nav_warm_start_path)
        # naive, 500 test, 936
    else:
        nav_path = "./logs/nav/asymmetric_rl/2026-06-15_18-48-30/model_480.pt"  # current best 
        print('[INFO] Loading re-trained navigation policy:', nav_path)
        runner_nav.load(nav_path)
    policy_nav = runner_nav.get_inference_policy(device=args_cli.device)
    # *********************** navigation ***********************


    # *********************** co-train locomotion and navigation ***********************
    obs_dict_loco, extras_loco = runner_loco.env.reset()
    robot_global_pose_isaac = extras_loco['robot_pose'].clone()
    init_quadruped_pose_w = compute_init_quadruped_pose_w(robot_global_pose_isaac)
    global_quadruped_pose_nav = quadruped_w_2_init(robot_global_pose_isaac, init_quadruped_pose_w)

    runner_loco.alg.train_mode()  # switch to train mode (for dropout for example)
    if agent_cfg.algorithm.class_name == "Distillation":
        humanoid_hidden_states = runner_loco.alg.student.get_hidden_state()
        if humanoid_hidden_states is None:
            humanoid_hidden_states = torch.zeros(args_cli.num_envs, HIDDEN_SIZE, device=args_cli.device)
        else:
            humanoid_hidden_states = humanoid_hidden_states[0].squeeze(0)

    humanoid_obs = obs_dict_loco['policy']
   
    obs_dict_nav, _ = runner_nav.env.reset()
    runner_nav.alg.actor_critic.train() # switch to train mode (for dropout for example)
    lidar = obs_dict_nav['lidar']
    goal_action = obs_dict_nav['goal_action']
    if agent_cfg.algorithm.class_name == "Distillation":
        humanoid = torch.cat((humanoid_obs, humanoid_hidden_states), dim=-1)
    else:
        humanoid = humanoid_obs.detach()
    lidar = torch.from_numpy(lidar).to(args_cli.device).float()
    goal_action = torch.from_numpy(goal_action).to(args_cli.device).float()

    success_env_ids = []
    collison_env_ids = []
    out_area_env_ids = []
    timeout_env_ids = []
    fall_env_ids = []
    with torch.inference_mode():
        # Rollout nav
        for i in range(250):
            # sample action from navigation policy, and use it to update the commands for locomotion policy
            actions_nav = policy_nav(humanoid, lidar, goal_action)
            actions_nav_tensor = torch.from_numpy(actions_nav).to(args_cli.device)
            zeros = torch.zeros(actions_nav_tensor.shape[0], 1, device=args_cli.device)
            commands_for_loco = torch.cat((actions_nav_tensor[:, :1], zeros, actions_nav_tensor[:, 1:]), dim=1)
            if agent_cfg.algorithm.class_name == "Distillation":
                obs_dict_loco['policy'][:, 52:55] = commands_for_loco
            else:
                obs_dict_loco['policy'][:, 55:58] = commands_for_loco
            obs_dict_loco['critic'][:, 55:58] = commands_for_loco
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
                # if any dones during N_LOCO steps
                if len(indices_dones_humanoid) > 0:
                    zeros_command = torch.zeros(len(indices_dones_humanoid), 3, device=args_cli.device, dtype=torch.float32)
                    commands_for_loco[indices_dones_humanoid, :] = zeros_command
                if agent_cfg.algorithm.class_name == "Distillation":
                    obs_dict_loco['policy'][:, 52:55] = commands_for_loco
                else:
                    obs_dict_loco['policy'][:, 55:58] = commands_for_loco
                obs_dict_loco['critic'][:, 55:58] = commands_for_loco

                if agent_cfg.algorithm.class_name == "Distillation":
                    humanoid_hidden_states = runner_loco.alg.student.get_hidden_state()
                    if humanoid_hidden_states is None:
                        humanoid_hidden_states = torch.zeros(args_cli.num_envs, HIDDEN_SIZE, device=args_cli.device)
                    else:
                        humanoid_hidden_states = humanoid_hidden_states[0].squeeze(0)
                humanoid_obs = obs_dict_loco['policy']

            robot_global_pose_isaac = extras_loco['robot_pose']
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
            obs_dict_nav, _, terminateds_nav, truncateds_nav, infos_nav = runner_nav.env.step(actions_nav_update)

            lidar = obs_dict_nav['lidar']
            goal_action = obs_dict_nav['goal_action']

            # if navigation envs are done, the locomotion envs should be also reset
            reset_mask_nav = np.logical_or(terminateds_nav, truncateds_nav)
            reset_indices_nav = np.where(reset_mask_nav)[0]
            if len(reset_indices_nav) > 0:
                init_quadruped_pose_w[reset_indices_nav, :] = compute_init_quadruped_pose_w(robot_global_pose_isaac[reset_indices_nav, :])
                global_quadruped_pose_nav[reset_indices_nav, :] = quadruped_w_2_init(robot_global_pose_isaac[reset_indices_nav, :],
                                                                                     init_quadruped_pose_w[reset_indices_nav, :])
                if agent_cfg.algorithm.class_name == "Distillation":
                    humanoid_obs[reset_indices_nav, :] = \
                        torch.zeros(len(reset_indices_nav), np.prod(humanoid_shape), dtype=torch.float32, device=args_cli.device)
                    humanoid_obs[reset_indices_nav, :] = obs_dict_loco['policy'][reset_indices_nav, :]
                else:
                    humanoid_obs[reset_indices_nav, :] = obs_dict_loco['policy'][reset_indices_nav, :]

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
        np.savez_compressed('log_env.npz', **infos_nav['log_env'])


    # close the simulator
    env_loco.close()
    env_nav.close()

if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()

# [INFO] Loading pre-trained teacher-student locomotion policy: ./logs/rsl_rl/vaimp_distill/2026-05-02_10-50-02/model_11600.pt
# [INFO] Loading pre-trained navigation policy: ./logs/run_xxx/crowd_navigation/2026-06-13_12-10-54/model_2880.pt
# success_rate_train:  0.848
# fall_rate_train:  0.022
# collision_rate_train:  0.15
# timeout_rate_train:  0.002
# out_area_rate_train:  0.0


