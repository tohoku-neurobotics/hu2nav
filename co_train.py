# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


"""Launch Isaac Sim Simulator first."""

import argparse
import sys

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip


# add argparse arguments
parser = argparse.ArgumentParser(description="Train a hierarchical RL agent for humanoid social navigation.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument("--video_interval", type=int, default=2000, help="Interval between video recordings (in steps).")
parser.add_argument("--num_envs", type=int, default=128, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default="VAIMP-Nav-Distill-v0", help="Name of task, w/o Distill.")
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

# navigation period is 0.4s and locomotion period is 0.02s, so 0.2/0.02=10 locomotion observations are used
N_LOCO = 10  
# time_step and init robot pose refers to environment/env.py
NAV_TIME_STEP = 0.2
INIT_ROBOT_POSE = [-4.0, 0.0, 0.0]
HIDDEN_SIZE = 256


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
    if agent_cfg.algorithm.class_name == "Distillation":
        runner_loco = DistillationRunnerLoco(env_loco, agent_cfg.to_dict(), log_dir=log_dir_loco, device=agent_cfg.device)
        # load pre-trained teacher and student policy without terrain observation, 
        # then re-train student policy together with navigation policy
        teacher_student_policy_root_path = os.path.join("logs", "rsl_rl", "vaimp_distill")
        teacher_student_load_run = '2026-04-10_15-33-34'
        teacher_student_load_checkpoint = 'model_5400.pt'
        teacher_student_checkpoint = os.path.join(teacher_student_policy_root_path, teacher_student_load_run, teacher_student_load_checkpoint)
        print(f"[INFO] Loading pre-trained teacher-student model checkpoint from: {teacher_student_checkpoint}")
        runner_loco.load(teacher_student_checkpoint)
    else:
        runner_loco = OnPolicyRunnerLoco(env_loco, agent_cfg.to_dict(), log_dir=log_dir_loco, device=agent_cfg.device)
        # load pre-trained locomotion policy with terrain observation, 
        # then co-train with navigation policy
        pretrained_loco_root_path = os.path.join("logs", "rsl_rl", "vaimp")
        pretrained_loco_load_run = '2026-04-09_20-42-36'
        pretrained_loco_load_checkpoint = 'model_11200.pt'
        pretrained_loco_checkpoint = os.path.join(pretrained_loco_root_path, pretrained_loco_load_run, pretrained_loco_load_checkpoint)
        print(f"[INFO] Loading pre-trained locomotion policy: {pretrained_loco_checkpoint}")
        # load previously trained model
        runner_loco.load(pretrained_loco_checkpoint)
    humanoid_shape = (env_cfg.observation_space,)
    policy_loco = runner_loco.get_inference_policy(device=args_cli.device)
    humanoid_obs = torch.zeros(args_cli.num_envs, np.prod(humanoid_shape), device=args_cli.device)
    # this is for distillation algorithm
    humanoid_hidden_states = torch.zeros(args_cli.num_envs, HIDDEN_SIZE, device=args_cli.device) 
    # write git state to logs
    runner_loco.add_git_repo_to_log(__file__)
    # *********************** locomotion ***********************


    # *********************** navigation ***********************
    env_nav = MultiEnvManager(seed=args_cli.seed, num_envs=args_cli.num_envs)
    # specify directory for logging experiments
    log_root_path_nav = os.path.join("logs", "nav", "asymmetric_rl")
    log_root_path_nav = os.path.abspath(log_root_path_nav)
    print(f"[INFO] Logging navigation experiment in directory: {log_root_path_nav}")
    log_dir_nav = os.path.join(log_root_path_nav, run_date_and_time)
    # create runner
    if agent_cfg.algorithm.class_name == "Distillation":
        runner_nav = OnPolicyRunnerHumanoid(env_nav, (humanoid_shape[0] + HIDDEN_SIZE,), log_dir=log_dir_nav, 
                                            device=args_cli.device, seed=args_cli.seed)
    else:
        runner_nav = OnPolicyRunnerHumanoid(env_nav, humanoid_shape, log_dir=log_dir_nav, 
                                            device=args_cli.device, seed=args_cli.seed)
    if args_cli.nav_warm_start:
        nav_warm_start_path = "./logs/run_xxx/crowd_navigation/2026-04-10_08-19-03/model_1400.pt"
        print('[INFO] Loading pre-trained navigation policy:', nav_warm_start_path)
        runner_nav.load_warm_start(nav_warm_start_path)
    else:
        nav_path = "./logs/nav/asymmetric_rl/2026-03-25_08-03-31/model_220.pt"
        print('[INFO] Loading re-trained navigation policy:', nav_path)
        runner_nav.load(nav_path)
    # *********************** navigation ***********************


    # *********************** co-train locomotion and navigation ***********************
    obs_dict_loco, extras_loco = runner_loco.env.reset()
    if agent_cfg.algorithm.class_name == "Distillation":
        humanoid_hidden_states = runner_loco.alg.student.get_hidden_state()
        if humanoid_hidden_states is None:
            humanoid_hidden_states = torch.zeros(args_cli.num_envs, HIDDEN_SIZE, device=args_cli.device)
        else:
            humanoid_hidden_states = humanoid_hidden_states[0].squeeze(0)
    humanoid_obs = obs_dict_loco['policy']
    # obtain initial global pose from IsaacSim
    init_robot_global_pose_isaac = extras_loco['robot_pose']  # x, y, and yaw
    # inital global pose in navigation environment
    robot_global_pose_nav = torch.tensor(INIT_ROBOT_POSE, device=args_cli.device).expand(args_cli.num_envs, 3).clone()  

    obs_dict_nav, _ = runner_nav.env.reset()
    runner_nav.alg.actor_critic.train() # switch to train mode (for dropout for example)
    lidar = obs_dict_nav['lidar']
    goal_action = obs_dict_nav['goal_action']
    robot_state = obs_dict_nav['robot']
    obstacle_states = obs_dict_nav['obstacles']
    previous_robot_state = obs_dict_nav['robot']
    previous_obstacle_states = obs_dict_nav['obstacles']
    if agent_cfg.algorithm.class_name == "Distillation":
        humanoid = torch.cat((humanoid_obs, humanoid_hidden_states), dim=-1)
    else:
        humanoid = humanoid_obs.detach()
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
        success_count = 0
        
        with torch.inference_mode():
            # Rollout nav
            for i in range(runner_nav.num_steps_per_env):
                # sample action from navigation policy, and use it to update the commands for locomotion policy
                actions_nav = runner_nav.alg.act(humanoid, lidar, goal_action, robot_state, obstacle_states, 
                                                 previous_robot_state, previous_obstacle_states)
                actions_nav_tensor = torch.from_numpy(actions_nav).to(args_cli.device)
                zeros = torch.zeros(actions_nav_tensor.shape[0], 1, device=args_cli.device)
                # insert a zero column into actions_nav_tensor because the y-direction velocity command is always zero
                commands_for_loco = torch.cat((actions_nav_tensor[:, :1], zeros, actions_nav_tensor[:, 1:]), dim=1)
                # manually reset velocity commands for locomotion policy
                if agent_cfg.algorithm.class_name == "Distillation":
                    obs_dict_loco['policy'][:, 52:55] = commands_for_loco
                else:
                    obs_dict_loco['policy'][:, 55:58] = commands_for_loco
                obs_dict_loco['critic'][:, 55:58] = commands_for_loco
                # **************************** Rollout loco ****************************
                terminateds_humanoid = torch.zeros(args_cli.num_envs, dtype=torch.bool, device=args_cli.device)
                truncateds_humanoid = torch.zeros(args_cli.num_envs, dtype=torch.bool, device=args_cli.device)
                rewards_loco_sum = torch.zeros(args_cli.num_envs, dtype=torch.bool, device=args_cli.device)
                for j in range(N_LOCO):
                    actions_loco = policy_loco(obs_dict_loco)

                    # Step the environment
                    obs_dict_loco, rewards_loco, terminateds_loco, truncateds_loco, extras_loco = \
                        runner_loco.env.step(actions_loco.to(args_cli.device))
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
                    dones_loco = terminateds_loco | truncateds_loco
                    indices_dones_loco = torch.where(dones_loco)[0].tolist()
                    if len(indices_dones_loco) > 0:
                        commands_for_loco[indices_dones_loco, :] = \
                            torch.zeros(len(indices_dones_loco), 3, dtype=torch.float32, device=args_cli.device)
                    if agent_cfg.algorithm.class_name == "Distillation":
                        obs_dict_loco['policy'][:, 52:55] = commands_for_loco
                    else:
                        obs_dict_loco['policy'][:, 55:58] = commands_for_loco
                    obs_dict_loco['critic'][:, 55:58] = commands_for_loco
                    terminateds_humanoid = terminateds_humanoid | terminateds_loco
                    truncateds_humanoid = truncateds_humanoid | truncateds_loco
                    
                    if agent_cfg.algorithm.class_name == "Distillation":
                        humanoid_hidden_states = runner_loco.alg.student.get_hidden_state()
                        if humanoid_hidden_states is None:
                            humanoid_hidden_states = torch.zeros(args_cli.num_envs, HIDDEN_SIZE, device=args_cli.device)
                        else:
                            humanoid_hidden_states = humanoid_hidden_states[0].squeeze(0)
                    humanoid_obs = obs_dict_loco['policy']
                robot_global_pose_isaac = extras_loco['robot_pose']
                dones_humanoid = terminateds_humanoid | truncateds_humanoid
                indices_dones_humanoid = torch.where(dones_humanoid)[0].tolist()
                # if any dones during N_LOCO steps
                if len(indices_dones_humanoid) > 0:
                    init_robot_global_pose_isaac[indices_dones_humanoid, :] = robot_global_pose_isaac[indices_dones_humanoid, :]
                # transform global robot pose from isaac to navigation environment
                s_theta = torch.sin(init_robot_global_pose_isaac[:, 2])
                c_theta = torch.cos(init_robot_global_pose_isaac[:, 2])
                dx = robot_global_pose_isaac[:, 0] - init_robot_global_pose_isaac[:, 0]
                dy = robot_global_pose_isaac[:, 1] - init_robot_global_pose_isaac[:, 1]
                robot_global_pose_nav_x = dy * s_theta + dx * c_theta + INIT_ROBOT_POSE[0]
                robot_global_pose_nav_y = dy * c_theta - dx * s_theta + INIT_ROBOT_POSE[1]
                robot_global_pose_nav_theta = robot_global_pose_isaac[:, 2] - init_robot_global_pose_isaac[:, 2] + INIT_ROBOT_POSE[2]
                
                # given the transformed global robot pose, re-compute the actual action for navigation
                actions_nav_tensor_update = torch.zeros(args_cli.num_envs, 4, dtype=torch.float32, device=args_cli.device)
                nav_dx = robot_global_pose_nav_x - robot_global_pose_nav[:, 0]
                nav_dy = robot_global_pose_nav_y - robot_global_pose_nav[:, 1]
                actions_nav_tensor_update[:, 0] = torch.sqrt(nav_dx ** 2 + nav_dy ** 2) / NAV_TIME_STEP
                actions_nav_tensor_update[:, 1] = (robot_global_pose_nav_theta - robot_global_pose_nav[:, 2]) / NAV_TIME_STEP  
                actions_nav_tensor_update[:, 2] = terminateds_humanoid.float()
                actions_nav_tensor_update[:, 3] = truncateds_humanoid.float()
                robot_global_pose_nav[:, 0] = robot_global_pose_nav_x
                robot_global_pose_nav[:, 1] = robot_global_pose_nav_y
                robot_global_pose_nav[:, 2] = robot_global_pose_nav_theta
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
                    init_robot_global_pose_isaac[reset_indices_nav, :] = robot_global_pose_isaac[reset_indices_nav, :]

                    previous_robot_state[reset_indices_nav] = robot_state[reset_indices_nav]
                    previous_obstacle_states[reset_indices_nav] = obstacle_states[reset_indices_nav]

                # update nav terminations    
                if agent_cfg.algorithm.class_name == "Distillation":
                    humanoid = torch.cat((humanoid_obs, humanoid_hidden_states), dim=-1)
                else:
                    humanoid = humanoid_obs.detach()
                lidar = torch.from_numpy(lidar).to(args_cli.device).float()
                goal_action = torch.from_numpy(goal_action).to(args_cli.device).float()
                robot_state = torch.from_numpy(robot_state).to(args_cli.device).float()
                obstacle_states = torch.from_numpy(obstacle_states).to(args_cli.device).float()
                previous_robot_state = torch.from_numpy(previous_robot_state).to(args_cli.device).float()
                previous_obstacle_states = torch.from_numpy(previous_obstacle_states).to(args_cli.device).float()
                rewards_nav = torch.from_numpy(rewards_nav).to(args_cli.device).float()
                # rewards_nav = rewards_nav + rewards_loco_sum * 0.01
                terminateds_nav = torch.from_numpy(terminateds_nav).to(args_cli.device).float()
                
                runner_nav.alg.process_env_step(rewards_nav, terminateds_nav, infos_nav)
                if runner_nav.log_dir is not None:
                    cur_reward_sum += rewards_nav
                    cur_episode_length += 1
                    new_ids = reset_mask_nav.nonzero()[0]
                    rewbuffer.extend(cur_reward_sum[new_ids].cpu().numpy().tolist())
                    lenbuffer.extend(cur_episode_length[new_ids].cpu().numpy().tolist())
                    cur_reward_sum[new_ids] = 0
                    cur_episode_length[new_ids] = 0

                success_count = success_count + np.sum(infos_nav['success'])

            stop_collect = time.time()
            collect_time = stop_collect - start_collect

            # Compute returns
            runner_nav.alg.compute_returns(humanoid, robot_state, obstacle_states)
        
        # update navigation policy
        success_rate_train = success_count / runner_nav.num_steps_per_env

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
                success_rate_train, 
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