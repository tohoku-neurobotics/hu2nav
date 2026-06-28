# SPDX-FileCopyrightText: Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# 
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
# Copyright (c) 2021 ETH Zurich, Nikita Rudin

import time
import os
from collections import deque
import statistics

from torch.utils.tensorboard import SummaryWriter
import torch
import numpy as np

from .ppo_human import PPO
from .actor_critic_human import ActorCritic
from environment.env_wrapper import MultiEnvManager
from environment.env import CrowdSim

import wandb

class OnPolicyRunner:
    def __init__(self,
                 env : MultiEnvManager,
                 env_eval : CrowdSim,
                 log_dir=None,
                 device='cuda:0',
                 seed=0):
        # PyTorch CPU & GPU
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed) # For multi-GPU setups

        self.device = device
        self.env = env
        self.env_eval = env_eval
        self.num_actions = self.env.action_space.shape[0]
        self.goal_action_dim = self.env.observation_space["goal_action"].shape[0]
        self.robot_state_dim = self.env.observation_space["robot"].shape[0]
        self.obstacle_state_dim = self.env.observation_space["obstacles"].shape[1]
        self.lidar_shape = self.env.observation_space["lidar"].shape
        self.save_eval = []

        actor_critic = ActorCritic(self.lidar_shape, 
                                   self.goal_action_dim, 
                                   self.robot_state_dim,
                                   self.obstacle_state_dim, 
                                   self.num_actions).to(self.device)
        
        self.alg = PPO(actor_critic, device=self.device)
        self.num_steps_per_env = 128    # if nav time step is 0.2s,
        self.save_interval = 20  # how many iterations to save
        self.num_obstacles = 7  # set it as env.py

        # init storage and model
        self.alg.init_storage(self.env.num_envs, self.num_steps_per_env, self.num_obstacles,
                              self.lidar_shape,
                              self.goal_action_dim, 
                              self.robot_state_dim, 
                              self.obstacle_state_dim, 
                              self.num_actions)

        # Log
        self.log_dir = log_dir
        self.log_dir_eval = os.path.join(log_dir, 'eval_episodes')
        if not os.path.exists(self.log_dir_eval):
            os.makedirs(self.log_dir_eval)

        self.writer = None
        self.tot_timesteps = 0
        self.tot_time = 0
        self.current_learning_iteration = 0

        self.env.reset()

    def eval_policy(self, it=0, save_all=False, eval_episodes=100, save_txt=True):
        self.alg.actor_critic.eval()
        # px, py, radius, gx, gy, theta
        robot_state_idx = [0, 1, 4, 5, 6, 8]
        success = 0 
        collision = 0
        out_area = 0
        timeout = 0
        success_len = [] 
        for eval_i in range(eval_episodes):
            log_env = {'robot': [],
                       'obstacles': [],
                       'action': []}
            obs_dict_eval, _ = self.env_eval.reset()
            robot_state_eval = obs_dict_eval['robot']
            obstacle_states_eval = obs_dict_eval['obstacles']
            log_env['robot'].append(robot_state_eval[robot_state_idx])
            log_env['obstacles'].append(obstacle_states_eval)
            log_env['action'].append(np.zeros(self.num_actions, dtype=np.float32))
            lidar_eval = obs_dict_eval['lidar']
            goal_action_eval = obs_dict_eval['goal_action']
            lidar_eval = torch.from_numpy(lidar_eval).to(self.device).float()
            goal_action_eval = torch.from_numpy(goal_action_eval).to(self.device).float()
            lidar_eval = lidar_eval.unsqueeze(0)
            goal_action_eval = goal_action_eval.unsqueeze(0)

            robot_state_eval_tensor = torch.from_numpy(robot_state_eval).to(self.device).float()
            obstacle_states_eval_tensor = torch.from_numpy(obstacle_states_eval).to(self.device).float()
            robot_state_eval_tensor = robot_state_eval_tensor.unsqueeze(0)
            obstacle_states_eval_tensor = obstacle_states_eval_tensor.unsqueeze(0)

            done_eval = False
            episode_len = 0
            while not done_eval:
                with torch.no_grad():
                    action_eval = self.alg.actor_critic.act_inference(robot_state_eval_tensor, obstacle_states_eval_tensor)
                action_eval_flatten = action_eval.flatten()
                obs_dict_eval, _, terminated_eval, truncated_eval, info_eval = self.env_eval.step(action_eval_flatten)
                robot_state_eval = obs_dict_eval['robot']
                obstacle_states_eval = obs_dict_eval['obstacles']
                log_env['robot'].append(robot_state_eval[robot_state_idx])
                log_env['obstacles'].append(obstacle_states_eval)
                log_env['action'].append(action_eval_flatten)
                lidar_eval = obs_dict_eval['lidar']
                goal_action_eval = obs_dict_eval['goal_action']
                lidar_eval = torch.from_numpy(lidar_eval).to(self.device).float()
                goal_action_eval = torch.from_numpy(goal_action_eval).to(self.device).float()
                lidar_eval = lidar_eval.unsqueeze(0)
                goal_action_eval = goal_action_eval.unsqueeze(0)
                
                robot_state_eval_tensor = torch.from_numpy(robot_state_eval).to(self.device).float()
                obstacle_states_eval_tensor = torch.from_numpy(obstacle_states_eval).to(self.device).float()
                robot_state_eval_tensor = robot_state_eval_tensor.unsqueeze(0)
                obstacle_states_eval_tensor = obstacle_states_eval_tensor.unsqueeze(0)
                episode_len = episode_len + 1
                done_eval = terminated_eval or truncated_eval
                if done_eval:
                    if info_eval['success']:
                        success = success + 1
                        success_len.append(episode_len)
                        save_log_env_file = 'it_' + str(it) + '_eval_' + str(eval_i) + '_success.npz'
                        print(eval_i, ' episode success')
                    elif info_eval['collision']:
                        collision = collision + 1
                        save_log_env_file = 'it_' + str(it) + '_eval_' + str(eval_i) + '_failure_collision.npz'
                        print(eval_i, ' episode collision')
                    elif info_eval['out_area']:
                        out_area = out_area + 1
                        save_log_env_file = 'it_' + str(it) + '_eval_' + str(eval_i) + '_failure_out_area.npz'
                        print(eval_i, ' episode out_area')
                    elif info_eval['timeout']:
                        timeout = timeout + 1
                        save_log_env_file = 'it_' + str(it) + '_eval_' + str(eval_i) + '_failure_timeout.npz'
                        print(eval_i, ' episode timeout')
                    else:
                        raise NotImplementedError(info_eval)
            if eval_i < 10 or save_all:
                eval_file_name = os.path.join(self.log_dir_eval, save_log_env_file)
                np.savez_compressed(eval_file_name, **log_env)
        success_rate = success / eval_episodes
        collision_rate = collision / eval_episodes
        out_area_rate = out_area / eval_episodes
        timeout_rate = timeout / eval_episodes
        if len(success_len) > 0:
            navigation_len = sum(success_len) / len(success_len)
        else:
            navigation_len = 250
        print('success, collision, out_area, timeout, nav_time: ')
        print(success_rate, collision_rate, out_area_rate, timeout_rate, navigation_len)
        if save_txt:
            self.save_eval.append(np.array([it, success_rate, collision_rate, out_area_rate, timeout_rate, navigation_len], 
                                            dtype=np.float32))
            save_eval_np = np.array(self.save_eval)
            np.savetxt(os.path.join(self.log_dir, 'eval.txt'), save_eval_np)
        self.alg.actor_critic.train()
    
    def learn(self, num_learning_iterations):
        # initialize writer
        if self.log_dir is not None and self.writer is None:
            self.writer = SummaryWriter(log_dir=self.log_dir, flush_secs=10)
        obs_dict, _ = self.env.reset()

        lidar = obs_dict['lidar']
        goal_action = obs_dict['goal_action']
        robot_state = obs_dict['robot']
        obstacle_states = obs_dict['obstacles']

        previous_robot_state = obs_dict['robot']
        previous_obstacle_states = obs_dict['obstacles']

        lidar = torch.from_numpy(lidar).to(self.device).float()
        goal_action = torch.from_numpy(goal_action).to(self.device).float()
        robot_state = torch.from_numpy(robot_state).to(self.device).float()
        obstacle_states = torch.from_numpy(obstacle_states).to(self.device).float()
        previous_robot_state = torch.from_numpy(previous_robot_state).to(self.device).float()
        previous_obstacle_states = torch.from_numpy(previous_obstacle_states).to(self.device).float()

        self.alg.actor_critic.train() # switch to train mode (for dropout for example)
        
        rewbuffer = deque(maxlen=100)
        lenbuffer = deque(maxlen=100)
        cur_reward_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
        cur_episode_length = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)

        tot_iter = self.current_learning_iteration + num_learning_iterations
        for it in range(self.current_learning_iteration, tot_iter):
            start = time.time()
            success_count = 0
            # Rollout
            with torch.inference_mode():
                for i in range(self.num_steps_per_env):
                    actions = self.alg.act(lidar, goal_action, robot_state, obstacle_states, 
                                           previous_robot_state, previous_obstacle_states)

                    obs_dict, rewards, terminateds, truncateds, infos = self.env.step(actions)

                    previous_robot_state = robot_state.cpu().numpy()
                    previous_obstacle_states = obstacle_states.cpu().numpy()
                    lidar = obs_dict['lidar']
                    goal_action = obs_dict['goal_action']
                    robot_state = obs_dict['robot']
                    obstacle_states = obs_dict['obstacles']

                    reset_mask = np.logical_or(terminateds, truncateds)
                    reset_indexes = np.where(reset_mask)[0]
                    if len(reset_indexes) > 0:
                        previous_robot_state[reset_indexes] = robot_state[reset_indexes]
                        previous_obstacle_states[reset_indexes] = obstacle_states[reset_indexes]

                    lidar = torch.from_numpy(lidar).to(self.device).float()
                    goal_action = torch.from_numpy(goal_action).to(self.device).float()
                    robot_state = torch.from_numpy(robot_state).to(self.device).float()
                    obstacle_states = torch.from_numpy(obstacle_states).to(self.device).float()
                    previous_robot_state = torch.from_numpy(previous_robot_state).to(self.device).float()
                    previous_obstacle_states = torch.from_numpy(previous_obstacle_states).to(self.device).float()

                    rewards = torch.from_numpy(rewards).to(self.device).float()
                    terminateds = torch.from_numpy(terminateds).to(self.device).float()
                    
                    self.alg.process_env_step(rewards, terminateds, infos)
                    success_count = success_count + np.sum(infos['success'])
                    
                    if self.log_dir is not None:
                        cur_reward_sum += rewards
                        cur_episode_length += 1
                        new_ids = reset_mask.nonzero()[0]
                        rewbuffer.extend(cur_reward_sum[new_ids].cpu().numpy().tolist())
                        lenbuffer.extend(cur_episode_length[new_ids].cpu().numpy().tolist())
                        cur_reward_sum[new_ids] = 0
                        cur_episode_length[new_ids] = 0

                stop = time.time()
                collection_time = stop - start

                # Learning step
                start = stop
                self.alg.compute_returns(robot_state, obstacle_states)

                # evaluate policy
                if it % 20 == 0:
                    self.eval_policy(it=it)
            success_rate_train = success_count / self.num_steps_per_env
            mean_value_loss, mean_surrogate_loss, mean_autoenc_loss = self.alg.update()
            stop = time.time()
            learn_time = stop - start
            if self.log_dir is not None:
                self.log(locals())
            if it % self.save_interval == 0:
                self.save(os.path.join(self.log_dir, 'model_{}.pt'.format(it)))
        
        self.current_learning_iteration += num_learning_iterations
        self.save(os.path.join(self.log_dir, 'model_{}.pt'.format(self.current_learning_iteration)))

    def log(self, locs, width=80, pad=35):
        self.tot_timesteps += self.num_steps_per_env * self.env.num_envs
        self.tot_time += locs['collection_time'] + locs['learn_time']
        iteration_time = locs['collection_time'] + locs['learn_time']

        mean_std = self.alg.actor_critic.log_std.mean()
        fps = int(self.num_steps_per_env * self.env.num_envs / (locs['collection_time'] + locs['learn_time']))

        self.writer.add_scalar('Loss/value_function', locs['mean_value_loss'], locs['it'])
        self.writer.add_scalar('Loss/surrogate', locs['mean_surrogate_loss'], locs['it'])
        self.writer.add_scalar('Loss/autoenc_function', locs['mean_autoenc_loss'], locs['it'])
        self.writer.add_scalar('Loss/learning_rate', self.alg.learning_rate, locs['it'])
        self.writer.add_scalar('Policy/mean_noise_std', mean_std.item(), locs['it'])
        self.writer.add_scalar('Perf/total_fps', fps, locs['it'])
        self.writer.add_scalar('Perf/collection time', locs['collection_time'], locs['it'])
        self.writer.add_scalar('Perf/learning_time', locs['learn_time'], locs['it'])

        # wandb.log({'Loss/value_function': locs['mean_value_loss'],
        #            'Loss/surrogate': locs['mean_surrogate_loss'],
        #            'Loss/autoenc_function': locs['mean_autoenc_loss'],
        #            'Loss/learning_rate': self.alg.learning_rate,
        #            'Policy/mean_noise_std': mean_std.item(),
        #            'Perf/total_fps': fps,
        #            'Perf/collection time': locs['collection_time'],
        #            'Perf/learning_time': locs['learn_time']}, step=locs['it'])
        
        self.writer.add_scalar('train/success_rate_train', locs['success_rate_train'], locs['it'])
        if len(locs['rewbuffer']) > 0:
            self.writer.add_scalar('Train/mean_reward', statistics.mean(locs['rewbuffer']), locs['it'])
            self.writer.add_scalar('Train/mean_episode_length', statistics.mean(locs['lenbuffer']), locs['it'])
            # wandb.log({'Train/mean_reward': statistics.mean(locs['rewbuffer']),
            #            'Train/mean_episode_length': statistics.mean(locs['lenbuffer'])}, step=locs['it'])
            self.writer.add_scalar('Train/mean_reward/time', statistics.mean(locs['rewbuffer']), self.tot_time)
            self.writer.add_scalar('Train/mean_episode_length/time', statistics.mean(locs['lenbuffer']), self.tot_time)
            # wandb.log({'Train/mean_reward/time': statistics.mean(locs['rewbuffer']),
            #            'Train/mean_episode_length/time': statistics.mean(locs['lenbuffer'])}, step=self.tot_time)

        str = f" \033[1m Learning iteration {locs['it']}/{self.current_learning_iteration + locs['num_learning_iterations']} \033[0m "

        if len(locs['rewbuffer']) > 0:
            log_string = (f"""{'#' * width}\n"""
                          f"""{str.center(width, ' ')}\n\n"""
                          f"""{'Computation:':>{pad}} {fps:.0f} steps/s (collection: {locs[
                            'collection_time']:.3f}s, learning {locs['learn_time']:.3f}s)\n"""
                          f"""{'Value function loss:':>{pad}} {locs['mean_value_loss']:.4f}\n"""
                          f"""{'Surrogate loss:':>{pad}} {locs['mean_surrogate_loss']:.4f}\n"""
                          f"""{'Autoenc function loss:':>{pad}} {locs['mean_autoenc_loss']:.4f}\n"""
                          f"""{'Mean action noise std:':>{pad}} {mean_std.item():.2f}\n"""
                          f"""{'Mean reward:':>{pad}} {statistics.mean(locs['rewbuffer']):.2f}\n"""
                          f"""{'Mean episode length:':>{pad}} {statistics.mean(locs['lenbuffer']):.2f}\n""")

        else:
            log_string = (f"""{'#' * width}\n"""
                          f"""{str.center(width, ' ')}\n\n"""
                          f"""{'Computation:':>{pad}} {fps:.0f} steps/s (collection: {locs[
                            'collection_time']:.3f}s, learning {locs['learn_time']:.3f}s)\n"""
                          f"""{'Value function loss:':>{pad}} {locs['mean_value_loss']:.4f}\n"""
                          f"""{'Surrogate loss:':>{pad}} {locs['mean_surrogate_loss']:.4f}\n"""
                          f"""{'Autoenc function loss:':>{pad}} {locs['mean_autoenc_loss']:.4f}\n"""
                          f"""{'Mean action noise std:':>{pad}} {mean_std.item():.2f}\n""")

        log_string += (f"""{'-' * width}\n"""
                       f"""{'Total timesteps:':>{pad}} {self.tot_timesteps}\n"""
                       f"""{'Iteration time:':>{pad}} {iteration_time:.2f}s\n"""
                       f"""{'Total time:':>{pad}} {self.tot_time:.2f}s\n"""
                       f"""{'ETA:':>{pad}} {self.tot_time / (locs['it'] + 1) * (
                               locs['num_learning_iterations'] - locs['it']):.1f}s\n""")
        print(log_string)

    def save(self, path, infos=None):
        torch.save({
            'actor_state_dict': self.alg.actor_critic.actor.state_dict(),
            'critic_state_dict': self.alg.actor_critic.critic.state_dict(),
            'encoder_obstacles_1_state_dict': self.alg.actor_critic.encoder_obstacles_1.state_dict(),
            'encoder_obstacles_2_state_dict': self.alg.actor_critic.encoder_obstacles_2.state_dict(),
            'decoder_obstacle_state_dict': self.alg.actor_critic.decoder_obstacle.state_dict(),
            'optimizer_state_dict': self.alg.optimizer.state_dict(),
            'iter': self.current_learning_iteration,
            'infos': infos,
            }, path)

    def load(self, path, load_optimizer=True):
        loaded_dict = torch.load(path, map_location=self.device)
        self.alg.actor_critic.actor.load_state_dict(loaded_dict['actor_state_dict'])
        self.alg.actor_critic.critic.load_state_dict(loaded_dict['critic_state_dict'])
        self.alg.actor_critic.encoder_obstacles_1.load_state_dict(loaded_dict['encoder_obstacles_1_state_dict'])
        self.alg.actor_critic.encoder_obstacles_2.load_state_dict(loaded_dict['encoder_obstacles_2_state_dict'])
        self.alg.actor_critic.decoder_obstacle.load_state_dict(loaded_dict['decoder_obstacle_state_dict'])
        if load_optimizer:
            self.alg.optimizer.load_state_dict(loaded_dict['optimizer_state_dict'])
        self.current_learning_iteration = loaded_dict['iter']
        return loaded_dict['infos']

    def get_inference_policy(self, device=None):
        self.alg.actor_critic.eval() # switch to evaluation mode (dropout for example)
        if device is not None:
            self.alg.actor_critic.to(device)
        return self.alg.actor_critic.act_inference
    
    def export_policy_to_onnx(self, path: str) -> None:
        """Export the model into an ONNX file."""

        filename_encoder_lidar = 'encoder_lidar.onnx'
        filename_actor = 'actor.onnx'
        if not os.path.exists(path):
            os.makedirs(path, exist_ok=True)
        save_path_encoder_lidar = os.path.join(path, filename_encoder_lidar)
        save_path_actor = os.path.join(path, filename_actor)

        self.alg.actor_critic.encoder_lidar.eval()
        dummy_lidar = torch.zeros(1, *self.lidar_shape).to(self.device)
        print(dummy_lidar.shape)
        # Trace and save the model
        torch.onnx.export(
            self.alg.actor_critic.encoder_lidar,
            dummy_lidar,
            save_path_encoder_lidar,
            export_params=True,
            opset_version=12,
            input_names=['lidar_input'],
            output_names=['lidar_features'],
            dynamic_axes={'lidar_input': {0: 'batch_size'}, 'lidar_features': {0: 'batch_size'}}
        )

        self.alg.actor_critic.actor.eval()
        dummy_actor_input = torch.zeros(1, 64 + 4).to(self.device)
        torch.onnx.export(
            self.alg.actor_critic.actor,
            dummy_actor_input,
            save_path_actor,
            export_params=True,
            opset_version=12,
            input_names=['combined_features'],
            output_names=['actions'],
            dynamic_axes={'combined_features': {0: 'batch_size'}, 'actions': {0: 'batch_size'}}
        )
