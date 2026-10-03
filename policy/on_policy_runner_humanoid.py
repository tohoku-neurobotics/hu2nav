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

from .ppo import PPO
from .actor_critic import ActorCritic
from environment.env_wrapper import MultiEnvManager

class OnPolicyRunnerHumanoid:
    def __init__(self,
                 env : MultiEnvManager,
                 humanoid_shape,
                 log_dir=None,
                 device='cuda:0',
                 seed=0):
        # PyTorch CPU & GPU
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed) # For multi-GPU setups

        self.device = device
        self.env = env
        self.num_actions = self.env.action_space.shape[0]
        self.goal_action_dim = self.env.observation_space["goal_action"].shape[0]
        self.robot_state_dim = self.env.observation_space["robot"].shape[0]
        self.obstacle_state_dim = self.env.observation_space["obstacles"].shape[1]
        self.lidar_shape = self.env.observation_space["lidar"].shape
        self.humanoid_shape = humanoid_shape

        actor_critic = ActorCritic(self.humanoid_shape,
                                   self.lidar_shape, 
                                   self.goal_action_dim, 
                                   self.robot_state_dim,
                                   self.obstacle_state_dim, 
                                   self.num_actions).to(self.device)
        
        self.alg = PPO(actor_critic, device=self.device)
        self.num_steps_per_env = 128
        self.save_interval = 20  # how many iterations to save
        self.num_obstacles = 7  # set it as env.py

        # init storage and model
        self.alg.init_storage(self.env.num_envs, self.num_steps_per_env, self.num_obstacles,
                              self.humanoid_shape, self.lidar_shape,
                              self.goal_action_dim, 
                              self.robot_state_dim, 
                              self.obstacle_state_dim, 
                              self.num_actions)

        # Log
        self.log_dir = log_dir
        self.writer = None
        if self.log_dir is not None and self.writer is None:
            self.writer = SummaryWriter(log_dir=self.log_dir, flush_secs=10)
        self.tot_timesteps = 0
        self.tot_time = 0
        self.current_learning_iteration = 0

        self.env.reset()
    
    def learn(self, num_learning_iterations):
        
        obs_dict, _ = self.env.reset()

        humanoid = obs_dict['humanoid']
        lidar = obs_dict['lidar']
        goal_action = obs_dict['goal_action']
        robot_state = obs_dict['robot']
        obstacle_states = obs_dict['obstacles']

        previous_robot_state = obs_dict['robot']
        previous_obstacle_states = obs_dict['obstacles']

        humanoid = torch.from_numpy(humanoid).to(self.device).float()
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
                    actions = self.alg.act(humanoid, lidar, goal_action, robot_state, obstacle_states, 
                                           previous_robot_state, previous_obstacle_states)

                    obs_dict, rewards, terminateds, truncateds, infos = self.env.step(actions)

                    previous_robot_state = robot_state.cpu().numpy()
                    previous_obstacle_states = obstacle_states.cpu().numpy()
                    humanoid = obs_dict['humanoid']
                    lidar = obs_dict['lidar']
                    goal_action = obs_dict['goal_action']
                    robot_state = obs_dict['robot']
                    obstacle_states = obs_dict['obstacles']

                    reset_mask = np.logical_or(terminateds, truncateds)
                    reset_indexes = np.where(reset_mask)[0]
                    if len(reset_indexes) > 0:
                        previous_robot_state[reset_indexes] = robot_state[reset_indexes]
                        previous_obstacle_states[reset_indexes] = obstacle_states[reset_indexes]

                    humanoid = torch.from_numpy(humanoid).to(self.device).float()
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
                self.alg.compute_returns(humanoid, robot_state, obstacle_states)
            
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

        
        self.writer.add_scalar('train/success_rate_train', locs['success_rate_train'], locs['it'])
        if len(locs['rewbuffer']) > 0:
            self.writer.add_scalar('Train/mean_reward', statistics.mean(locs['rewbuffer']), locs['it'])
            self.writer.add_scalar('Train/mean_episode_length', statistics.mean(locs['lenbuffer']), locs['it'])
            self.writer.add_scalar('Train/mean_reward/time', statistics.mean(locs['rewbuffer']), self.tot_time)
            self.writer.add_scalar('Train/mean_episode_length/time', statistics.mean(locs['lenbuffer']), self.tot_time)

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

    def log_nav(self, it, num_learning_iterations, 
                      collect_time, learn_time_nav, 
                      mean_value_loss, mean_surrogate_loss, mean_autoenc_loss, 
                      success_rate_train, fall_rate_train, 
                      collision_rate_train, timeout_rate_train, out_area_rate_train,
                      rewbuffer: deque,
                      lenbuffer: deque,
                      width=80, pad=35):
        self.tot_timesteps += self.num_steps_per_env * self.env.num_envs
        self.tot_time += collect_time + learn_time_nav
        iteration_time = collect_time + learn_time_nav

        mean_std = self.alg.actor_critic.log_std.mean()
        fps = int(self.num_steps_per_env * self.env.num_envs / (collect_time + learn_time_nav))

        self.writer.add_scalar('Loss/value_function', mean_value_loss, it)
        self.writer.add_scalar('Loss/surrogate', mean_surrogate_loss, it)
        self.writer.add_scalar('Loss/autoenc_function', mean_autoenc_loss, it)
        self.writer.add_scalar('Loss/learning_rate', self.alg.learning_rate, it)
        self.writer.add_scalar('Policy/mean_noise_std', mean_std.item(), it)
        self.writer.add_scalar('Perf/total_fps', fps, it)
        self.writer.add_scalar('Perf/collection time', collect_time, it)
        self.writer.add_scalar('Perf/learning_time', learn_time_nav, it)
        self.writer.add_scalar('train/success_rate_train', success_rate_train, it)
        self.writer.add_scalar('train/fall_rate_train', fall_rate_train, it)
        self.writer.add_scalar('train/collision_rate_train', collision_rate_train, it)
        self.writer.add_scalar('train/timeout_rate_train', timeout_rate_train, it)
        self.writer.add_scalar('train/out_area_rate_train', out_area_rate_train, it)
        
        if len(rewbuffer) > 0:
            self.writer.add_scalar('Train/mean_reward', statistics.mean(rewbuffer), it)
            self.writer.add_scalar('Train/mean_episode_length', statistics.mean(lenbuffer), it)
            self.writer.add_scalar('Train/mean_reward/time', statistics.mean(rewbuffer), self.tot_time)
            self.writer.add_scalar('Train/mean_episode_length/time', statistics.mean(lenbuffer), self.tot_time)

        str = f" \033[1m Learning iteration {it}/{num_learning_iterations} \033[0m "

        if len(rewbuffer) > 0:
            log_string = (f"""{'#' * width}\n"""
                          f"""{str.center(width, ' ')}\n\n"""
                          f"""{'Computation:':>{pad}} {fps:.0f} steps/s (collection: {collect_time:.3f}s, learning {learn_time_nav:.3f}s)\n"""
                          f"""{'Value function loss:':>{pad}} {mean_value_loss:.4f}\n"""
                          f"""{'Surrogate loss:':>{pad}} {mean_surrogate_loss:.4f}\n"""
                          f"""{'Autoenc function loss:':>{pad}} {mean_autoenc_loss:.4f}\n"""
                          f"""{'Mean action noise std:':>{pad}} {mean_std.item():.2f}\n"""
                          f"""{'Mean reward:':>{pad}} {statistics.mean(rewbuffer):.2f}\n"""
                          f"""{'Mean episode length:':>{pad}} {statistics.mean(lenbuffer):.2f}\n"""
                          f"""{'success_rate_train:':>{pad}} {success_rate_train:.2f}\n"""
                          f"""{'fall_rate_train:':>{pad}} {fall_rate_train:.2f}\n"""
                          f"""{'collision_rate_train:':>{pad}} {collision_rate_train:.2f}\n"""
                          f"""{'timeout_rate_train:':>{pad}} {timeout_rate_train:.2f}\n"""
                          f"""{'out_area_rate_train:':>{pad}} {out_area_rate_train:.2f}\n""")

        else:
            log_string = (f"""{'#' * width}\n"""
                          f"""{str.center(width, ' ')}\n\n"""
                          f"""{'Computation:':>{pad}} {fps:.0f} steps/s (collection: {collect_time:.3f}s, learning {learn_time_nav:.3f}s)\n"""
                          f"""{'Value function loss:':>{pad}} {mean_value_loss:.4f}\n"""
                          f"""{'Surrogate loss:':>{pad}} {mean_surrogate_loss:.4f}\n"""
                          f"""{'Autoenc function loss:':>{pad}} {mean_autoenc_loss:.4f}\n"""
                          f"""{'Mean action noise std:':>{pad}} {mean_std.item():.2f}\n""")

        log_string += (f"""{'-' * width}\n"""
                       f"""{'Total timesteps:':>{pad}} {self.tot_timesteps}\n"""
                       f"""{'Iteration time:':>{pad}} {iteration_time:.2f}s\n"""
                       f"""{'Total time:':>{pad}} {self.tot_time:.2f}s\n"""
                       f"""{'ETA:':>{pad}} {self.tot_time / (it + 1) * (
                               num_learning_iterations - it):.1f}s\n""")
        print(log_string)

    def save(self, path, infos=None):

        torch.save({
            'actor_state_dict': self.alg.actor_critic.actor.state_dict(),
            'critic_state_dict': self.alg.actor_critic.critic.state_dict(),
            'actor_humanoid_state_dict': self.alg.actor_critic.actor_encoder_humanoid.state_dict(),
            'critic_humanoid_state_dict': self.alg.actor_critic.critic_encoder_humanoid.state_dict(),
            'encoder_lidar_state_dict': self.alg.actor_critic.encoder_lidar.state_dict(),
            'encoder_obstacles_1_state_dict': self.alg.actor_critic.encoder_obstacles_1.state_dict(),
            'encoder_obstacles_2_state_dict': self.alg.actor_critic.encoder_obstacles_2.state_dict(),
            'decoder_obstacle_state_dict': self.alg.actor_critic.decoder_obstacle.state_dict(),
            'optimizer_state_dict': self.alg.optimizer.state_dict(),
            'iter': self.current_learning_iteration,
            'infos': infos,
            }, path)
        
    def load_warm_start(self, path):
        loaded_dict = torch.load(path, map_location=self.device)
        self.alg.actor_critic.encoder_lidar.load_state_dict(loaded_dict['encoder_lidar_state_dict'])
        self.alg.actor_critic.encoder_obstacles_1.load_state_dict(loaded_dict['encoder_obstacles_1_state_dict'])
        self.alg.actor_critic.encoder_obstacles_2.load_state_dict(loaded_dict['encoder_obstacles_2_state_dict'])
        self.alg.actor_critic.decoder_obstacle.load_state_dict(loaded_dict['decoder_obstacle_state_dict'])
        self.alg.actor_critic.actor_warmup.load_state_dict(loaded_dict['actor_state_dict'])
        self.alg.actor_critic.critic_warmup.load_state_dict(loaded_dict['critic_state_dict'])
        with torch.no_grad():
            for param in self.alg.actor_critic.actor.parameters():
                param.zero_()
            for param in self.alg.actor_critic.actor_encoder_humanoid.parameters():
                param.zero_()
        with torch.no_grad():
            for param in self.alg.actor_critic.critic.parameters():
                param.zero_()
            for param in self.alg.actor_critic.critic_encoder_humanoid.parameters():
                param.zero_()
        warmup_index = self.alg.actor_critic.encoder_humanoid_out_dim
        with torch.no_grad():
            self.alg.actor_critic.actor[0].weight[:, warmup_index:].copy_(self.alg.actor_critic.actor_warmup[0].weight)
            self.alg.actor_critic.actor[0].bias.copy_(self.alg.actor_critic.actor_warmup[0].bias)
            
            # Now copy all remaining layers (1 to end)
            for i in range(1, len(self.alg.actor_critic.actor_warmup)):
                if hasattr(self.alg.actor_critic.actor_warmup[i], 'weight'):
                    self.alg.actor_critic.actor[i].load_state_dict(self.alg.actor_critic.actor_warmup[i].state_dict())
        with torch.no_grad():
            self.alg.actor_critic.critic[0].weight[:, warmup_index:].copy_(self.alg.actor_critic.critic_warmup[0].weight)
            self.alg.actor_critic.critic[0].bias.copy_(self.alg.actor_critic.critic_warmup[0].bias)
            
            # Now copy all remaining layers (1 to end)
            for i in range(1, len(self.alg.actor_critic.critic_warmup)):
                if hasattr(self.alg.actor_critic.critic_warmup[i], 'weight'):
                    self.alg.actor_critic.critic[i].load_state_dict(self.alg.actor_critic.critic_warmup[i].state_dict())

    def load(self, path, load_optimizer=True):
        loaded_dict = torch.load(path, map_location=self.device)
        self.alg.actor_critic.actor_encoder_humanoid.load_state_dict(loaded_dict['actor_humanoid_state_dict'])
        self.alg.actor_critic.critic_encoder_humanoid.load_state_dict(loaded_dict['critic_humanoid_state_dict'])
        self.alg.actor_critic.actor.load_state_dict(loaded_dict['actor_state_dict'])
        self.alg.actor_critic.critic.load_state_dict(loaded_dict['critic_state_dict'])
        self.alg.actor_critic.encoder_lidar.load_state_dict(loaded_dict['encoder_lidar_state_dict'])
        self.alg.actor_critic.encoder_obstacles_1.load_state_dict(loaded_dict['encoder_obstacles_1_state_dict'])
        self.alg.actor_critic.encoder_obstacles_2.load_state_dict(loaded_dict['encoder_obstacles_2_state_dict'])
        self.alg.actor_critic.decoder_obstacle.load_state_dict(loaded_dict['decoder_obstacle_state_dict'])
        if load_optimizer:
            self.alg.optimizer.load_state_dict(loaded_dict['optimizer_state_dict'])
        self.current_learning_iteration = loaded_dict['iter']
        return loaded_dict['infos']
    
    def export_policy_to_onnx(self, path: str) -> None:
        """Export the model into an ONNX file."""

        filename_encoder_humanoid = 'encoder_humanoid.onnx'
        filename_encoder_lidar = 'encoder_lidar.onnx'
        filename_actor = 'actor.onnx'
        if not os.path.exists(path):
            os.makedirs(path, exist_ok=True)
        save_path_encoder_humanoid = os.path.join(path, filename_encoder_humanoid)
        save_path_encoder_lidar = os.path.join(path, filename_encoder_lidar)
        save_path_actor = os.path.join(path, filename_actor)

        self.alg.actor_critic.actor_encoder_humanoid.eval()
        dummy_encoder_humanoid_input = torch.zeros(1, 107 + 256).to(self.device)
        torch.onnx.export(
            self.alg.actor_critic.actor_encoder_humanoid,
            dummy_encoder_humanoid_input,
            save_path_encoder_humanoid,
            export_params=True,
            opset_version=12,
            input_names=['humanoid_input'],
            output_names=['humanoid_features'],
            dynamic_axes={'humanoid_input': {0: 'batch_size'}, 'humanoid_features': {0: 'batch_size'}}
        )

        self.alg.actor_critic.encoder_lidar.eval()
        dummy_lidar = torch.zeros(1, *self.lidar_shape).to(self.device)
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
        dummy_actor_input = torch.zeros(1, 64 + 64 + 4).to(self.device)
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

    def export_policy_to_jit(self, path: str) -> None:
        """Export the model into PyTorch JIT (TorchScript) files."""
        import os
        import torch

        filename_encoder_humanoid = 'encoder_humanoid.pt'
        filename_encoder_lidar = 'encoder_lidar.pt'
        filename_actor = 'actor.pt'
        
        if not os.path.exists(path):
            os.makedirs(path, exist_ok=True)
            
        save_path_encoder_humanoid = os.path.join(path, filename_encoder_humanoid)
        save_path_encoder_lidar = os.path.join(path, filename_encoder_lidar)
        save_path_actor = os.path.join(path, filename_actor)

        # 1. Export Humanoid Encoder
        self.alg.actor_critic.actor_encoder_humanoid.eval()
        dummy_encoder_humanoid_input = torch.zeros(1, 107 + 256).to(self.device)
        with torch.no_grad():
            traced_encoder_humanoid = torch.jit.trace(
                self.alg.actor_critic.actor_encoder_humanoid, 
                dummy_encoder_humanoid_input
            )
        traced_encoder_humanoid.save(save_path_encoder_humanoid)

        # 2. Export Lidar Encoder
        self.alg.actor_critic.encoder_lidar.eval()
        dummy_lidar = torch.zeros(1, *self.lidar_shape).to(self.device)
        with torch.no_grad():
            traced_encoder_lidar = torch.jit.trace(
                self.alg.actor_critic.encoder_lidar, 
                dummy_lidar
            )
        traced_encoder_lidar.save(save_path_encoder_lidar)

        # 3. Export Actor
        self.alg.actor_critic.actor.eval()
        dummy_actor_input = torch.zeros(1, 64 + 64 + 4).to(self.device)
        with torch.no_grad():
            traced_actor = torch.jit.trace(
                self.alg.actor_critic.actor, 
                dummy_actor_input
            )
        traced_actor.save(save_path_actor)

    def get_inference_policy(self, device=None):
        self.alg.actor_critic.eval() # switch to evaluation mode (dropout for example)
        if device is not None:
            self.alg.actor_critic.to(device)
        return self.alg.actor_critic.act_inference
    
