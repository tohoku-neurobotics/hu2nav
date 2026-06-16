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

import torch

class RolloutStorage:
    class Transition:
        def __init__(self):
            self.humanoid = None
            self.lidar = None
            self.goal_action = None
            self.robot_state = None
            self.obstacle_states = None
            self.previous_robot_state = None
            self.previous_obstacle_states = None
            self.actions = None
            self.rewards = None
            self.terminateds = None
            self.values = None
            self.actions_log_prob = None
            self.action_mean = None
            self.action_sigma = None
        
        def clear(self):
            self.__init__()

    def __init__(self, num_envs, num_transitions_per_env, num_obstacles,
                       humanoid_shape, lidar_shape, goal_action_dim, robot_state_dim, obstacle_state_dim, num_actions, 
                       device="cpu"):

        self.device = device

        self.humanoid_shape = humanoid_shape   # default, 1 * 10 * 107
        self.lidar_shape = lidar_shape
        self.goal_action_dim = goal_action_dim
        self.robot_state_dim = robot_state_dim
        self.obstacle_state_dim = obstacle_state_dim
        self.num_actions = num_actions

        # Core
        self.humanoid = torch.zeros(num_transitions_per_env, num_envs, *humanoid_shape, device=self.device)
        self.lidar = torch.zeros(num_transitions_per_env, num_envs, *lidar_shape, device=self.device)
        self.goal_action = torch.zeros(num_transitions_per_env, num_envs, goal_action_dim, device=self.device)
        self.robot_state = torch.zeros(num_transitions_per_env, num_envs, robot_state_dim, device=self.device)
        self.obstacle_states = torch.zeros(num_transitions_per_env, num_envs, num_obstacles, obstacle_state_dim, device=self.device)
        self.previous_robot_state = torch.zeros(num_transitions_per_env, num_envs, robot_state_dim, device=self.device)
        self.previous_obstacle_states = torch.zeros(num_transitions_per_env, num_envs, num_obstacles, obstacle_state_dim, device=self.device)
        self.rewards = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)
        self.actions = torch.zeros(num_transitions_per_env, num_envs, num_actions, device=self.device)
        self.terminateds = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device).byte()

        # For PPO
        self.actions_log_prob = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)
        self.values = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)
        self.returns = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)
        self.advantages = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)
        self.mu = torch.zeros(num_transitions_per_env, num_envs, num_actions, device=self.device)
        self.sigma = torch.zeros(num_transitions_per_env, num_envs, num_actions, device=self.device)

        self.num_transitions_per_env = num_transitions_per_env
        self.num_envs = num_envs

        # rnn
        self.saved_hidden_states_a = None
        self.saved_hidden_states_c = None

        self.step = 0

    def add_transitions(self, transition: Transition):
        if self.step >= self.num_transitions_per_env:
            raise AssertionError("Rollout buffer overflow")
        self.humanoid[self.step].copy_(transition.humanoid)
        self.lidar[self.step].copy_(transition.lidar)
        self.goal_action[self.step].copy_(transition.goal_action)
        self.robot_state[self.step].copy_(transition.robot_state)
        self.obstacle_states[self.step].copy_(transition.obstacle_states)
        self.previous_robot_state[self.step].copy_(transition.previous_robot_state)
        self.previous_obstacle_states[self.step].copy_(transition.previous_obstacle_states)

        self.actions[self.step].copy_(transition.actions)
        self.rewards[self.step].copy_(transition.rewards.view(-1, 1))
        self.terminateds[self.step].copy_(transition.terminateds.view(-1, 1))
        self.values[self.step].copy_(transition.values)
        self.actions_log_prob[self.step].copy_(transition.actions_log_prob.view(-1, 1))
        self.mu[self.step].copy_(transition.action_mean)
        self.sigma[self.step].copy_(transition.action_sigma)
        self.step += 1

    def clear(self):
        self.step = 0

    def compute_returns(self, last_values, gamma, lam):
        advantage = 0
        for step in reversed(range(self.num_transitions_per_env)):
            if step == self.num_transitions_per_env - 1:
                next_values = last_values
            else:
                next_values = self.values[step + 1]
            next_is_not_terminal = 1.0 - self.terminateds[step].float()
            delta = self.rewards[step] + next_is_not_terminal * gamma * next_values - self.values[step]
            advantage = delta + next_is_not_terminal * gamma * lam * advantage
            self.returns[step] = advantage + self.values[step]

        # Compute and normalize the advantages
        self.advantages = self.returns - self.values
        self.advantages = (self.advantages - self.advantages.mean()) / (self.advantages.std() + 1e-8)

    def get_statistics(self):
        terminated = self.terminateds
        terminated[-1] = 1
        flat_dones = terminated.permute(1, 0, 2).reshape(-1, 1)
        done_indices = torch.cat((flat_dones.new_tensor([-1], dtype=torch.int64), flat_dones.nonzero(as_tuple=False)[:, 0]))
        trajectory_lengths = (done_indices[1:] - done_indices[:-1])
        return trajectory_lengths.float().mean(), self.rewards.mean()

    def mini_batch_generator(self, num_mini_batches, num_epochs=8):
        batch_size = self.num_envs * self.num_transitions_per_env
        mini_batch_size = batch_size // num_mini_batches
        indices = torch.randperm(num_mini_batches*mini_batch_size, requires_grad=False, device=self.device)

        humanoid = self.humanoid.flatten(0, 1)
        lidar = self.lidar.flatten(0, 1)
        goal_action = self.goal_action.flatten(0, 1)
        robot_state = self.robot_state.flatten(0, 1)
        obstacle_states = self.obstacle_states.flatten(0, 1)

        previous_robot_state = self.previous_robot_state.flatten(0, 1)
        previous_obstacle_states = self.previous_obstacle_states.flatten(0, 1)

        actions = self.actions.flatten(0, 1)
        values = self.values.flatten(0, 1)
        returns = self.returns.flatten(0, 1)
        old_actions_log_prob = self.actions_log_prob.flatten(0, 1)
        advantages = self.advantages.flatten(0, 1)
        old_mu = self.mu.flatten(0, 1)
        old_sigma = self.sigma.flatten(0, 1)

        for epoch in range(num_epochs):
            for i in range(num_mini_batches):

                start = i*mini_batch_size
                end = (i+1)*mini_batch_size
                batch_idx = indices[start:end]

                humanoid_batch = humanoid[batch_idx]
                lidar_batch = lidar[batch_idx]
                goal_action_batch = goal_action[batch_idx]
                robot_state_batch = robot_state[batch_idx]
                obstacle_states_batch = obstacle_states[batch_idx]
                previous_robot_state_batch = previous_robot_state[batch_idx]
                previous_obstacle_states_batch = previous_obstacle_states[batch_idx]

                actions_batch = actions[batch_idx]
                target_values_batch = values[batch_idx]
                returns_batch = returns[batch_idx]
                old_actions_log_prob_batch = old_actions_log_prob[batch_idx]
                advantages_batch = advantages[batch_idx]
                old_mu_batch = old_mu[batch_idx]
                old_sigma_batch = old_sigma[batch_idx]
                yield humanoid_batch, lidar_batch, goal_action_batch, robot_state_batch, obstacle_states_batch, \
                    previous_robot_state_batch, previous_obstacle_states_batch, \
                    actions_batch, target_values_batch, advantages_batch, returns_batch, \
                       old_actions_log_prob_batch, old_mu_batch, old_sigma_batch
