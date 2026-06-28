from __future__ import annotations

import torch
import torch.nn as nn
from torch.distributions import Normal
import torch.nn.functional as F

from .encoder_obstacles import EncoderObstacles

class ActorCritic(nn.Module):
    def __init__(self, lidar_shape, goal_action_dim, robot_state_dim, obstacle_state_dim, num_actions, 
                       activation="elu", init_noise_std=1.0,):
        super().__init__()

        self.activation = get_activation(activation)

        self.X_dim = 32  # for graph neural networks
        # self.encoder_obstacles = EncoderObstacles(robot_state_dim, obstacle_state_dim, self.X_dim)
        self.encoder_obstacles_1 = EncoderObstacles(robot_state_dim, obstacle_state_dim, self.X_dim)
        self.encoder_obstacles_2 = EncoderObstacles(robot_state_dim, obstacle_state_dim, self.X_dim)

        self.actor = nn.Sequential(
            nn.Linear(self.X_dim, 512),
            self.activation,
            nn.Linear(512, 256),
            self.activation,
            nn.Linear(256, 128),
            self.activation,
            nn.Linear(128, num_actions)
        )

        self.critic = nn.Sequential(
            nn.Linear(self.X_dim, 512),
            self.activation,
            nn.Linear(512, 256),
            self.activation,
            nn.Linear(256, 128),
            self.activation,
            nn.Linear(128, 1)
        )
        self.decoder_obstacle = nn.Sequential(
            nn.Linear(self.X_dim, 64),
            self.activation,
            nn.Linear(64, 128),
            self.activation,
            nn.Linear(128, obstacle_state_dim)
        )

        # self.std = nn.Parameter(init_noise_std * torch.ones(num_actions)) # this definition may cause NaN value
        self.log_std = nn.Parameter(torch.log(torch.ones(num_actions) * init_noise_std))  # so better with log value
        self.distribution = None
        # disable args validation for speedup
        Normal.set_default_validate_args = False

        # seems that we get better performance without init
        # self.init_memory_weights(self.memory_a, 0.001, 0.)
        # self.init_memory_weights(self.memory_c, 0.001, 0.)

    @staticmethod
    # not used at the moment
    def init_weights(sequential, scales):
        [
            torch.nn.init.orthogonal_(module.weight, gain=scales[idx])
            for idx, module in enumerate(mod for mod in sequential if isinstance(mod, nn.Linear))
        ]

    def reset(self, dones=None):
        pass

    def forward(self):
        raise NotImplementedError

    @property
    def action_mean(self):
        return self.distribution.mean

    @property
    def action_std(self):
        return self.distribution.stddev

    @property
    def entropy(self):
        return self.distribution.entropy().sum(dim=-1)

    def update_distribution(self, robot_state, obstacle_states):
        robot_state = robot_state.unsqueeze(-2)
        state_embedding = self.encoder_obstacles_1(robot_state, obstacle_states).detach()

        if len(state_embedding.shape) == 4:
            mean = self.actor(state_embedding[:, :, 0, :])
        else:
            mean = self.actor(state_embedding[:, 0, :])

        log_std = torch.clamp(self.log_std, -3.0, 1.0)
        std = torch.exp(log_std)
        
        # std = torch.exp(self.log_std)
        # std = torch.clamp(std, min=1e-3, max=10.0)
        self.distribution = Normal(mean, mean * 0.0 + std)

    def scale_action(self, raw_action):
        v_max = 0.5
        omega_max = 1.0
        # split
        raw_v     = raw_action[..., 0]
        raw_omega = raw_action[..., 1]

        # squash + scale
        v = v_max * torch.sigmoid(raw_v)
        omega = omega_max * torch.tanh(raw_omega)
        scaled_action = torch.stack([v, omega], dim=-1)
        return scaled_action

    def act(self, robot_state, obstacle_states):
        self.update_distribution(robot_state, obstacle_states)

        raw_action = self.distribution.sample() # Range approx (-1, 1) if using Tanh
        scaled_action = self.scale_action(raw_action)

        return raw_action, scaled_action.detach().cpu().numpy()

    def get_actions_log_prob(self, actions):
        return self.distribution.log_prob(actions).sum(dim=-1)

    def act_inference(self, robot_state, obstacle_states):
        robot_state = robot_state.unsqueeze(-2)
        state_embedding = self.encoder_obstacles_1(robot_state, obstacle_states).detach()

        if len(state_embedding.shape) == 4:
            actions_mean = self.actor(state_embedding[:, :, 0, :])
        else:
            actions_mean = self.actor(state_embedding[:, 0, :])

        scaled_action = self.scale_action(actions_mean)
        return scaled_action.detach().cpu().numpy()

    def evaluate(self, robot_state, obstacle_states):
        robot_state = robot_state.unsqueeze(-2)
        state_embedding = self.encoder_obstacles_1(robot_state, obstacle_states)
        # state_embedding = self.encoder_obstacles(robot_state, obstacle_states)
        # batch_size, num_envs, num agent, state dim
        if len(state_embedding.shape) == 4:
            value = self.critic(state_embedding[:, :, 0, :])
        else:
            value = self.critic(state_embedding[:, 0, :])
        return value
    
    def predict_obstacles(self, robot_state, obstacle_states):
        robot_state = robot_state.unsqueeze(-2)
        state_embedding = self.encoder_obstacles_2(robot_state, obstacle_states)
        # state_embedding = self.encoder_obstacles(robot_state, obstacle_states)
        # batch_size, num_envs, num agent, state dim
        # the first is assumed to be the robot, so remove it
        if len(state_embedding.shape) == 4:
            pred_obstacles = self.decoder_obstacle(state_embedding[:, :, 1:, :])
        else:
            pred_obstacles = self.decoder_obstacle(state_embedding[:, 1:, :])
        return pred_obstacles

def get_activation(act_name):
    if act_name == "elu":
        return nn.ELU()
    elif act_name == "selu":
        return nn.SELU()
    elif act_name == "relu":
        return nn.ReLU()
    elif act_name == "crelu":
        return nn.CReLU()
    elif act_name == "lrelu":
        return nn.LeakyReLU()
    elif act_name == "tanh":
        return nn.Tanh()
    elif act_name == "sigmoid":
        return nn.Sigmoid()
    else:
        print("invalid activation function!")
        return None
