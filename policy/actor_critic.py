from __future__ import annotations

import torch
import torch.nn as nn
from torch.distributions import Normal
import torch.nn.functional as F

from .encoder_lidar import EncoderLidar
from .encoder_obstacles import EncoderObstacles

class ActorCritic(nn.Module):
    def __init__(self, humanoid_shape, lidar_shape, 
                       goal_action_dim, robot_state_dim, obstacle_state_dim, num_actions, 
                       activation="elu", init_noise_std=1.0,):
        super().__init__()

        self.activation = get_activation(activation)

        self.encoder_lidar_out_dim = 64
        self.encoder_humanoid_out_dim = 64
        self.goal_action_dim = goal_action_dim
        self.humanoid_shape = humanoid_shape

        self.actor_encoder_humanoid = nn.Sequential(
            nn.Linear(humanoid_shape[0], 256),
            self.activation,
            nn.Linear(256, 128),
            self.activation,
            nn.Linear(128, self.encoder_humanoid_out_dim),
        )
        self.critic_encoder_humanoid = nn.Sequential(
            nn.Linear(humanoid_shape[0], 256),
            self.activation,
            nn.Linear(256, 128),
            self.activation,
            nn.Linear(128, self.encoder_humanoid_out_dim),
        )

        self.encoder_lidar = EncoderLidar(lidar_shape, self.encoder_lidar_out_dim)
        self.actor = nn.Sequential(
            nn.Linear(self.goal_action_dim + self.encoder_lidar_out_dim + self.encoder_humanoid_out_dim, 512),
            self.activation,
            nn.Linear(512, 256),
            self.activation,
            nn.Linear(256, 128),
            self.activation,
            nn.Linear(128, num_actions)
        )
        self.actor_warmup = nn.Sequential(
            nn.Linear(self.goal_action_dim + self.encoder_lidar_out_dim, 512),
            self.activation,
            nn.Linear(512, 256),
            self.activation,
            nn.Linear(256, 128),
            self.activation,
            nn.Linear(128, num_actions)
        )

        self.X_dim = 32  # for graph neural networks
        self.encoder_obstacles_1 = EncoderObstacles(robot_state_dim, obstacle_state_dim, self.X_dim)
        self.encoder_obstacles_2 = EncoderObstacles(robot_state_dim, obstacle_state_dim, self.X_dim)
        self.critic = nn.Sequential(
            nn.Linear(self.X_dim + self.encoder_humanoid_out_dim, 512),
            self.activation,
            nn.Linear(512, 256),
            self.activation,
            nn.Linear(256, 128),
            self.activation,
            nn.Linear(128, 1)
        )
        self.critic_warmup = nn.Sequential(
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

    def update_distribution(self, humanoid_input, lidar_input, goal_action_input):
        if len(self.humanoid_shape) == 3:
            enc_humanoid = self.actor_encoder_humanoid(humanoid_input, detach=True)
        else:
            enc_humanoid = self.actor_encoder_humanoid(humanoid_input)
        enc_lidar = self.encoder_lidar(lidar_input)
        state = torch.cat((enc_humanoid, enc_lidar, goal_action_input), dim=-1)
        mean = self.actor(state)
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

    def act(self, humanoid_input, lidar_input, goal_action_input):
        self.update_distribution(humanoid_input, lidar_input, goal_action_input)

        raw_action = self.distribution.sample() # Range approx (-1, 1) if using Tanh
        scaled_action = self.scale_action(raw_action)

        return raw_action, scaled_action.detach().cpu().numpy()

    def get_actions_log_prob(self, actions):
        return self.distribution.log_prob(actions).sum(dim=-1)

    def act_inference(self, humanoid_input, lidar_input, goal_action_input):
        if len(self.humanoid_shape) == 3:
            enc_humanoid = self.actor_encoder_humanoid(humanoid_input, detach=True)
        else:
            enc_humanoid = self.actor_encoder_humanoid(humanoid_input)
        enc_lidar = self.encoder_lidar(lidar_input)
        state = torch.cat((enc_humanoid, enc_lidar, goal_action_input), dim=-1)
        actions_mean = self.actor(state)

        scaled_action = self.scale_action(actions_mean)
        return scaled_action.detach().cpu().numpy()

    def evaluate(self, humanoid_input, robot_state, obstacle_states):
        enc_humanoid = self.critic_encoder_humanoid(humanoid_input)
        robot_state = robot_state.unsqueeze(-2)
        state_embedding = self.encoder_obstacles_1(robot_state, obstacle_states)
        state = torch.cat((enc_humanoid, state_embedding[:, 0, :]), dim=-1)
        value = self.critic(state)
        return value
    
    def predict_obstacles(self, robot_state, obstacle_states):
        robot_state = robot_state.unsqueeze(-2)
        state_embedding = self.encoder_obstacles_2(robot_state, obstacle_states)
        # batch_size, num_envs, num agent, state dim
        # the first is assumed to be the robot, so remove it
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
