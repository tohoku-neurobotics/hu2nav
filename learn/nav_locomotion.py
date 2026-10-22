"""Frozen locomotion student driven by navigation commands, e.g. the run student in VAIMP-Nav-Run-Distill-v0.

The student sees the full locomotion observation; the navigation policy sees it without the gait block (motion
primitive one-hot + motionless flag).
"""
import os

import torch

from learn.env_wrapper import GaitView, gait_view_indices
from learn.runners import DistillationRunnerLoco

PRIM_ID = 0  # the navigation envs hold a single motion primitive
HIDDEN_SIZE = 256


class NavLocomotion:
    """Loads a frozen student and applies navigation commands to it."""

    def __init__(self, env_loco, env_cfg, agent_cfg, checkpoint: str, device):
        self.env = env_loco
        self.device = device
        self.num_envs = env_loco.num_envs
        num_motion_prims = env_loco.unwrapped.motion_prim.num_motion_prims
        policy_gait_start = 3 + 3 + env_cfg.num_joints + env_cfg.num_joints + 3  # after the 3 velocity commands
        critic_gait_start = policy_gait_start + 3  # critic additionally has base linear velocity
        self.view = GaitView(env_loco, [PRIM_ID], policy_gait_start, critic_gait_start)
        self.runner = DistillationRunnerLoco(self.view, agent_cfg.to_dict(), device=agent_cfg.device)
        if not os.path.isfile(checkpoint):
            raise FileNotFoundError(f"teacher-student checkpoint not found: '{checkpoint}'")
        print(f"[INFO] Loading pre-trained teacher-student model checkpoint from: {checkpoint}")
        self.runner.load(checkpoint)
        self.policy = self.runner.get_inference_policy(device=device)

        # the navigation policy's view of the locomotion observation: no gait block
        self.humanoid_obs_indices = gait_view_indices(env_cfg.observation_space, policy_gait_start, num_motion_prims, None).to(device)
        self.humanoid_obs_dim = len(self.humanoid_obs_indices)

        self.prim_ids = torch.full((self.num_envs,), PRIM_ID, dtype=torch.long, device=device)
        self.commands_loco = torch.zeros(self.num_envs, 3, device=device)

    def reset(self):
        """Standing still with fresh recurrent states; returns the observations."""
        self.policy.reset()
        self.commands_loco[:] = 0.0
        self.env.unwrapped.set_commands(self.commands_loco, self.prim_ids)
        return self.env.get_observations().to(self.device)

    def command(self, commands_nav):
        """Apply (vx, vy, wz) navigation commands; returns the observations."""
        self.commands_loco = commands_nav.clone()
        self.env.unwrapped.set_commands(self.commands_loco, self.prim_ids)
        return self.env.get_observations().to(self.device)

    def act(self, obs):
        return self.policy(self.view.view(obs))

    def handle_dones(self, dones_step, dones_since_command, obs):
        """Reset the student of finished episodes and stop it until the next navigation command."""
        if not torch.any(dones_step):
            return obs
        self.policy.reset(dones_step)
        self.commands_loco[dones_since_command, :] = 0.0
        self.env.unwrapped.set_commands(self.commands_loco, self.prim_ids)
        return self.env.get_observations().to(self.device)

    def hidden_state(self):
        """[num_envs, HIDDEN_SIZE] recurrent state of the student."""
        hidden = self.runner.alg.student.get_hidden_state()
        return torch.zeros(self.num_envs, HIDDEN_SIZE, device=self.device) if hidden is None else hidden[0].squeeze(0)

    def humanoid_obs(self, obs):
        """Locomotion observation for the navigation policy (without the gait block)."""
        return obs["policy"][:, self.humanoid_obs_indices]
