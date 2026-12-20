"""Frozen locomotion student driven by navigation commands, e.g. the run student in VAIMP-Nav-Run-Distill-v0.

The student sees the full locomotion observation; the navigation policy sees it without the gait block (motion
primitive one-hot + motionless flag).
"""
import os

import torch

from learn.env_wrapper import GaitView, LocoEnvWrapper, gait_view_indices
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


class StockLocoEnvWrapper(LocoEnvWrapper):
    """LocoEnvWrapper for manager-based Isaac Lab tasks: adds the robot_pose extras the direct envs provide."""

    def _pose_extras(self, extras):
        robot = self.unwrapped.scene["robot"]
        xy_w = robot.data.root_pos_w[:, :2]
        w, x, y, z = robot.data.root_quat_w.unbind(-1)
        yaw_w = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        extras["robot_pose"] = torch.cat((xy_w, yaw_w.unsqueeze(-1)), dim=1)
        extras["robot_pose_full"] = torch.cat((robot.data.root_pos_w, robot.data.root_quat_w), dim=1)
        return extras

    def reset(self):
        obs, extras = super().reset()
        return obs, self._pose_extras(extras)

    def step(self, actions):
        obs, rew, terminated, truncated, extras = super().step(actions)
        return obs, rew, terminated, truncated, self._pose_extras(extras)


class NavLocomotionStock:
    """Frozen stock Isaac Lab rough-terrain policy (manager-based task, MLP) driven by navigation commands.

    Mirrors NavLocomotion's interface. The env cfg (G1RoughWalkCmdNavEnvCfg) freezes the command manager
    with zero ranges, so the buffer writes here are authoritative and a reset env stands still until the
    next navigation command. The humanoid view handed to the navigation policy is zeros: the decoupled
    (warm-start) navigation policy's humanoid encoder is zeroed by load_warm_start, so the content never
    reaches the action — the width only keeps the architecture identical to the student-based rows.
    """

    HUMANOID_OBS_DIM = 105  # the students' gait-stripped locomotion observation width

    def __init__(self, env_loco, agent_cfg, checkpoint: str, device):
        from rsl_rl.runners import OnPolicyRunner

        self.env = env_loco
        self.device = device
        self.num_envs = env_loco.num_envs
        self.humanoid_obs_dim = self.HUMANOID_OBS_DIM
        self.runner = OnPolicyRunner(env_loco, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
        if not os.path.isfile(checkpoint):
            raise FileNotFoundError(f"stock locomotion checkpoint not found: '{checkpoint}'")
        print(f"[INFO] Loading stock locomotion policy checkpoint from: {checkpoint}")
        self.runner.load(checkpoint)
        self.policy = self.runner.get_inference_policy(device=device)
        self.commands_loco = torch.zeros(self.num_envs, 3, device=device)
        # the frozen command-manager buffer, written in place
        self._cmd = env_loco.unwrapped.command_manager.get_command("base_velocity")

    def reset(self):
        """Standing still; returns the observations."""
        self.commands_loco[:] = 0.0
        self._cmd[:] = 0.0
        return self.env.get_observations().to(self.device)

    def command(self, commands_nav):
        """Apply (vx, vy, wz) navigation commands; returns the observations."""
        self.commands_loco = commands_nav.clone()
        self._cmd[:] = self.commands_loco
        return self.env.get_observations().to(self.device)

    def act(self, obs):
        return self.policy(obs)

    def handle_dones(self, dones_step, dones_since_command, obs):
        """Stop finished episodes until the next navigation command (the MLP has no recurrent state)."""
        if not torch.any(dones_step):
            return obs
        self.commands_loco[dones_since_command, :] = 0.0
        self._cmd[:] = self.commands_loco
        return self.env.get_observations().to(self.device)

    def hidden_state(self):
        """Zeros: no recurrent state; keeps the navigation input layout of the student-based rows."""
        return torch.zeros(self.num_envs, HIDDEN_SIZE, device=self.device)

    def humanoid_obs(self, obs):
        """Zeros (inert under the warm-start navigation policy; see class docstring)."""
        return torch.zeros(self.num_envs, self.humanoid_obs_dim, device=self.device)
