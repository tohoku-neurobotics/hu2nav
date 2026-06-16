from __future__ import annotations

import gymnasium as gym
import torch
from collections.abc import Sequence

import isaaclab.utils.math as math_utils

from modules.motion_prim import MotionPrim

from .aimp_env_cfg import AIMPEnvCfg
from .g1_env import G1Env


class AIMPEnv(G1Env):
    cfg: AIMPEnvCfg

    def __init__(self, cfg: AIMPEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        self.cfg = cfg
        self.motion_prim = MotionPrim(
            motionless_pose=self.robot.data.default_joint_pos[0, self.actuated_joint_ids],
            device=self.device,
            num_envs=self.num_envs,
            num_joints=self.cfg.num_joints,
            cfg=self.cfg.motion_prim_cfg,
        )

        # Actions and previous actions are frequency (1) and joint position offsets (num_joints)
        self.actions = torch.zeros(self.num_envs, gym.spaces.flatdim(self.single_action_space), device=self.device)
        self.previous_actions = torch.zeros(
            self.num_envs, gym.spaces.flatdim(self.single_action_space), device=self.device
        )

        # x and y-axis linear velocity, yaw angular velocity commands, one-hot motion primitive choice
        self.commands = torch.zeros(self.num_envs, 3 + self.motion_prim.num_motion_prims + 1, device=self.device)

        # Logging
        self.episode_sums = {
            key: torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
            for key in [
                "imitation",
                "track_ang_vel_z_exp",
                "track_lin_vel_xy_exp",
                "feet_air_time",
                "lin_vel_z_l2",
                "dof_torques_l2",
                "dof_acc_l2",
                "action_rate_l2",
                "frequency_action",
                "base_height",
                "flat_orientation",
                "ang_vel_xy_l2",
                "feet_contact_force",
                "feet_slide",
                "undesired_contact",
                "joint_pos_limit",
                "stationary_turn",
                "feet_distance",
                "feet_alignment",
            ]
        }

        # For rewards
        self.undesired_contact_ids, _ = self.contact_sensor.find_bodies(self.cfg.undesired_contact_link_names)
        self.feet_link_ids, _ = self.robot.find_bodies(".*_ankle_roll_link")

    def _setup_scene(self):
        return super()._setup_scene()

    def _pre_physics_step(self, actions):
        # This function is only called once per step (same rate as policy)
        self.actions = actions.clone()
 
        # Update frequency, motion prims, and advance internal states
        self.motion_prim.advance_states(self.actions[:, 0] * self.cfg.frequency_action_scale)
        self.processed_actions = self.motion_prim.motion_prims + self.actions[:, 1:] * self.cfg.offset_action_scale

    def _reset_idx(self, env_ids):
        # Reset motion primitive manager states
        self.motion_prim.reset(env_ids)

        # Reset and update log
        super()._reset_idx(env_ids)

    def _get_observations(self):
        observations = super()._get_observations()

        # Update motion prim choices, motionless envs, and detect transitions
        self.motion_prim.update_state_from_commands(torch.argmax(self.commands[:, 3:-1], dim=1), self.commands[:, -1] != 0.0)

        if self.cfg.use_motion_prims_in_obs:
            motion_prim_deviations = self.robot.data.joint_pos[:, self.actuated_joint_ids] - self.motion_prim.get_current_motion_prims()
            motion_prim_phases = torch.stack([torch.sin(self.motion_prim.motion_prim_phase), torch.cos(self.motion_prim.motion_prim_phase)], dim=-1)
            motion_prim_freqs = self.motion_prim.motion_prim_frequency.clone().unsqueeze(-1)
            motion_prim_freqs = 2.0 * (motion_prim_freqs - self.motion_prim.cfg.frequency_idx_range[0]) / (self.motion_prim.cfg.frequency_idx_range[1] - self.motion_prim.cfg.frequency_idx_range[0]) - 1.0

            observations["critic"] = torch.cat([observations["critic"], motion_prim_deviations, motion_prim_phases, motion_prim_freqs], dim=-1)

            if self.cfg.observation_noises.enable:
                self.apply_observation_noises({"joint_pos": motion_prim_deviations})
            observations["policy"] = torch.cat([observations["policy"], motion_prim_deviations, motion_prim_phases, motion_prim_freqs], dim=-1)

        if not self.cfg.use_base_lin_vel_obs:
            # Remove base linear velocity information from actor's observations
            observations["policy"] = observations["policy"][:, 3:]

        return observations

    def _get_rewards(self):
        # imitation error
        imitation_error = torch.abs(self.motion_prim.motion_prims - self.robot.data.joint_pos[:, self.actuated_joint_ids])
        imitation_error = self.linear_tolerance_fn(torch.sum(imitation_error, dim=1), 0.0, 5.0, 0.01)

        # yaw rate tracking
        yaw_rate_error = torch.abs(self.commands[:, 2] - self.robot.data.root_ang_vel_w[:, 2])
        yaw_rate_error = self.linear_tolerance_fn(yaw_rate_error, 0.05, 1.0, 0.001)

        # linear velocity tracking
        vel_yaw = math_utils.quat_apply_inverse(
            math_utils.yaw_quat(self.robot.data.root_quat_w), self.robot.data.root_lin_vel_w[:, :3]
        )
        lin_vel_error = torch.sum(torch.abs(self.commands[:, :2] - vel_yaw[:, :2]), dim=1)
        lin_vel_error = self.linear_tolerance_fn(lin_vel_error, 0.05, 1.5, 0.001)

        # z velocity tracking
        z_vel_error = torch.square(self.robot.data.root_lin_vel_b[:, 2])

        # joint torques
        joint_torques = torch.sum(torch.square(self.robot.data.applied_torque[:, self.torque_penalized_joint_ids]), dim=1)

        # joint acceleration
        joint_accel = torch.sum(torch.square(self.robot.data.joint_acc[:, self.acc_penalized_joint_ids]), dim=1)

        # action rate
        action_rate = torch.sum(torch.square(self.actions - self.previous_actions), dim=1)

        # feet air time
        first_contact = self.contact_sensor.compute_first_contact(self.step_dt)[:, self.feet_ids]
        last_air_time = self.contact_sensor.data.last_air_time[:, self.feet_ids]
        feet_air_time = torch.sum((last_air_time - 0.5) * first_contact, dim=1)
        # no reward for zero command
        feet_air_time *= torch.norm(self.commands[:, :2], dim=1) > 0.1

        # flat orientation
        flat_orientation = torch.sum(torch.square(self.robot.data.projected_gravity_b[:, :2]), dim=1)

        # frequency action
        frequency_action_magnitude = torch.abs(self.actions[:, 0])

        # base height tracking
        target_base_height = self.get_adjusted_target_base_height(self.cfg.target_base_height)
        height_error = self.linear_tolerance_fn(torch.abs(self.robot.data.root_pos_w[:, 2] - target_base_height), 0.2, 0.1, 0.0001)

        # angular velocity x/y
        ang_vel_error = torch.sum(torch.square(self.robot.data.root_ang_vel_b[:, :2]), dim=1)

        # feet contact forces
        max_contact_forces = torch.max(self.contact_sensor.data.net_forces_w_history[:, :, self.feet_ids, 2], dim=1)[0]
        feet_contact_forces = torch.sum(torch.clip(max_contact_forces - 500.0, min=0, max=400.0), dim=1)

        # feet slide
        body_vel = self.robot.data.body_lin_vel_w[:, self.feet_ids, :2]
        feet_contacts = torch.max(torch.norm(self.contact_sensor.data.net_forces_w_history[:, :, self.feet_ids], dim=-1), dim=1)[0] > 1.0
        feet_slide = torch.sum(body_vel.norm(dim=-1) * feet_contacts, dim=-1)

        # undesired contacts
        undesired_contacts = torch.max(torch.norm(self.contact_sensor.data.net_forces_w_history[:, :, self.undesired_contact_ids], dim=-1), dim=1)[0] > 1.0
        undesired_contacts = torch.sum(undesired_contacts, dim=-1)

        # joint position limits
        out_of_limits = -(self.robot.data.joint_pos[:, self.actuated_joint_ids] - self.robot.data.soft_joint_pos_limits[:, self.actuated_joint_ids, 0]).clip(max=0.0)
        out_of_limits += (self.robot.data.joint_pos[:, self.actuated_joint_ids] - self.robot.data.soft_joint_pos_limits[:, self.actuated_joint_ids, 1]).clip(min=0.0)
        joint_pos_limit = torch.sum(out_of_limits, dim=1)

        # stationary turn
        rotate_in_place_envs = torch.logical_and(torch.norm(self.commands[:, :2], dim=1) < 1e-6, torch.abs(self.commands[:, 2]) > 1e-1)
        stationary_turn = torch.sum(torch.square(self.robot.data.root_lin_vel_b[:, :2]), dim=1) * rotate_in_place_envs

        # feet distance
        feet_position = self.robot.data.body_pos_w[:, self.feet_link_ids, :2]
        feet_distance = (0.3 - torch.norm(feet_position[:, 0, :] - feet_position[:, 1, :], dim=-1)).clip(min=0.0) * torch.all(feet_contacts, dim=1)

        # Check if the command speed is near zero
        is_standing = torch.norm(self.commands[:, :2], dim=1) < 0.1
        # Get foot positions in the base frame
        # positions shape: (num_envs, 2, 3) -> [left_foot, right_foot]
        foot_pos_b = feet_position - self.robot.data.root_pos_w[:, :2].unsqueeze(1)
        # 1. Penalize X-alignment (Forward/Backward)
        # When standing, we want foot_x_left - foot_x_right = 0
        x_diff = torch.abs(foot_pos_b[:, 0, 0] - foot_pos_b[:, 1, 0])
        foot_alignment_x = is_standing * x_diff
        # 2. Penalize Y-alignment (Width)
        # Define a 'shoulder width' for G1 (e.g., 0.3 meters)
        target_width = 0.3 
        current_width = foot_pos_b[:, 1, 1] - foot_pos_b[:, 0, 1] # Right Y - Left Y
        width_error = torch.abs(current_width - target_width)
        foot_alignment_y = is_standing * width_error
        feet_alignment = foot_alignment_x + foot_alignment_y

        rewards = {
            "imitation": imitation_error * self.cfg.imitation_reward_scale * self.step_dt,
            "track_ang_vel_z_exp": yaw_rate_error * self.cfg.yaw_rate_reward_scale * self.step_dt,
            "track_lin_vel_xy_exp": lin_vel_error * self.cfg.lin_vel_reward_scale * self.step_dt,
            "feet_air_time": feet_air_time * self.cfg.feet_air_time_reward_scale * self.step_dt,
            "lin_vel_z_l2": z_vel_error * self.cfg.z_vel_reward_scale * self.step_dt,
            "dof_torques_l2": joint_torques * self.cfg.joint_torque_reward_scale * self.step_dt,
            "dof_acc_l2": joint_accel * self.cfg.joint_accel_reward_scale * self.step_dt,
            "action_rate_l2": action_rate * self.cfg.action_rate_reward_scale * self.step_dt,
            "frequency_action": frequency_action_magnitude * self.cfg.frequency_action_reward_scale * self.step_dt,
            "base_height": height_error * self.cfg.base_height_reward_scale * self.step_dt,
            "flat_orientation": flat_orientation * self.cfg.flat_orientation_reward_scale * self.step_dt,
            "ang_vel_xy_l2": ang_vel_error * self.cfg.ang_vel_reward_scale * self.step_dt,
            "feet_contact_force": feet_contact_forces * self.cfg.feet_contact_force_reward_scale * self.step_dt,
            "feet_slide": feet_slide * self.cfg.feet_slide_reward_scale * self.step_dt,
            "undesired_contact": undesired_contacts * self.cfg.undesired_contact_reward_scale * self.step_dt,
            "joint_pos_limit": joint_pos_limit * self.cfg.joint_pos_limit_reward_scale * self.step_dt,
            "stationary_turn": stationary_turn * self.cfg.stationary_turn_reward_scale * self.step_dt,
            "feet_distance": feet_distance * self.cfg.feet_distance_reward_scale * self.step_dt,
            "feet_alignment": feet_alignment * self.cfg.feet_alignment_reward_scale * self.step_dt,
        }
        total_reward = torch.sum(torch.stack(list(rewards.values())), dim=0)

        # Logging
        for key, value in rewards.items():
            self.episode_sums[key] += value.detach()

        return total_reward

    def sample_new_commands(self, env_ids: Sequence[int]):
        super().sample_new_commands(env_ids)

        # Sample new motion primitive choices and scale x-axis velocity commands absed on their nominal velocity
        motion_prim_choice = torch.randint(0, self.motion_prim.num_motion_prims, (len(env_ids), ), device=self.device)
        if hasattr(self.cfg, "override_motion_prim_id"):
            print(f"[INFO] Overriding motion primitive choice, ID: {self.cfg.override_motion_prim_id}")
            motion_prim_choice[:] = self.cfg.override_motion_prim_id

        self.commands[env_ids, 3:-1] = torch.nn.functional.one_hot(motion_prim_choice, num_classes=self.motion_prim.num_motion_prims).float()
        self.commands[env_ids, 0] *= self.motion_prim.motion_prim_vel_factors[motion_prim_choice]

        # Set small commands to zero
        self.commands[env_ids, :2] *= (torch.norm(self.commands[env_ids, :2], dim=1) > 1e-1).unsqueeze(1)

        # Handle motionless envs
        self.update_commands()

        # Clip x-axis velocity command
        self.commands[env_ids, 0] = torch.clip(self.commands[env_ids, 0], *self.cfg.scaled_lin_vel_x_command_limits)

    def update_commands(self):
        super().update_commands()

        # Update command flag for motionless after updating standing still envs
        motionless_envs = torch.logical_and(torch.norm(self.commands[:, :2], dim=1) < 1e-6, torch.abs(self.commands[:, 2]) < 1e-1)
        self.commands[motionless_envs, -self.motion_prim.num_motion_prims - 1:] = 0.0
        self.commands[:, -1] = torch.where(motionless_envs, 1.0, 0.0)

        # Zero out yaw commands for motionless
        self.commands[motionless_envs, 2] = 0.0

    def linear_tolerance_fn(self, x, c, m, value_at_margin):
        lower = -c * torch.ones_like(x)
        upper = c * torch.ones_like(x)
        margin = m * torch.ones_like(x)

        in_bounds = torch.logical_and(lower <= x, x <= upper)
        d = torch.where(x < lower, lower - x, x - upper) / margin

        scale = 1.0 - value_at_margin * torch.ones_like(x)
        scaled_d = d * scale
        reward_tensor = torch.where(abs(scaled_d) < 1.0, 1.0 - scaled_d, 0.0 * scaled_d)
        
        value = torch.where(in_bounds, torch.ones_like(reward_tensor), reward_tensor)
        return value
