from __future__ import annotations

import gymnasium as gym
import re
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
                "feet_alignment",
                "foot_yaw_slip",
                "feet_min_distance",
            ]
        }

        # For rewards
        self.undesired_contact_ids, _ = self.contact_sensor.find_bodies(self.cfg.undesired_contact_link_names)
        self.feet_link_ids, feet_link_names = self.robot.find_bodies(".*_ankle_roll_link")
        # feet body indices of the articulation and of the contact sensor must refer to the same feet
        _, feet_sensor_names = self.contact_sensor.find_bodies(".*_ankle_roll_link")
        assert feet_link_names == feet_sensor_names, (feet_link_names, feet_sensor_names)

        # per-joint relaxation of the imitation error while turning, see imitation_turn_relax
        self.imitation_turn_relax = None
        if self.cfg.imitation_turn_relax:
            joint_names = [self.robot.joint_names[i] for i in self.actuated_joint_ids]
            relax = torch.zeros(len(joint_names), device=self.device)
            for pattern, value in self.cfg.imitation_turn_relax.items():
                matched = [i for i, name in enumerate(joint_names) if re.fullmatch(pattern, name)]
                assert matched, f"imitation_turn_relax pattern '{pattern}' matches no actuated joint: {joint_names}"
                relax[matched] = value
            self.imitation_turn_relax = relax

        # steps of the current episode, and of those the steps with a nonzero linear velocity command (see
        # curriculum_by_walking_time)
        self.episode_steps = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.walking_steps = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)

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
        self.episode_steps[env_ids] = 0.0
        self.walking_steps[env_ids] = 0.0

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
        self.episode_steps += 1.0
        self.walking_steps += torch.norm(self.commands[:, :2], dim=1) > 0.0

        # imitation error, default, 2026-04-29_17-06-04
        imitation_error = torch.abs(self.motion_prim.motion_prims - self.robot.data.joint_pos[:, self.actuated_joint_ids])
        if self.imitation_turn_relax is not None:
            # free the joints that turning needs from the straight-line reference, in proportion to the yaw command
            turning = torch.clamp(torch.abs(self.commands[:, 2]) / self.cfg.imitation_turn_relax_full_wz, max=1.0)
            imitation_error = imitation_error * (1.0 - self.imitation_turn_relax * turning.unsqueeze(-1))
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

        ############ feet contact forces original ##############
        # feet contact forces
        max_contact_forces = torch.max(self.contact_sensor.data.net_forces_w_history[:, :, self.feet_ids, 2], dim=1)[0]
        feet_contact_forces = torch.sum(torch.clip(max_contact_forces - 300.0, min=0, max=400.0), dim=1)  # 500 -> 300
        ############ feet contact forces original ##############

        # feet slide
        body_vel = self.robot.data.body_lin_vel_w[:, self.feet_ids, :2]
        feet_contacts = torch.max(torch.norm(self.contact_sensor.data.net_forces_w_history[:, :, self.feet_ids], dim=-1), dim=1)[0] > 1.0
        feet_slide = torch.sum(body_vel.norm(dim=-1) * feet_contacts, dim=-1)

        # stance foot yaw slip: pivoting on a planted foot instead of stepping
        # (yaw rate clipped at 2 rad/s so that early-training flailing does not dominate)
        feet_yaw_rate = self.robot.data.body_ang_vel_w[:, self.feet_link_ids, 2]
        foot_yaw_slip = torch.sum(torch.clamp(torch.abs(feet_yaw_rate), max=2.0) * feet_contacts, dim=1)

        # undesired contacts
        undesired_contacts = torch.max(torch.norm(self.contact_sensor.data.net_forces_w_history[:, :, self.undesired_contact_ids], dim=-1), dim=1)[0] > 1.0
        undesired_contacts = torch.sum(undesired_contacts, dim=-1)

        # ============================================================
        # Foot placement / turning stability
        # ============================================================

        feet_position_w = self.robot.data.body_pos_w[:, self.feet_link_ids, :]

        # Position relative to root in world frame
        foot_pos_rel_w = (
            feet_position_w
            - self.robot.data.root_pos_w.unsqueeze(1)
        )

        # Convert foot positions to base frame
        foot_pos_b = math_utils.quat_apply_inverse(
            self.robot.data.root_quat_w.unsqueeze(1).expand(-1, 2, -1),
            foot_pos_rel_w,
        )

        left_foot = foot_pos_b[:, 0, :]
        right_foot = foot_pos_b[:, 1, :]

        lin_speed_cmd = torch.norm(self.commands[:, :2], dim=1)
        yaw_speed_cmd = torch.abs(self.commands[:, 2])

        is_standing = lin_speed_cmd < 0.1
        is_turning = yaw_speed_cmd > 0.1


        # ------------------------------------------------------------
        # 1. Standing foot width
        # ------------------------------------------------------------

        target_width = 0.30

        current_width = torch.abs(
            left_foot[:, 1] - right_foot[:, 1]
        )

        standing_width_error = torch.clamp(
            target_width - current_width,
            min=0.0
        )

        standing_width_error *= is_standing

        # ------------------------------------------------------------
        # 2. Turning: prevent feet from getting too close
        # ------------------------------------------------------------

        min_turn_width = 0.16

        turning_width_error = torch.clamp(
            min_turn_width - current_width,
            min=0.0
        )

        turning_width_error = torch.square(turning_width_error)
        turning_width_error *= is_turning

        # ------------------------------------------------------------
        # 3. Turning: prevent left/right foot crossing
        # ------------------------------------------------------------

        # Assuming:
        #   left foot  = index 0
        #   right foot = index 1
        #
        # left_y should remain greater than right_y.
        lateral_separation = left_foot[:, 1] - right_foot[:, 1]

        foot_crossing = torch.clamp(
            min_turn_width - lateral_separation,
            min=0.0
        )

        foot_crossing = torch.square(foot_crossing)
        foot_crossing *= is_turning

        # ------------------------------------------------------------
        # Combined
        # ------------------------------------------------------------

        feet_alignment = (
            standing_width_error
            + turning_width_error
            + foot_crossing
        )

        # horizontal distance between the feet below the minimum (feet self-collision)
        feet_distance = torch.norm(feet_position_w[:, 0, :2] - feet_position_w[:, 1, :2], dim=1)
        feet_min_distance = torch.clamp(self.cfg.feet_min_distance - feet_distance, min=0.0)
        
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
            "feet_alignment": feet_alignment * self.cfg.feet_alignment_reward_scale * self.step_dt,
            "foot_yaw_slip": foot_yaw_slip * self.cfg.foot_yaw_slip_reward_scale * self.step_dt,
            "feet_min_distance": feet_min_distance * self.cfg.feet_min_distance_reward_scale * self.step_dt,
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
        if self.cfg.motion_prim_by_yaw_sign:
            motion_prim_choice = (self.commands[env_ids, 2] < 0.0).long()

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

        # Keep the turning direction's motion primitive in sync with the yaw command
        if self.cfg.motion_prim_by_yaw_sign:
            motion_prim_choice = (self.commands[:, 2] < 0.0).long()
            self.commands[:, 3:-1] = torch.nn.functional.one_hot(motion_prim_choice, num_classes=self.motion_prim.num_motion_prims).float()

        self.apply_motionless_commands()

    def apply_motionless_commands(self):
        # Update command flag for motionless after updating standing still envs
        motionless_envs = torch.logical_and(torch.norm(self.commands[:, :2], dim=1) < 1e-6, torch.abs(self.commands[:, 2]) < 1e-1)
        self.commands[motionless_envs, -self.motion_prim.num_motion_prims - 1:] = 0.0
        self.commands[:, -1] = torch.where(motionless_envs, 1.0, 0.0)

        # Zero out yaw commands for motionless
        self.commands[motionless_envs, 2] = 0.0

    def set_commands(self, velocity_commands: torch.Tensor, motion_prim_choice: torch.Tensor):
        """Externally set (vx, vy, wz) commands and motion primitive choices, e.g. from a navigation policy.

        Takes effect in the next _get_observations, which also switches the motion primitive manager.
        """
        self.commands[:, :3] = velocity_commands
        self.commands[:, 3:-1] = torch.nn.functional.one_hot(motion_prim_choice.long(), num_classes=self.motion_prim.num_motion_prims).float()
        self.apply_motionless_commands()

    def apply_curriculum(self, env_ids: Sequence[int]) -> tuple[torch.Tensor, torch.Tensor]:
        if self.cfg.curriculum_by_walking_time:
            return self.apply_walking_time_curriculum(env_ids)
        if not self.cfg.curriculum_by_yaw_tracking:
            return super().apply_curriculum(env_ids)

        # fraction of the maximum yaw tracking reward collected over the ending episode
        elapsed = self.episode_length_buf[env_ids].float()
        max_tracking = self.cfg.yaw_rate_reward_scale * self.step_dt * torch.clamp(elapsed, min=1.0)
        tracking = self.episode_sums["track_ang_vel_z_exp"][env_ids] / max_tracking
        fell = self.died[env_ids].bool()

        # robots that stayed up and tracked the yaw rate progress to harder terrains, fallen ones go back
        move_up = ~fell & (elapsed > 0) & (tracking > 0.8)
        move_down = (fell | ((elapsed > 0) & (tracking < 0.5))) & ~move_up

        self.terrain.update_env_origins(env_ids, move_up, move_down)
        return torch.mean(self.terrain.terrain_levels.float()), torch.max(self.terrain.terrain_levels.float())

    def apply_walking_time_curriculum(self, env_ids: Sequence[int]) -> tuple[torch.Tensor, torch.Tensor]:
        """Walked-distance curriculum with both thresholds scaled by the share of the episode with a nonzero linear
        velocity command, so that time spent turning in place (or standing) does not hold robots back."""
        distance = torch.norm(self.robot.data.root_pos_w[env_ids, :2] - self.terrain.env_origins[env_ids, :2], dim=1)
        walking = self.walking_steps[env_ids] / torch.clamp(self.episode_steps[env_ids], min=1.0)
        walking = torch.clamp(walking, min=self.cfg.curriculum_min_walking_fraction)

        move_up = distance > self.terrain.cfg.terrain_generator.size[0] / 2 * walking
        move_down = distance < torch.norm(self.commands[env_ids, :2], dim=1) * self.max_episode_length_s * 0.5 * walking
        move_down *= ~move_up

        self.terrain.update_env_origins(env_ids, move_up, move_down)
        return torch.mean(self.terrain.terrain_levels.float()), torch.max(self.terrain.terrain_levels.float())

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
