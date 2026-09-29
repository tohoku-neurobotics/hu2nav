from __future__ import annotations

import gymnasium as gym
import math
import torch
from collections.abc import Sequence

import isaaclab.utils.math as math_utils

from modules.motion_prim import MotionPrim
from modules.reference_gait import gait_rewards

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
                "gait_contact_match",
                "foot_yaw_slip",
            ]
        }

        # For rewards
        self.undesired_contact_ids, _ = self.contact_sensor.find_bodies(self.cfg.undesired_contact_link_names)
        self.feet_link_ids, feet_link_names = self.robot.find_bodies(".*_ankle_roll_link")

        # Reference foot schedule, columns are (left, right) as in the contact sensor's feet_ids
        self.use_gait_schedule = (self.cfg.gait_contact_match_reward_scale != 0.0
                                  or self.cfg.foot_yaw_slip_reward_scale != 0.0)
        # Gait-conditioned commands: gait of each env and motion primitive id of each gait
        self.gait_ids = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        if self.cfg.gait_sampling_probs is not None:
            prim_names = list(self.cfg.motion_prim_cfg.motion_data_filenames)
            self.gait_names = list(self.cfg.gait_sampling_probs)
            self.gait_probs = torch.tensor([self.cfg.gait_sampling_probs[g] for g in self.gait_names], device=self.device)
            gait_prim_names = [self.cfg.gait_prims[g] for g in self.gait_names if g != "turn"]
            if "turn" in self.gait_names:
                gait_prim_names += [self.cfg.gait_prims["turn_left"], self.cfg.gait_prims["turn_right"]]
            missing = [name for name in gait_prim_names if name not in prim_names]
            assert not missing, f"Motion primitives {missing} of sampled gaits are not loaded: {prim_names}"
            # moving gaits map to their primitive; turn is resolved per env by the yaw command sign
            self.gait_prim_ids = torch.tensor(
                [prim_names.index(self.cfg.gait_prims[g]) if g != "turn" else -1 for g in self.gait_names], device=self.device
            )
            self.turn_gait_id = self.gait_names.index("turn") if "turn" in self.gait_names else -1
            if self.turn_gait_id >= 0:
                self.turn_left_prim_id = prim_names.index(self.cfg.gait_prims["turn_left"])
                self.turn_right_prim_id = prim_names.index(self.cfg.gait_prims["turn_right"])

        if self.use_gait_schedule:
            assert feet_link_names == ["left_ankle_roll_link", "right_ankle_roll_link"], feet_link_names
            if self.motion_prim.swing_table is None:
                self.motion_prim.initialize_swing_schedule(self.cfg.gait_schedule_lift_threshold)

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
            phase_angle = self.motion_prim.motion_prim_phase
            if self.cfg.phase_encoding_2pi:
                phase_angle = 2.0 * math.pi * phase_angle
            motion_prim_phases = torch.stack([torch.sin(phase_angle), torch.cos(phase_angle)], dim=-1)
            motion_prim_freqs = self.motion_prim.motion_prim_frequency.clone().unsqueeze(-1)
            motion_prim_freqs = 2.0 * (motion_prim_freqs - self.motion_prim.cfg.frequency_idx_range[0]) / (self.motion_prim.cfg.frequency_idx_range[1] - self.motion_prim.cfg.frequency_idx_range[0]) - 1.0

            motion_prim_terms = [motion_prim_deviations, motion_prim_phases, motion_prim_freqs]
            if self.cfg.use_gait_transition_obs:
                motion_prim_terms.append(self.motion_prim.transition_progress().unsqueeze(-1))

            observations["critic"] = torch.cat([observations["critic"]] + motion_prim_terms, dim=-1)

            if self.cfg.observation_noises.enable:
                self.apply_observation_noises({"joint_pos": motion_prim_deviations})
            observations["policy"] = torch.cat([observations["policy"]] + motion_prim_terms, dim=-1)

        if not self.cfg.use_base_lin_vel_obs:
            # Remove base linear velocity information from actor's observations
            observations["policy"] = observations["policy"][:, 3:]

        return observations

    def _get_rewards(self):
        # imitation error, default, 2026-04-29_17-06-04
        imitation_error = torch.abs(self.motion_prim.motion_prims - self.robot.data.joint_pos[:, self.actuated_joint_ids])
        imitation_error = self.linear_tolerance_fn(torch.sum(imitation_error, dim=1), 0.0, 5.0, 0.01)

        imitation_error = self.linear_tolerance_fn(
            imitation_error,
            0.0,
            5.0,
            0.01
        )
        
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

        # reference foot schedule: swing foot in the air, stance foot planted without twisting
        gait_contact_match = torch.zeros(self.num_envs, device=self.device)
        foot_yaw_slip = torch.zeros(self.num_envs, device=self.device)
        if self.use_gait_schedule:
            turning = torch.abs(self.commands[:, 2]) >= self.cfg.gait_schedule_turning_threshold
            if self.cfg.gait_sampling_probs is not None:
                # the FK schedule is only reliable for the turn-in-place references
                turning &= self.gait_ids == self.turn_gait_id
                # and it is not the target while blending from another gait or waiting for touchdown
                turning &= ~self.motion_prim.is_transitioning & ~self.motion_prim.transition_pending
            feet_yaw_rate = self.robot.data.body_ang_vel_w[:, self.feet_link_ids, 2]
            gait_contact_match, foot_yaw_slip = gait_rewards(
                self.motion_prim.reference_swing(), feet_contacts, feet_yaw_rate, turning
            )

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
            "gait_contact_match": gait_contact_match * self.cfg.gait_contact_match_reward_scale * self.step_dt,
            "foot_yaw_slip": foot_yaw_slip * self.cfg.foot_yaw_slip_reward_scale * self.step_dt,
        }
        total_reward = torch.sum(torch.stack(list(rewards.values())), dim=0)

        # Logging
        for key, value in rewards.items():
            self.episode_sums[key] += value.detach()

        return total_reward

    def sample_new_commands(self, env_ids: Sequence[int]):
        super().sample_new_commands(env_ids)

        if self.cfg.gait_sampling_probs is not None:
            self.sample_gait_commands(env_ids)
            return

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

        # Keep the turning direction's primitive in sync with the (possibly updated) yaw command
        if self.cfg.gait_sampling_probs is not None:
            self.commands[:, 3:-1] = torch.nn.functional.one_hot(self.gait_motion_prim_choice(), num_classes=self.motion_prim.num_motion_prims).float()

        self.apply_motionless_commands()

    def sample_gait_commands(self, env_ids: Sequence[int]):
        """Sample a gait per env; walk/run get vx from gait_moving_lin_vel_x_range, turn gets vx = 0."""
        gait_ids = torch.multinomial(self.gait_probs, len(env_ids), replacement=True)
        self.gait_ids[env_ids] = gait_ids

        vx = torch.empty(len(env_ids), device=self.device).uniform_(*self.cfg.gait_moving_lin_vel_x_range)
        vx[gait_ids == self.turn_gait_id] = 0.0
        # keep standing still envs motionless
        vx[self.standing_still_envs[env_ids]] = 0.0
        self.commands[env_ids, 0] = vx
        self.commands[env_ids, 1] = 0.0

        # Sets one-hot motion primitive choices and handles motionless envs
        self.update_commands()

        # Clip x-axis velocity command
        self.commands[env_ids, 0] = torch.clip(self.commands[env_ids, 0], *self.cfg.scaled_lin_vel_x_command_limits)

    def gait_motion_prim_choice(self) -> torch.Tensor:
        """[num_envs] motion primitive id of each env's gait, turn direction by the yaw command sign."""
        prim_ids = self.gait_prim_ids[self.gait_ids]
        if self.turn_gait_id >= 0:
            turn_prim_ids = torch.where(self.commands[:, 2] < 0.0, self.turn_right_prim_id, self.turn_left_prim_id)
            prim_ids = torch.where(self.gait_ids == self.turn_gait_id, turn_prim_ids, prim_ids)
        return prim_ids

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
