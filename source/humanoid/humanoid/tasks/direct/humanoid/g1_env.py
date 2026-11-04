# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import os

import gymnasium as gym
import torch
from collections.abc import Sequence

import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation
from isaaclab.envs import DirectRLEnv
from isaaclab.markers import VisualizationMarkers
from isaaclab.sensors import ContactSensor, RayCaster

from .g1_env_cfg import G1FlatEnvCfg, G1RoughEnvCfg


class G1Env(DirectRLEnv):
    cfg: G1FlatEnvCfg | G1RoughEnvCfg

    def __init__(self, cfg: G1FlatEnvCfg | G1RoughEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        # Joint position command (deviation from default joint positions)
        self.actions = torch.zeros(self.num_envs, gym.spaces.flatdim(self.single_action_space), device=self.device)
        self.previous_actions = torch.zeros(
            self.num_envs, gym.spaces.flatdim(self.single_action_space), device=self.device
        )

        # x and y-axis linear velocity and yaw angular velocity commands
        self.commands = torch.zeros(self.num_envs, 3, device=self.device)

        # per-env action latency in physics substeps (cfg.action_delay_substeps), resampled per episode in _reset_idx
        self._action_delays = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._delay_substep = 0
        self._last_target = None  # the target applied at the previous physics substep
        self._held_target = None  # the target still in force from the previous policy step
        # per-env first-order actuator lag (cfg.actuator_lag_tau_s), resampled per episode in _reset_idx
        self._lag_alpha = torch.ones(self.num_envs, 1, device=self.device)
        self._lag_state = None  # the lagged target actually applied at the previous physics substep

        # died environments
        self.died = torch.zeros(self.num_envs, device=self.device)

        # Logging
        self.episode_sums = {
            key: torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
            for key in [
                "termination",
                "track_lin_vel_xy_exp",
                "track_ang_vel_z_exp",
                "lin_vel_z_l2",
                "ang_vel_xy_l2",
                "dof_torques_l2",
                "dof_acc_l2",
                "joint_pos_limit",
                "joint_deviation_hip",
                "joint_deviation_arm",
                "joint_deviation_torso",
                "action_rate_l2",
                "feet_air_time",
                "feet_slide",
                "flat_orientation_l2",
            ]
        }

        # Get specific body indices
        self.base_id, _ = self.contact_sensor.find_bodies("torso_link")
        self.feet_ids, _ = self.contact_sensor.find_bodies(".*_ankle_roll_link")

        # For rewards
        self.undesired_contact_ids, _ = self.contact_sensor.find_bodies(self.cfg.undesired_contact_link_names)
        self.feet_link_ids, _ = self.robot.find_bodies(".*_ankle_roll_link")

        # Get specific joint indices
        self.actuated_joint_ids, _ = self.robot.find_joints(self.cfg.actuated_joint_names)
        # ([7], ['left_hip_yaw_joint'])
        # ([8], ['right_hip_yaw_joint'])
        # ([3], ['left_hip_roll_joint'])
        # ([4], ['right_hip_roll_joint'])
        # ([0], ['left_hip_pitch_joint'])
        # ([1], ['right_hip_pitch_joint'])
        # ([11], ['left_knee_joint'])
        # ([12], ['right_knee_joint'])
        # ([2], ['waist_yaw_joint'])
        # ([15], ['left_ankle_pitch_joint'])
        # ([16], ['right_ankle_pitch_joint'])
        # ([19], ['left_ankle_roll_joint'])
        # ([20], ['right_ankle_roll_joint'])
        # ([5], ['left_shoulder_pitch_joint'])
        # ([6], ['right_shoulder_pitch_joint'])
        # ([9], ['left_shoulder_roll_joint'])
        # ([10], ['right_shoulder_roll_joint'])
        # ([13], ['left_shoulder_yaw_joint'])
        # ([14], ['right_shoulder_yaw_joint'])
        # ([17], ['left_elbow_joint'])
        # ([18], ['right_elbow_joint'])
        # ([21], ['left_wrist_roll_joint'])
        # ([22], ['right_wrist_roll_joint'])        

        self.torso_ids, _ = self.robot.find_joints(self.cfg.torso_joint_names)
        self.ankle_ids, _ = self.robot.find_joints(self.cfg.ankle_joint_names)
        self.hip_ids, _ = self.robot.find_joints(self.cfg.hip_joint_names)
        self.arm_ids, _ = self.robot.find_joints(self.cfg.arm_joint_names)

        self.acc_penalized_joint_ids, _ = self.robot.find_joints(self.cfg.acc_penalized_joint_names)
        self.torque_penalized_joint_ids, _ = self.robot.find_joints(self.cfg.torque_penalized_joint_names)

        # Random heading tracking and standing still envs
        self.heading_targets = torch.zeros(self.num_envs, device=self.device)
        self.heading_tracking_envs = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.standing_still_envs = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        # Visualization
        self.set_debug_vis(self.cfg.debug_vis)

        # Time since last velocity resampling
        self.steps_since_resample = torch.zeros(self.num_envs, dtype=torch.int, device=self.device)

        # Timestep-wise logs for evaluation
        self.is_play_mode = "PLAY" in self.cfg.__class__.__name__
        self.is_eval_mode = hasattr(self.cfg, "eval_mode") and self.cfg.eval_mode
        if self.is_eval_mode:
            self.eval_buf_size = int(self.cfg.episode_length_s / (self.cfg.decimation * self.cfg.sim.dt))
            self.eval_step_idx = 0

            # Base velocity-related
            self.log_base_linear_vel = torch.zeros(self.num_envs, 3, self.eval_buf_size, dtype=torch.float, device=self.device)
            self.log_base_angular_vel = torch.zeros(self.num_envs, 3, self.eval_buf_size, dtype=torch.float, device=self.device)
            self.log_base_tracked_vel = torch.zeros(self.num_envs, 3, self.eval_buf_size, dtype=torch.float, device=self.device)
            self.log_commands = torch.zeros(self.num_envs, 3, self.eval_buf_size, dtype=torch.float, device=self.device)

            # Joint-related
            self.log_joint_acc = torch.zeros(self.num_envs, 23, self.eval_buf_size, dtype=torch.float, device=self.device)
            self.log_energy = torch.zeros(self.num_envs, 1, self.eval_buf_size, dtype=torch.float, device=self.device)

            # Foot-related
            self.log_feet_forces = torch.zeros(self.num_envs, 2, 3, self.eval_buf_size, dtype=torch.float, device=self.device)

            # Survival-related
            self.died_persistent = torch.zeros(self.num_envs, device=self.device)
            self.log_died = torch.zeros(self.num_envs, 1, self.eval_buf_size, dtype=torch.bool, device=self.device)
            self.log_survival_mask = torch.zeros(self.num_envs, 1, self.eval_buf_size, dtype=torch.float, device=self.device)
            self.log_survival_time = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)

    def _setup_scene(self):
        self.robot = Articulation(self.cfg.robot)
        self.scene.articulations["robot"] = self.robot

        self.contact_sensor = ContactSensor(self.cfg.contact_sensor)
        self.scene.sensors["contact_sensor"] = self.contact_sensor

        if isinstance(self.cfg, G1RoughEnvCfg):
            self.height_scanner = RayCaster(self.cfg.height_scanner)
            self.scene.sensors["height_scanner"] = self.height_scanner

        self.cfg.terrain.num_envs = self.scene.cfg.num_envs
        self.cfg.terrain.env_spacing = self.scene.cfg.env_spacing
        self.terrain = self.cfg.terrain.class_type(self.cfg.terrain)

        # clone and replicate
        self.scene.clone_environments(copy_from_source=False)

        # add lights
        light_cfg = self.cfg.light
        light_cfg.func("/World/Light", light_cfg)

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self.actions = actions.clone()
        self.processed_actions = self.cfg.action_scale * self.actions + self.robot.data.default_joint_pos[:, self.actuated_joint_ids]

    def _apply_action(self) -> None:
        target = self.processed_actions
        if getattr(self.cfg, "action_delay_substeps", None):
            if self._last_target is None:
                self._last_target = target.clone()
            if self._delay_substep == 0:
                self._held_target = self._last_target.clone()
            target = torch.where(
                (self._delay_substep < self._action_delays).unsqueeze(1), self._held_target, target
            )
            self._last_target = target
            self._delay_substep = (self._delay_substep + 1) % self.cfg.decimation
        if getattr(self.cfg, "actuator_lag_tau_s", None):
            if self._lag_state is None:
                self._lag_state = target.clone()
            self._lag_state = self._lag_state + self._lag_alpha * (target - self._lag_state)
            target = self._lag_state
        self.robot.set_joint_position_target(target, joint_ids=self.actuated_joint_ids)

    def _get_observations(self) -> dict:
        if self.cfg.sample_commands:
            self.update_commands()
        self.previous_actions = self.actions.clone().detach()

        height_data = None
        if isinstance(self.cfg, G1RoughEnvCfg):
            height_data = self.height_scanner.data.pos_w[:, 2].unsqueeze(1) - self.height_scanner.data.ray_hits_w[..., 2] - 0.5

        sensory_obs = {
            "base_lin_vel": self.robot.data.root_lin_vel_b.clone(),
            "base_ang_vel": self.robot.data.root_ang_vel_b.clone(),
            "base_projected_gravity": self.robot.data.projected_gravity_b.clone(),
            "joint_pos": self.robot.data.joint_pos[:, self.actuated_joint_ids] - self.robot.data.default_joint_pos[:, self.actuated_joint_ids],
            "joint_vel": self.robot.data.joint_vel[:, self.actuated_joint_ids] - self.robot.data.default_joint_vel[:, self.actuated_joint_ids],
            "height_scan": height_data,
        }
        sensory_state = {key: value.clone() if value is not None else None for key, value in sensory_obs.items()}

        # Apply noises to policy sensory obs
        if self.cfg.observation_noises.enable:
            self.apply_observation_noises(sensory_obs)

        # Scale and clip policy sensory obs
        if self.cfg.normalize_sensory_observations:
            sensory_obs["base_ang_vel"] *= 0.2
            sensory_obs["joint_vel"] *= 0.05
        if isinstance(self.cfg, G1RoughEnvCfg):
            sensory_obs["height_scan"] = sensory_obs["height_scan"].clip(-1.0, 1.0)

        # Scale and clip noiseless sensory obs for critic
        if self.cfg.normalize_sensory_observations:
            sensory_state["base_ang_vel"] *= 0.2
            sensory_state["joint_vel"] *= 0.05
        if isinstance(self.cfg, G1RoughEnvCfg):
            sensory_state["height_scan"] = sensory_state["height_scan"].clip(-1.0, 1.0)

        # Pack observations
        obs = torch.cat([tensor for tensor in sensory_obs.values() if tensor is not None] + [self.commands, self.actions], dim=-1)
        critic_obs = torch.cat([tensor for tensor in sensory_state.values() if tensor is not None] + [self.commands, self.actions], dim=-1)
        observations = {"policy": obs, "critic": critic_obs}

        self.get_global_robot_pose()

        return observations

    def _get_rewards(self) -> torch.Tensor:
        # termination
        termination = self.died.clone().float()

        # linear velocity tracking
        vel_yaw = math_utils.quat_rotate_inverse(
            math_utils.yaw_quat(self.robot.data.root_quat_w), self.robot.data.root_lin_vel_w[:, :3]
        )
        lin_vel_error = torch.sum(torch.square(self.commands[:, :2] - vel_yaw[:, :2]), dim=1)
        lin_vel_error_mapped = torch.exp(-lin_vel_error / 0.25)

        # yaw rate tracking
        yaw_rate_error = torch.square(self.commands[:, 2] - self.robot.data.root_ang_vel_w[:, 2])
        yaw_rate_error_mapped = torch.exp(-yaw_rate_error / 0.25)

        # z velocity tracking
        z_vel_error = torch.square(self.robot.data.root_lin_vel_b[:, 2])

        # angular velocity x/y
        ang_vel_error = torch.sum(torch.square(self.robot.data.root_ang_vel_b[:, :2]), dim=1)

        # joint torques
        joint_torques = torch.sum(torch.square(self.robot.data.applied_torque[:, self.torque_penalized_joint_ids]), dim=1)

        # joint acceleration
        joint_accel = torch.sum(torch.square(self.robot.data.joint_acc[:, self.acc_penalized_joint_ids]), dim=1)

        # joint position limits
        out_of_limits = -(
            self.robot.data.joint_pos[:, self.ankle_ids] - self.robot.data.soft_joint_pos_limits[:, self.ankle_ids, 0]
        ).clip(max=0.0)
        out_of_limits += (
            self.robot.data.joint_pos[:, self.ankle_ids] - self.robot.data.soft_joint_pos_limits[:, self.ankle_ids, 1]
        ).clip(min=0.0)
        joint_pos_limit = torch.sum(out_of_limits, dim=1)

        # joint deviations
        hip_deviation = torch.sum(torch.abs(self.robot.data.joint_pos[:, self.hip_ids] - self.robot.data.default_joint_pos[:, self.hip_ids]), dim=1)
        arm_deviation = torch.sum(torch.abs(self.robot.data.joint_pos[:, self.arm_ids] - self.robot.data.default_joint_pos[:, self.arm_ids]), dim=1)
        torso_deviation = torch.sum(torch.abs(self.robot.data.joint_pos[:, self.torso_ids] - self.robot.data.default_joint_pos[:, self.torso_ids]), dim=1)

        # action rate
        action_rate = torch.sum(torch.square(self.actions - self.previous_actions), dim=1)

        # feet air time
        air_time = self.contact_sensor.data.current_air_time[:, self.feet_ids]
        contact_time = self.contact_sensor.data.current_contact_time[:, self.feet_ids]
        in_contact = contact_time > 0.0
        in_mode_time = torch.where(in_contact, contact_time, air_time)
        single_stance = torch.sum(in_contact.int(), dim=1) == 1
        # no reward for zero command
        feet_air_time = torch.min(torch.where(single_stance.unsqueeze(-1), in_mode_time, 0.0), dim=1)[0]
        feet_air_time = torch.clamp(feet_air_time, max=0.4)
        feet_air_time *= torch.norm(self.commands[:, :2], dim=1) > 0.1

        # feet slide
        contacts = self.contact_sensor.data.net_forces_w_history[:, :, self.feet_ids, :].norm(dim=-1).max(dim=1)[0] > 1.0
        body_vel = self.robot.data.body_lin_vel_w[:, self.feet_ids, :2]
        feet_slide = torch.sum(body_vel.norm(dim=-1) * contacts, dim=1)

        # flat orientation
        flat_orientation = torch.sum(torch.square(self.robot.data.projected_gravity_b[:, :2]), dim=1)

        rewards = {
            "termination": termination * self.cfg.termination_reward_scale * self.step_dt,
            "track_lin_vel_xy_exp": lin_vel_error_mapped * self.cfg.lin_vel_reward_scale * self.step_dt,
            "track_ang_vel_z_exp": yaw_rate_error_mapped * self.cfg.yaw_rate_reward_scale * self.step_dt,
            "lin_vel_z_l2": z_vel_error * self.cfg.z_vel_reward_scale * self.step_dt,
            "ang_vel_xy_l2": ang_vel_error * self.cfg.ang_vel_reward_scale * self.step_dt,
            "dof_torques_l2": joint_torques * self.cfg.joint_torque_reward_scale * self.step_dt,
            "dof_acc_l2": joint_accel * self.cfg.joint_accel_reward_scale * self.step_dt,
            "joint_pos_limit": joint_pos_limit * self.cfg.joint_pos_limit_reward_scale * self.step_dt,
            "joint_deviation_hip": hip_deviation * self.cfg.joint_deviation_hip_reward_scale * self.step_dt,
            "joint_deviation_arm": arm_deviation * self.cfg.joint_deviation_arm_reward_scale * self.step_dt,
            "joint_deviation_torso": torso_deviation * self.cfg.joint_deviation_torso_reward_scale * self.step_dt,
            "action_rate_l2": action_rate * self.cfg.action_rate_reward_scale * self.step_dt,
            "feet_air_time": feet_air_time * self.cfg.feet_air_time_reward_scale * self.step_dt,
            "feet_slide": feet_slide * self.cfg.feet_slide_reward_scale * self.step_dt,
            "flat_orientation_l2": flat_orientation * self.cfg.flat_orientation_reward_scale * self.step_dt,
        }
        total_reward = torch.sum(torch.stack(list(rewards.values())), dim=0)

        # Logging
        for key, value in rewards.items():
            self.episode_sums[key] += value.detach()

        return total_reward

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        time_out = self.episode_length_buf >= self.max_episode_length
        net_contact_forces = self.contact_sensor.data.net_forces_w_history
        self.died = torch.any(torch.max(torch.norm(net_contact_forces[:, :, self.base_id], dim=-1), dim=1)[0] > 1.0, dim=1)

        if self.cfg.terminate_by_base_height:
            base_height_threshold = self.get_adjusted_target_base_height(self.cfg.termination_base_height_threshold)
            self.died = torch.logical_or(self.died, self.robot.data.root_pos_w[:, 2] < base_height_threshold)

        if self.cfg.terminate_by_orientation:
            self.died = torch.logical_or(self.died, torch.acos(-self.robot.data.projected_gravity_b[:, 2]).abs() > self.cfg.termination_orientation_threshold)

        if self.is_eval_mode:
            self.died_persistent = torch.logical_or(self.died, self.died_persistent)
            self._update_eval_logs()

        # Increment resample timer
        self.steps_since_resample += 1 

        return self.died.clone(), time_out

    def _reset_idx(self, env_ids: Sequence[int] | None):
        # Log distance traveled
        distances = torch.norm(self.robot.data.root_pos_w[env_ids, :2] - self.terrain.env_origins[env_ids, :2], dim=1)

        # Apply curriculum
        if self.cfg.enable_curriculum:
            mean_terrain_level, max_terrain_level = self.apply_curriculum(env_ids)

        # Reset envs
        if env_ids is None or len(env_ids) == self.num_envs:
            env_ids = self.robot._ALL_INDICES
        self.robot.reset(env_ids)
        super()._reset_idx(env_ids)

        # resample the per-env action latency and actuator lag; held/lagged targets restart from the reset pose
        if getattr(self.cfg, "action_delay_substeps", None) or getattr(self.cfg, "actuator_lag_tau_s", None):
            default = self.robot.data.default_joint_pos[env_ids][:, self.actuated_joint_ids]
        if getattr(self.cfg, "action_delay_substeps", None):
            lo, hi = self.cfg.action_delay_substeps
            self._action_delays[env_ids] = torch.randint(lo, hi + 1, (len(env_ids),), device=self.device)
            if self._last_target is not None:
                self._last_target[env_ids] = default
            if self._held_target is not None:
                self._held_target[env_ids] = default
        if getattr(self.cfg, "actuator_lag_tau_s", None):
            lo, hi = self.cfg.actuator_lag_tau_s
            tau = lo + (hi - lo) * torch.rand(len(env_ids), 1, device=self.device)
            self._lag_alpha[env_ids] = self.cfg.sim.dt / (tau + self.cfg.sim.dt)
            if self._lag_state is not None:
                self._lag_state[env_ids] = default

        if len(env_ids) == self.num_envs:
            # Spread out the resets to avoid spikes in training when many environments reset at a similar time
            self.episode_length_buf[:] = torch.randint_like(self.episode_length_buf, high=int(self.max_episode_length))

            # If we are evaluating, we want all envs to have the same max episode length
            if self.is_eval_mode or self.is_play_mode or self.cfg.nav_mode:
                self.episode_length_buf[:] = 0

        self.actions[env_ids] = 0.0
        self.previous_actions[env_ids] = 0.0

        # Reset robot state - redo the position reset to apply curriculum
        default_root_state = self.robot.data.default_root_state[env_ids].clone()

        reset_base_cfg = self.cfg.events.reset_base
        if reset_base_cfg is not None and "pose_range" in reset_base_cfg.params:
            range_list = [reset_base_cfg.params['pose_range'].get(key, (0.0, 0.0)) for key in ["x", "y", "z", "roll", "pitch", "yaw"]]
        else:
            range_list = [(0.0, 0.0)] * 6
        ranges = torch.tensor(range_list, device=self.device)
        rand_samples = math_utils.sample_uniform(ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=self.device)
        
        positions = default_root_state[:, 0:3] + self.terrain.env_origins[env_ids] + rand_samples[:, 0:3]
        orientations_delta = math_utils.quat_from_euler_xyz(rand_samples[:, 3], rand_samples[:, 4], rand_samples[:, 5])
        orientations = math_utils.quat_mul(default_root_state[:, 3:7], orientations_delta)
        self.robot.write_root_pose_to_sim(torch.cat([positions, orientations], dim=-1), env_ids)

        if reset_base_cfg is None:
            self.robot.write_root_velocity_to_sim(default_root_state[:, 7:], env_ids)
        
        if self.cfg.events.reset_robot_joints is None:
            self.robot.write_joint_state_to_sim(self.robot.data.default_joint_pos[env_ids], self.robot.data.default_joint_vel[env_ids], None, env_ids)

        # Sample new commands
        if self.cfg.sample_commands:
            self.sample_new_commands(env_ids)
        else:
            self.commands[env_ids, :3] = torch.zeros(len(env_ids), 3, dtype=torch.float32, device=self.device)

        # Logging
        extras = dict()
        for key in self.episode_sums.keys():
            episodic_sum_avg = torch.mean(self.episode_sums[key][env_ids])
            extras["Episode_Reward/" + key] = episodic_sum_avg / self.max_episode_length_s
            self.episode_sums[key][env_ids] = 0.0

        extras["Episode_Termination/base_contact"] = torch.count_nonzero(self.reset_terminated[env_ids]).item()
        extras["Episode_Termination/time_out"] = torch.count_nonzero(self.reset_time_outs[env_ids]).item()

        if self.cfg.enable_curriculum:
            extras["Metrics/Mean_terrain_level"] = mean_terrain_level
            extras["Metrics/Max_terrain_level"] = max_terrain_level

        extras["Metrics/Mean_distance"] = torch.mean(distances)
        extras["Metrics/Max_distance"] = torch.max(distances)

        self.extras["log"] = dict()
        self.extras["log"].update(extras)

    def get_global_robot_pose(self):
        xy_w = self.robot.data.root_pos_w[:, :2]  # (num_envs, 2)
        w, x, y, z = self.robot.data.root_quat_w.unbind(-1)
        siny_cosp = 2.0 * (w * z + x * y)
        cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
        yaw_w = torch.atan2(siny_cosp, cosy_cosp)
        yaw_w_2d = yaw_w.unsqueeze(-1)  # (num_envs, 1)
        robot_pose = torch.cat((xy_w, yaw_w_2d), dim=1)
        self.extras["robot_pose"] = robot_pose
        self.extras["robot_pose_full"] = torch.cat((self.robot.data.root_pos_w, self.robot.data.root_quat_w), dim=1)

    def sample_new_commands(self, env_ids: Sequence[int]):
        # Reset timer
        self.steps_since_resample[env_ids] = 0

        # Sample new commands
        rand = torch.empty(len(env_ids), device=self.device)
        self.commands[env_ids, 0] = rand.uniform_(*self.cfg.commands.lin_vel_x_ranges)
        self.commands[env_ids, 1] = rand.uniform_(*self.cfg.commands.lin_vel_y_ranges)
        self.commands[env_ids, 2] = rand.uniform_(*self.cfg.commands.ang_vel_z_ranges)
        turn_in_place = rand.uniform_(0.0, 1.0) < getattr(self.cfg.commands, "turn_in_place_envs_prob", 0.0)
        self.commands[env_ids, 0] *= ~turn_in_place

        # Sample heading tracking and standing still environments
        self.standing_still_envs[env_ids] = rand.uniform_(0.0, 1.0) <= self.cfg.commands.standing_still_envs_prob
        self.heading_tracking_envs[env_ids] = rand.uniform_(0.0, 1.0) <= self.cfg.commands.heading_tracking_envs_prob
        self.heading_targets[env_ids] = rand.uniform_(*self.cfg.commands.heading_target_ranges)

    def update_commands(self):
        if self.cfg.commands.sample_heading_tracking_envs:
            env_ids = self.heading_tracking_envs.nonzero(as_tuple=False).flatten()
            heading_errors = math_utils.wrap_to_pi(self.heading_targets[env_ids] - self.robot.data.heading_w[env_ids])

            self.commands[env_ids, 2] = torch.clip(
                heading_errors * self.cfg.commands.heading_tracking_kp, *self.cfg.commands.ang_vel_z_ranges
            )

        if self.cfg.commands.sample_standing_still_envs:
            env_ids = self.standing_still_envs.nonzero(as_tuple=False).flatten()
            self.commands[env_ids, :3] = 0.0

    def apply_curriculum(self, env_ids: Sequence[int]) -> tuple[torch.Tensor, torch.Tensor]:
        # compute the distance the robot walked
        distance = torch.norm(
            self.robot.data.root_pos_w[env_ids, :2] - self.terrain.env_origins[env_ids, :2], dim=1
        )

        # robots that walked far enough progress to harder terrains
        move_up = distance > self.terrain.cfg.terrain_generator.size[0] / 2

        # robots that walked less than half of their required distance go to simpler terrains
        move_down = distance < torch.norm(self.commands[env_ids, :2], dim=1) * self.max_episode_length_s * 0.5
        move_down *= ~move_up

        # update terrain levels
        self.terrain.update_env_origins(env_ids, move_up, move_down)

        # return the mean and max terrain level
        return torch.mean(self.terrain.terrain_levels.float()), torch.max(self.terrain.terrain_levels.float())

    def apply_observation_noises(self, obs: dict[str, torch.Tensor]):
        # apply all noises listed in config to given observations
        for key, noise in self.cfg.observation_noises.noises.items():
            # if matching key is not found or the observation is None
            if key not in obs or obs[key] is None:
                continue

            # apply noise to the observation
            obs[key] = noise.func(obs[key], noise)

    def _set_debug_vis_impl(self, debug_vis: bool):
        if debug_vis:
            # Create markers if necessary for the first time
            if not hasattr(self, "goal_vel_visualizer"):
                self.goal_vel_visualizer = VisualizationMarkers(self.cfg.goal_vel_visualizer_cfg)
                self.current_vel_visualizer = VisualizationMarkers(self.cfg.current_vel_visualizer_cfg)

            self.goal_vel_visualizer.set_visibility(True)
            self.current_vel_visualizer.set_visibility(True)
        else:
            if hasattr(self, "goal_vel_visualizer"):
                self.goal_vel_visualizer.set_visibility(False)
                self.current_vel_visualizer.set_visibility(False)

    def _debug_vis_callback(self, event):
        # Check if robot is initialized
        if not self.robot.is_initialized:
            return

        # Get marker location
        base_pos_w = self.robot.data.root_pos_w.clone()
        base_pos_w[:, 2] += 1.0

        vel_des_arrow_scale, vel_des_arrow_quat = self.resolve_xy_velocity_to_arrow(self.commands[:, :2])
        vel_arrow_scale, vel_arrow_quat = self.resolve_xy_velocity_to_arrow(self.robot.data.root_lin_vel_b[:, :2])

        # Display markers
        self.goal_vel_visualizer.visualize(base_pos_w, vel_des_arrow_quat, vel_des_arrow_scale)
        self.current_vel_visualizer.visualize(base_pos_w, vel_arrow_quat, vel_arrow_scale)

    def resolve_xy_velocity_to_arrow(self, xy_velocity: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Converts the XY base velocity command to arrow direction rotation."""

        # Arrow scale
        default_scale = self.goal_vel_visualizer.cfg.markers["arrow"].scale
        arrow_scale = torch.tensor(default_scale, device=self.device).repeat(xy_velocity.shape[0], 1)
        arrow_scale[:, 0] *= torch.linalg.norm(xy_velocity, dim=1) * 3.0

        # Arrow direction
        heading_angle = torch.atan2(xy_velocity[:, 1], xy_velocity[:, 0])
        zeros = torch.zeros_like(heading_angle)
        arrow_quat = math_utils.quat_from_euler_xyz(zeros, zeros, heading_angle)

        # Convert everything back from base to world frame
        base_quat_w = self.robot.data.root_quat_w
        arrow_quat = math_utils.quat_mul(base_quat_w, arrow_quat)

        return arrow_scale, arrow_quat

    def get_adjusted_target_base_height(self, target_base_height):
        if not hasattr(self, "height_scanner"):
            return target_base_height

        ray_hits = self.height_scanner.data.ray_hits_w[..., 2].clone()
        if not torch.isnan(ray_hits).any() and not torch.isinf(ray_hits).any() and torch.max(torch.abs(ray_hits)) < 1e6:
            return target_base_height + torch.mean(ray_hits, dim=1)

        num_nan = torch.sum(torch.isnan(ray_hits), dim=-1)
        num_inf = torch.sum(torch.isinf(ray_hits), dim=-1)
        num_outlier = torch.sum(torch.abs(ray_hits) >= 1e6, dim=-1)

        ray_hits[torch.isnan(ray_hits)] = 0.0
        ray_hits[torch.isinf(ray_hits)] = 0.0
        ray_hits[torch.abs(ray_hits) > 1e6] = 0.0

        # Use the average of the valid ray hits to adjust the target height
        adjusted_target_height = target_base_height + torch.sum(ray_hits, dim=-1) / (ray_hits.shape[1] - num_nan - num_inf - num_outlier)

        # If all the ray hits are illegal, use the root link position
        all_illegal_env = (num_nan + num_inf + num_outlier) == ray_hits.shape[1]
        adjusted_target_height[all_illegal_env] = self.robot.data.root_pos_w[all_illegal_env, 2]

        return adjusted_target_height

    # Evaluation-related functions
    def _update_eval_logs(self):
        if self.eval_step_idx > self.eval_buf_size - 1:
            return

        self.log_base_linear_vel[:, :, self.eval_step_idx] = self.robot.data.root_lin_vel_b
        self.log_base_angular_vel[:, :, self.eval_step_idx] = self.robot.data.root_ang_vel_b

        self.log_feet_forces[:, :, :, self.eval_step_idx] = self.contact_sensor.data.net_forces_w[:, self.feet_ids, :]

        self.log_joint_acc[:, :, self.eval_step_idx] = self.robot.data.joint_acc[:, self.actuated_joint_ids]
        energy = torch.sum(torch.abs(self.robot.data.applied_torque[:, self.actuated_joint_ids] * self.robot.data.joint_vel[:, self.actuated_joint_ids]), dim=1)
        self.log_energy[:, :, self.eval_step_idx] = energy.reshape(-1, 1)

        self.log_commands[:, :, self.eval_step_idx] = self.commands[:, :3]
        self.log_base_tracked_vel[:, :2, self.eval_step_idx] = self.log_base_linear_vel[:, :2, self.eval_step_idx]
        self.log_base_tracked_vel[:, 2, self.eval_step_idx] = self.log_base_angular_vel[:, 2, self.eval_step_idx]

        self.log_died[:, :, self.eval_step_idx] = self.died_persistent.reshape(-1, 1)

        # Increment idx
        self.eval_step_idx += 1

    def save_eval_logs(self, dir):
        if not os.path.exists(dir):
            os.makedirs(dir)

        # Post process logs
        self.log_survival_mask = torch.logical_not(self.log_died).float()

        # Compute survival time, account for envs that survived all the way
        death_indices = torch.argmax(self.log_died.int(), dim=2).squeeze(1)  # Survival time for envs that died, 0 otherwise
        no_death_envs = ~self.log_died.any(dim=2).squeeze(1)  # Mask for envs that did not die
        self.log_survival_time = torch.where(no_death_envs, torch.tensor(self.log_died.shape[2], dtype=torch.float, device=self.log_survival_time.device), death_indices.float())

        mean_cot, std_cot = self._compute_mean_cost_of_transport()
        mean_ang_vel, std_ang_vel = self._compute_mean_angular_velocity()
        mean_lin_vel_z, std_lin_vel_z = self._compute_mean_vertical_velocity()
        mean_joint_acc, std_joint_acc = self._compute_mean_joint_accelerations()
        mean_vel_mae, std_vel_mae = self._compute_velocity_tracking_mae()
        mean_horizontal_forces, std_horizontal_forces = self._compute_mean_horizontal_feet_forces()

        # Metrics
        metrics = (
            f"Survived: {torch.sum(torch.logical_not(self.log_died.any(dim=2).squeeze(1)))}/{self.num_envs}\n"
            f"Success Rate: {self._compute_success_rate()}\n"
            f"CoT: {mean_cot:.3f} +- {std_cot:.6f}\n"
            f"Z Linear Vel: {mean_lin_vel_z:.3f} +- {std_lin_vel_z:.6f}\n"
            f"Joint Acc: {mean_joint_acc:.3f} +- {std_joint_acc:.6f}\n"
            f"Angular Vel: {mean_ang_vel:.3f} +- {std_ang_vel:.6f}\n"
            f"Vel MAE: {mean_vel_mae:.3f} +- {std_vel_mae:.6f}\n"
            f"Horizontal Feet Forces: {mean_horizontal_forces:.3f} +- {std_horizontal_forces:.6f}\n"
        )

        with open(os.path.join(dir, "metrics.txt"), "w") as f:
            f.write(metrics)

        print(f"Evaluation complete.")
        print(metrics)

    def _compute_success_rate(self):
        survived_envs = torch.logical_not(self.log_died.any(dim=2).squeeze(1))

        return torch.sum(survived_envs) / self.num_envs

    def _compute_mean_cost_of_transport(self):
        mass = torch.sum(self.robot.data.default_mass[0, :], dim=0)
        gravity_acc = 9.80665

        energy_sums = torch.sum(self.log_energy * self.log_survival_mask, dim=2).squeeze(1)

        command_mask = self.log_commands != 0.0
        tracked_velocities = self.log_base_tracked_vel * command_mask
        velocity_sums = torch.sum(torch.abs(tracked_velocities * self.log_survival_mask), dim=(1, 2))

        # Exclude envs with zero velocity sums (e.g. dying before receiving nonzero commands)
        valid_envs = velocity_sums > 1e-6
        if not valid_envs.any():
            return torch.tensor(0.0), torch.tensor(0.0)

        cost_of_transports = energy_sums[valid_envs] / (mass * gravity_acc * velocity_sums[valid_envs] + 1e-6)

        return torch.mean(cost_of_transports), torch.std(cost_of_transports)

    def _compute_mean_angular_velocity(self):
        # The episodic mean of the mean undesired COM angular velocity (pitch and roll)
        mean_angular_vel = torch.mean(torch.abs(self.log_base_angular_vel[:, :2, :] * self.log_survival_mask), dim=1)
        episodic_mean_angular_vel = torch.sum(mean_angular_vel, dim=1) / (self.log_survival_time + 1e-6)

        # Mean over all envs
        return torch.mean(episodic_mean_angular_vel), torch.std(episodic_mean_angular_vel)

    def _compute_mean_vertical_velocity(self):
        # The episodic mean of the mean lateral COM linear velocity
        episodic_mean_vertical_vel = torch.sum(
            torch.abs(self.log_base_linear_vel[:, 2, :] * self.log_survival_mask.squeeze(1)), dim=1) / (self.log_survival_time + 1e-6)

        # Mean over all envs
        return torch.mean(episodic_mean_vertical_vel), torch.std(episodic_mean_vertical_vel)

    def _compute_mean_joint_accelerations(self):
        # The episodic mean of the mean joint acceleration
        mean_joint_acc = torch.mean(torch.abs(self.log_joint_acc * self.log_survival_mask), dim=1)
        episodic_mean_joint_acc = torch.sum(mean_joint_acc, dim=1) / (self.log_survival_time + 1e-6)

        # Mean over all envs
        return torch.mean(episodic_mean_joint_acc), torch.std(episodic_mean_joint_acc)

    def _compute_velocity_tracking_mae(self):
        # Compute the norm of the velocity tracking error, then take its episodic mean
        tracking_error = torch.norm((self.log_commands - self.log_base_tracked_vel) * self.log_survival_mask, dim=1)
        mean_tracking_error = torch.sum(tracking_error, dim=1) / (self.log_survival_time + 1e-6)

        # Mean over all envs
        return torch.mean(mean_tracking_error), torch.std(mean_tracking_error)

    def _compute_mean_horizontal_feet_forces(self):
        feet_horizontal_forces = torch.norm(self.log_feet_forces[:, :, :2, :], dim=2)
        mean_horizontal_forces = torch.mean(feet_horizontal_forces, dim=1) * self.log_survival_mask.squeeze(1)
        episodic_mean_forces = torch.sum(mean_horizontal_forces, dim=1) / (self.log_survival_time + 1e-6)

        # Mean over all envs
        return torch.mean(episodic_mean_forces), torch.std(episodic_mean_forces)
