# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import os

import gymnasium as gym
import numpy as np
import torch
from collections.abc import Sequence

import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation
from isaaclab.envs import DirectRLEnv
from isaaclab.markers import VisualizationMarkers
from isaaclab.sensors import ContactSensor, RayCaster

from .g1_env_cfg import G1FlatEnvCfg, G1RoughEnvCfg


class G1RoughEnv(DirectRLEnv):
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

        # died environments
        self.died = torch.zeros(self.num_envs, device=self.device)

        # For terrain-specific rewards
        # Get terrain ids for edge penalties
        self.edge_terrain_ids = []
        for idx, (_, sub_terrain) in enumerate(self.cfg.terrain.terrain_generator.sub_terrains.items()):
            if isinstance(sub_terrain, tuple(self.cfg.edge_terrains)):
                self.edge_terrain_ids.append(idx)
        self.edge_terrain_ids = torch.tensor(self.edge_terrain_ids, dtype=torch.int, device=self.device)

        # Prepare a map of column to terrain type (TerrainImporter.terrain_types denote column, not type)
        # normalize the proportions of the sub-terrains
        proportions = np.array([sub_cfg.proportion for sub_cfg in self.cfg.terrain.terrain_generator.sub_terrains.values()])
        proportions /= np.sum(proportions)

        # get terrain type for each column
        self.terrain_type_map = []
        for idx in range(self.cfg.terrain.terrain_generator.num_cols):
            sub_idx = np.min(np.where(idx / self.cfg.terrain.terrain_generator.num_cols + 0.001 < np.cumsum(proportions))[0])
            self.terrain_type_map.append(sub_idx)

        self.terrain_type_map = torch.tensor(self.terrain_type_map, dtype=torch.int, device=self.device)

        # Logging
        self.episode_sums = {
            key: torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
            for key in [
                "termination",
                "track_ang_vel_z_exp",
                "track_lin_vel_xy_exp",
                "feet_air_time",
                "lin_vel_z_l2",
                "dof_torques_l2",
                "dof_acc_l2",
                "action_rate_l2",
                "base_height",
                "flat_orientation",
                "ang_vel_xy_l2",
                "feet_contact_force",
                "feet_slide",
                "undesired_contact",
                "joint_pos_limit",
                "stationary_turn",
                "feet_distance",
                "feet_stumble",
                "feet_at_edge",
                "cheat",
                "airborne",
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

            # Foot height scanner for calculating underfoot terrain-related rewards
            self.left_foot_height_scanner = RayCaster(self.cfg.left_foot_height_scanner)
            self.right_foot_height_scanner = RayCaster(self.cfg.right_foot_height_scanner)
            self.scene.sensors["left_foot_height_scanner"] = self.left_foot_height_scanner
            self.scene.sensors["right_foot_height_scanner"] = self.right_foot_height_scanner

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
        self.robot.set_joint_position_target(self.processed_actions, joint_ids=self.actuated_joint_ids)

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
        if self.cfg.distill:
            observations = {"policy": obs[:, 3:81], "critic": critic_obs}
        else:
            observations = {"policy": obs, "critic": critic_obs}

        if self.cfg.add_global_pose:
            self.get_global_robot_pose()

        return observations

    def _get_rewards(self) -> torch.Tensor:
        # termination
        termination = self.died.clone().float()

        # yaw rate tracking (exp kernel as in the AIMP teachers; the linear tolerance with its 1.0-1.5 margins paid
        # a standing robot ~60% of the tracking reward, making standing still the optimum under pure RL)
        yaw_rate_error = torch.square(self.commands[:, 2] - self.robot.data.root_ang_vel_w[:, 2])
        yaw_rate_error = torch.exp(-yaw_rate_error / 0.25)

        # linear velocity tracking
        vel_yaw = math_utils.quat_apply_inverse(
            math_utils.yaw_quat(self.robot.data.root_quat_w), self.robot.data.root_lin_vel_w[:, :3]
        )
        lin_vel_error = torch.sum(torch.square(self.commands[:, :2] - vel_yaw[:, :2]), dim=1)
        lin_vel_error = torch.exp(-lin_vel_error / 0.25)

        # z velocity tracking
        z_vel_error = torch.square(self.robot.data.root_lin_vel_b[:, 2])

        # joint torques
        joint_torques = torch.sum(torch.square(self.robot.data.applied_torque[:, self.torque_penalized_joint_ids]), dim=1)

        # joint acceleration
        joint_accel = torch.sum(torch.square(self.robot.data.joint_acc[:, self.acc_penalized_joint_ids]), dim=1)

        # action rate
        action_rate = torch.sum(torch.square(self.actions - self.previous_actions), dim=1)

        # feet air time: reward single stance up to 0.4 s per foot (the event-based (last_air_time - 0.5) form
        # taxes every normal 0.3-0.45 s humanoid swing, penalizing stepping itself)
        air_time = self.contact_sensor.data.current_air_time[:, self.feet_ids]
        contact_time = self.contact_sensor.data.current_contact_time[:, self.feet_ids]
        in_contact = contact_time > 0.0
        in_mode_time = torch.where(in_contact, contact_time, air_time)
        single_stance = torch.sum(in_contact.int(), dim=1) == 1
        feet_air_time = torch.min(torch.where(single_stance.unsqueeze(-1), in_mode_time, 0.0), dim=1)[0]
        feet_air_time = torch.clamp(feet_air_time, max=0.4)
        # no reward for zero command
        feet_air_time *= torch.norm(self.commands[:, :2], dim=1) > 0.1

        # flat orientation
        flat_orientation = torch.sum(torch.square(self.robot.data.projected_gravity_b[:, :2]), dim=1)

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

        # feet stumble
        max_horizontal_forces = torch.max(torch.norm(self.contact_sensor.data.net_forces_w_history[:, :, self.feet_ids, :2], dim=-1), dim=1)[0]
        max_vertical_forces = torch.max(torch.abs(self.contact_sensor.data.net_forces_w_history[:, :, self.feet_ids, 2]), dim=1)[0]
        feet_stumbles = torch.sum(max_horizontal_forces > 5 * max_vertical_forces, dim=1)

        # feet at edge
        ray_hits = torch.stack((self.left_foot_height_scanner.data.ray_hits_w[..., 2], self.right_foot_height_scanner.data.ray_hits_w[..., 2]), dim=1)
        invalid_hits = torch.isnan(ray_hits) | torch.isinf(ray_hits) | (torch.abs(ray_hits) > 1e6)

        ray_hits_max = torch.max(torch.where(invalid_hits, torch.full_like(ray_hits, -torch.inf), ray_hits), dim=-1)[0]
        ray_hits_min = torch.min(torch.where(invalid_hits, torch.full_like(ray_hits, torch.inf), ray_hits), dim=-1)[0]
        ray_hits_range = ray_hits_max - ray_hits_min
        # Replace those with invalid hits with a fixed range (no hits are converted to infs, which often represent terrain gaps)
        ray_hits_range = torch.where(invalid_hits.any(dim=-1), torch.full_like(ray_hits_range, 0.3), ray_hits_range)

        eligible_terrains = torch.logical_and(
            self.terrain.terrain_levels > self.terrain.max_terrain_level * 0.3,
            torch.isin(self.terrain_type_map[self.terrain.terrain_types], self.edge_terrain_ids),
        )
        feet_contacts = torch.max(torch.norm(self.contact_sensor.data.net_forces_w_history[:, :, self.feet_ids], dim=-1), dim=1)[0] > 1.0
        feet_at_edge = torch.sum(eligible_terrains.unsqueeze(-1) * feet_contacts * ray_hits_range, dim=-1)

        # cheat
        cheat = torch.abs(math_utils.wrap_to_pi(self.heading_targets - self.robot.data.heading_w)) > 0.5

        # airborne
        airborne = torch.all(self.contact_sensor.data.current_air_time[:, self.feet_ids] > 0.0, dim=1)

        rewards = {
            "termination": termination * self.cfg.termination_reward_scale * self.step_dt,
            "track_ang_vel_z_exp": yaw_rate_error * self.cfg.yaw_rate_reward_scale * self.step_dt,
            "track_lin_vel_xy_exp": lin_vel_error * self.cfg.lin_vel_reward_scale * self.step_dt,
            "feet_air_time": feet_air_time * self.cfg.feet_air_time_reward_scale * self.step_dt,
            "lin_vel_z_l2": z_vel_error * self.cfg.z_vel_reward_scale * self.step_dt,
            "dof_torques_l2": joint_torques * self.cfg.joint_torque_reward_scale * self.step_dt,
            "dof_acc_l2": joint_accel * self.cfg.joint_accel_reward_scale * self.step_dt,
            "action_rate_l2": action_rate * self.cfg.action_rate_reward_scale * self.step_dt,
            "base_height": height_error * self.cfg.base_height_reward_scale * self.step_dt,
            "flat_orientation": flat_orientation * self.cfg.flat_orientation_reward_scale * self.step_dt,
            "ang_vel_xy_l2": ang_vel_error * self.cfg.ang_vel_reward_scale * self.step_dt,
            "feet_contact_force": feet_contact_forces * self.cfg.feet_contact_force_reward_scale * self.step_dt,
            "feet_slide": feet_slide * self.cfg.feet_slide_reward_scale * self.step_dt,
            "undesired_contact": undesired_contacts * self.cfg.undesired_contact_reward_scale * self.step_dt,
            "joint_pos_limit": joint_pos_limit * self.cfg.joint_pos_limit_reward_scale * self.step_dt,
            "stationary_turn": stationary_turn * self.cfg.stationary_turn_reward_scale * self.step_dt,
            "feet_distance": feet_distance * self.cfg.feet_distance_reward_scale * self.step_dt,
            "feet_stumble": feet_stumbles * self.cfg.feet_stumble_reward_scale * self.step_dt,
            "feet_at_edge": feet_at_edge * self.cfg.feet_at_edge_reward_scale * self.step_dt,
            "cheat": cheat * self.cfg.cheat_reward_scale * self.step_dt,
            "airborne": airborne * self.cfg.airborne_reward_scale * self.step_dt,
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

        if len(env_ids) == self.num_envs:
            # Spread out the resets to avoid spikes in training when many environments reset at a similar time
            self.episode_length_buf[:] = torch.randint_like(self.episode_length_buf, high=int(self.max_episode_length))

            # If we are evaluating, we want all envs to have the same max episode length
            if self.is_eval_mode or self.is_play_mode:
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

    def sample_new_commands(self, env_ids: Sequence[int]):
        # Reset timer
        self.steps_since_resample[env_ids] = 0

        # Sample new commands
        rand = torch.empty(len(env_ids), device=self.device)
        self.commands[env_ids, 0] = rand.uniform_(*self.cfg.commands.lin_vel_x_ranges)
        self.commands[env_ids, 1] = rand.uniform_(*self.cfg.commands.lin_vel_y_ranges)
        self.commands[env_ids, 2] = rand.uniform_(*self.cfg.commands.ang_vel_z_ranges)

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
