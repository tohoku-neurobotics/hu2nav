from __future__ import annotations

import random
import torch
import torchvision.transforms as transforms
from collections.abc import Sequence

from isaaclab.sensors import RayCaster
import isaaclab.utils.math as math_utils

import numpy as np
import cv2

from .vaimp_env_cfg import VAIMPEnvCfg, VAIMPDistillEnvCfg
from .aimp_env import AIMPEnv


class VAIMPEnv(AIMPEnv):
    cfg: VAIMPEnvCfg | VAIMPDistillEnvCfg

    def __init__(self, cfg: VAIMPEnvCfg | VAIMPDistillEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        self.cfg = cfg

        # Logging
        self.episode_sums.update({
            key: torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
            for key in [
                "feet_stumble",
                "feet_at_edge",
                "cheat",
                "airborne",
                "feet_swing_height",
                "feet_swing_reference",
                "feet_flat",
            ]
        })
        # training schedule: the configured (initial) values and the iteration they were last set for
        self.schedule_start_iteration = 0
        self.schedule_iteration = None
        self.schedule_initial_commands = (self.cfg.commands.lin_vel_x_ranges, self.cfg.commands.ang_vel_z_ranges)
        self.schedule_initial_curriculum_distance_scale = self.cfg.curriculum_distance_scale
        self.schedule_initial_scales = {k: getattr(self.cfg, k) for k in (self.cfg.schedule_ramp_targets or {})}
        swing_scales = [self.cfg.feet_swing_reference_reward_scale,
                        (self.cfg.schedule_ramp_targets or {}).get("feet_swing_reference_reward_scale", 0.0)]
        if any(scale != 0.0 for scale in swing_scales):
            assert self.motion_prim.feet_clearance is not None, \
                "feet_swing_reference needs references annotated by scripts_loco/add_reference_feet_clearance.py"
        # the foot height scanners are stacked (left, right), as the feet bodies
        assert [self.robot.body_names[i] for i in self.feet_link_ids] == ["left_ankle_roll_link", "right_ankle_roll_link"]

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

    def _setup_scene(self):
        super()._setup_scene()

        self.height_scanner = RayCaster(self.cfg.height_scanner)
        self.scene.sensors["height_scanner"] = self.height_scanner

        # Foot height scanner for calculating underfoot terrain-related rewards
        self.left_foot_height_scanner = RayCaster(self.cfg.left_foot_height_scanner)
        self.right_foot_height_scanner = RayCaster(self.cfg.right_foot_height_scanner)
        self.scene.sensors["left_foot_height_scanner"] = self.left_foot_height_scanner
        self.scene.sensors["right_foot_height_scanner"] = self.right_foot_height_scanner

    def configure_schedule(self, start_iteration: int, steps_per_iteration: int):
        """Training schedule position: the iteration of a resumed run and the environment steps per iteration."""
        self.schedule_start_iteration = start_iteration
        self.cfg.schedule_steps_per_iteration = steps_per_iteration
        self.schedule_iteration = None

    def _apply_schedule(self):
        """Commands, curriculum distance and reward scales for the current PPO iteration (cfg.schedule_*)."""
        if self.cfg.schedule_nav_iteration is None and self.cfg.schedule_ramp_iterations is None:
            return
        iteration = self.schedule_start_iteration + self.common_step_counter // self.cfg.schedule_steps_per_iteration
        if iteration == self.schedule_iteration:
            return
        self.schedule_iteration = iteration
        if self.cfg.schedule_nav_iteration is not None:
            nav = iteration >= self.cfg.schedule_nav_iteration
            lin, ang = self.schedule_initial_commands
            self.cfg.commands.lin_vel_x_ranges = self.cfg.schedule_nav_commands["lin_vel_x_ranges"] if nav else lin
            self.cfg.commands.ang_vel_z_ranges = self.cfg.schedule_nav_commands["ang_vel_z_ranges"] if nav else ang
            self.cfg.curriculum_distance_scale = (self.cfg.schedule_nav_curriculum_distance_scale if nav
                                                  else self.schedule_initial_curriculum_distance_scale)
        if self.cfg.schedule_ramp_iterations is not None:
            start, end = self.cfg.schedule_ramp_iterations
            fraction = min(max((iteration - start) / (end - start), 0.0), 1.0)
            for name, target in self.cfg.schedule_ramp_targets.items():
                initial = self.schedule_initial_scales[name]
                setattr(self.cfg, name, initial + fraction * (target - initial))

    def _reset_idx(self, env_ids):
        # Reset and update log
        super()._reset_idx(env_ids)
        if self.schedule_iteration is not None:
            self.extras["log"]["Schedule/iteration"] = self.schedule_iteration
            self.extras["log"]["Schedule/lin_vel_x_max"] = self.cfg.commands.lin_vel_x_ranges[1]
            self.extras["log"]["Schedule/ang_vel_z_max"] = self.cfg.commands.ang_vel_z_ranges[1]
            for name in self.schedule_initial_scales:
                self.extras["log"][f"Schedule/{name}"] = getattr(self.cfg, name)
        if self.cfg.add_global_pose:
            return self._get_observations, self.extras

    def _get_observations(self):
        observations = super()._get_observations()

        height_data = self.height_scanner.data.pos_w[:, 2].unsqueeze(1) - self.height_scanner.data.ray_hits_w[..., 2] - 0.5
        observations["critic"] = torch.cat([observations["critic"], height_data.clip(-1.0, 1.0)], dim=-1)

        if not self.cfg.distill:  # if it is not teacher-student framework, but perceptive locomotion
            sensory_obs = {"height_scan": height_data}
            if self.cfg.observation_noises.enable:
                self.apply_observation_noises(sensory_obs)
            observations["policy"] = torch.cat([observations["policy"], sensory_obs["height_scan"].clip(-1.0, 1.0)], dim=-1)
        
        return observations

    def _get_rewards(self):
        self._apply_schedule()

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

        # feet swing height: a foot moving horizontally below the target sole height (dragging or a low swing)
        ground = torch.where(invalid_hits, torch.full_like(ray_hits, -torch.inf), ray_hits).max(dim=-1)[0]
        # lowest of the toe and heel contact points, as in the reference clearance (add_reference_feet_clearance.py):
        # with the ankle origin a raised heel would count as a lifted foot
        points = torch.tensor(self.cfg.feet_sole_points, device=self.device)
        feet_quat = self.robot.data.body_quat_w[:, self.feet_link_ids].unsqueeze(2).expand(-1, -1, len(points), -1)
        points_z = math_utils.quat_apply(feet_quat, points.expand(*feet_quat.shape[:-1], 3))[..., 2]
        sole_height = (self.robot.data.body_pos_w[:, self.feet_link_ids, 2] + points_z.min(dim=-1)[0]
                       - self.cfg.feet_sole_radius - ground)
        height_deficit = torch.clip(self.cfg.feet_swing_height_target - sole_height, min=0.0)
        feet_speed = torch.norm(self.robot.data.body_lin_vel_w[:, self.feet_link_ids, :2], dim=-1)
        feet_swing_height = torch.sum(torch.square(height_deficit) * torch.tanh(2.0 * feet_speed), dim=-1)

        # feet swing reference: a foot lower than the reference lifts it at the current phase, for every moving command
        # (also turning in place, where the reference keeps stepping)
        feet_swing_reference = torch.zeros(self.num_envs, device=self.device)
        if self.cfg.feet_swing_reference_reward_scale != 0.0:
            reference_deficit = torch.clip(self.motion_prim.reference_feet_clearance() - sole_height, min=0.0)
            feet_swing_reference = torch.sum(torch.square(reference_deficit), dim=-1)

        # feet flat: a foot in contact tilted (heel or a side raised), squared sine of its tilt from the horizontal
        feet_quat_w = self.robot.data.body_quat_w[:, self.feet_link_ids]
        down = torch.tensor([0.0, 0.0, -1.0], device=self.device).expand(*feet_quat_w.shape[:-1], 3)
        feet_gravity = math_utils.quat_apply_inverse(feet_quat_w, down)
        feet_flat = torch.sum(torch.sum(torch.square(feet_gravity[..., :2]), dim=-1) * feet_contacts, dim=-1)

        # cheat
        cheat = torch.abs(math_utils.wrap_to_pi(self.heading_targets - self.robot.data.heading_w)) > 0.5

        # airborne
        airborne = torch.all(self.contact_sensor.data.current_air_time[:, self.feet_ids] > 0.0, dim=1)

        rewards = {
            "feet_stumble": feet_stumbles * self.cfg.feet_stumble_reward_scale * self.step_dt,
            "feet_at_edge": feet_at_edge * self.cfg.feet_at_edge_reward_scale * self.step_dt,
            "cheat": cheat * self.cfg.cheat_reward_scale * self.step_dt,
            "airborne": airborne * self.cfg.airborne_reward_scale * self.step_dt,
            "feet_swing_height": feet_swing_height * self.cfg.feet_swing_height_reward_scale * self.step_dt,
            "feet_swing_reference": feet_swing_reference * self.cfg.feet_swing_reference_reward_scale * self.step_dt,
            "feet_flat": feet_flat * self.cfg.feet_flat_reward_scale * self.step_dt,
        }

        total_reward = super()._get_rewards()
        total_reward += torch.sum(torch.stack(list(rewards.values())), dim=0)

        # Logging
        for key, value in rewards.items():
            self.episode_sums[key] += value.detach()

        return total_reward
