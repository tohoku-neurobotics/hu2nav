from __future__ import annotations

import random
import torch
import torchvision.transforms as transforms
from collections.abc import Sequence

from isaaclab.sensors import RayCaster
from isaaclab.utils.warp import raycast_mesh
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
            ]
        })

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

        # Spawn points across each terrain tile, see compute_reset_positions
        self.spawn_points = self.sample_spawn_points() if self.cfg.spawn_across_terrain else None

    def sample_spawn_points(self) -> torch.Tensor:
        """[rows, cols, spawn_points_per_tile, 3] spawn points in the world frame for every terrain tile.

        Points are uniform within +-spawn_xy_range of the tile center. Their height is the highest terrain
        point within spawn_footprint_radius (both feet), so that no foot starts inside a box or a slope.
        """
        mesh = RayCaster.meshes[self.cfg.height_scanner.mesh_prim_paths[0]]
        origins = self.terrain.terrain_origins  # [rows, cols, 3]
        rows, cols = origins.shape[:2]
        k = self.cfg.spawn_points_per_tile
        xy = origins[:, :, None, :2] + torch.empty(rows, cols, k, 2, device=self.device).uniform_(
            -self.cfg.spawn_xy_range, self.cfg.spawn_xy_range
        )
        # footprint: center and a ring of 8 points
        angles = torch.arange(8, device=self.device) * (2.0 * np.pi / 8)
        ring = self.cfg.spawn_footprint_radius * torch.stack([torch.cos(angles), torch.sin(angles)], dim=-1)
        footprint = torch.cat([torch.zeros(1, 2, device=self.device), ring])  # [9, 2]
        starts = torch.zeros(rows, cols, k, len(footprint), 3, device=self.device)
        starts[..., :2] = xy[..., None, :] + footprint
        starts[..., 2] = 100.0
        dirs = torch.zeros_like(starts)
        dirs[..., 2] = -1.0
        hits = raycast_mesh(starts.view(-1, 3), dirs.view(-1, 3), mesh)[0].view(starts.shape)
        heights = hits[..., 2]
        heights = torch.where(torch.isfinite(heights), heights, origins[:, :, None, None, 2].expand_as(heights))
        return torch.cat([xy, heights.max(dim=-1, keepdim=True)[0]], dim=-1)

    def compute_reset_positions(self, env_ids, default_positions, position_offsets):
        if getattr(self, "spawn_points", None) is None:  # also before __init__ has built the table
            return super().compute_reset_positions(env_ids, default_positions, position_offsets)
        # a random precomputed point on the robot's terrain tile, standing height above its highest footprint point
        levels = self.terrain.terrain_levels[env_ids]
        types = self.terrain.terrain_types[env_ids]
        choice = torch.randint(0, self.spawn_points.shape[2], (len(env_ids),), device=self.device)
        positions = self.spawn_points[levels, types, choice].clone()
        positions[:, 2] += default_positions[:, 2] + self.cfg.spawn_clearance
        return positions

    def _setup_scene(self):
        super()._setup_scene()

        self.height_scanner = RayCaster(self.cfg.height_scanner)
        self.scene.sensors["height_scanner"] = self.height_scanner

        # Foot height scanner for calculating underfoot terrain-related rewards
        self.left_foot_height_scanner = RayCaster(self.cfg.left_foot_height_scanner)
        self.right_foot_height_scanner = RayCaster(self.cfg.right_foot_height_scanner)
        self.scene.sensors["left_foot_height_scanner"] = self.left_foot_height_scanner
        self.scene.sensors["right_foot_height_scanner"] = self.right_foot_height_scanner

    def _reset_idx(self, env_ids):
        # Reset and update log
        super()._reset_idx(env_ids)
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
            "feet_stumble": feet_stumbles * self.cfg.feet_stumble_reward_scale * self.step_dt,
            "feet_at_edge": feet_at_edge * self.cfg.feet_at_edge_reward_scale * self.step_dt,
            "cheat": cheat * self.cfg.cheat_reward_scale * self.step_dt,
            "airborne": airborne * self.cfg.airborne_reward_scale * self.step_dt,
        }

        total_reward = super()._get_rewards()
        total_reward += torch.sum(torch.stack(list(rewards.values())), dim=0)

        # Logging
        for key, value in rewards.items():
            self.episode_sums[key] += value.detach()

        return total_reward
