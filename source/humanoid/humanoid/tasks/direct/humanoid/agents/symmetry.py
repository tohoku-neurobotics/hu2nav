from __future__ import annotations

import torch


def flip_joint_tensor(orig: torch.Tensor, flipped: torch.Tensor, offset: int = 0) -> torch.Tensor:
    # Pairs of indices to swap (left/right pairs)
    swap_pairs = [
        (0 + offset, 1 + offset),  # hip_pitch
        (3 + offset, 4 + offset),  # hip_roll
        (5 + offset, 6 + offset),  # shoulder_pitch
        (7 + offset, 8 + offset),  # hip_yaw
        (9 + offset, 10 + offset),  # shoulder_roll
        (11 + offset, 12 + offset),  # knee
        (13 + offset, 14 + offset),  # shoulder_yaw
        (15 + offset, 16 + offset),  # ankle_pitch
        (17 + offset, 18 + offset),  # elbow
        (19 + offset, 20 + offset),  # ankle_roll
        (21 + offset, 22 + offset),  # wrist_roll
    ]
    
    # Indices that need to be inverted (yaw/roll joints)
    invert_indices = [
        2 + offset,  # waist_yaw
        3 + offset,  # left_hip_roll
        4 + offset,  # right_hip_roll
        7 + offset,  # left_hip_yaw
        8 + offset,  # right_hip_yaw
        9 + offset,  # left_shoulder_roll
        10 + offset,  # right_shoulder_roll
        13 + offset,  # left_shoulder_yaw
        14 + offset,  # right_shoulder_yaw
        19 + offset,  # left_ankle_roll
        20 + offset,  # right_ankle_roll
        21 + offset,  # left_wrist_roll
        22 + offset,  # right_wrist_roll
    ]

    # First copy non-swapped, non-inverted values
    non_swap_indices = [i for i in range(orig.shape[-1]) if i not in [idx for pair in swap_pairs for idx in pair]]
    flipped[..., non_swap_indices] = orig[..., non_swap_indices]

    # Swap left/right pairs
    for left_idx, right_idx in swap_pairs:
        flipped[..., left_idx] = orig[..., right_idx]
        flipped[..., right_idx] = orig[..., left_idx]
    
    # Invert yaw/roll joints
    flipped[..., invert_indices] = -flipped[..., invert_indices]

def mirror_observation_policy(obs: torch.Tensor, num_motion_prims: int = 13):
    if obs is None:
        return obs

    obs = obs.clone()
    flipped_obs = obs.clone()

    # Flip base angular velocity (roll and yaw)
    flipped_obs[..., 0:3] = obs[..., 0:3] * torch.tensor([-1, 1, -1], device=obs.device)

    # Flip projected gravity (y)
    flipped_obs[..., 3:6] = obs[..., 3:6] * torch.tensor([1, -1, 1], device=obs.device)

    # Flip joint position and velocity
    flip_joint_tensor(obs, flipped_obs, 6)
    flip_joint_tensor(obs, flipped_obs, 29)

    # Flip velocity commands (y and yaw)
    flipped_obs[..., 52:55] = obs[..., 52:55] * torch.tensor([1, -1, -1], device=obs.device)

    # Flip joint offsets of previous action
    flip_joint_tensor(obs, flipped_obs, 55 + num_motion_prims + 1 + 1)

    # Flip motion primitive deviation
    flip_joint_tensor(obs, flipped_obs, 55 + num_motion_prims + 1 + 1 + 23)

    return torch.vstack((obs, flipped_obs))

def mirror_observation_critic(obs: torch.Tensor, num_motion_prims: int = 13):
    if obs is None:
        return obs

    obs = obs.clone()
    flipped_obs = obs.clone()

    # Flip base linear velocity (y)
    flipped_obs[..., 0:3] = obs[..., 0:3] * torch.tensor([1, -1, 1], device=obs.device)

    # Flip base angular velocity (roll and yaw)
    flipped_obs[..., 3:6] = obs[..., 3:6] * torch.tensor([-1, 1, -1], device=obs.device)

    # Flip projected gravity (y)
    flipped_obs[..., 6:9] = obs[..., 6:9] * torch.tensor([1, -1, 1], device=obs.device)

    # Flip joint position and velocity
    flip_joint_tensor(obs, flipped_obs, 9)
    flip_joint_tensor(obs, flipped_obs, 32)

    # Flip velocity commands (y and yaw)
    flipped_obs[..., 55:58] = obs[..., 55:58] * torch.tensor([1, -1, -1], device=obs.device)

    # Flip joint offsets of previous action
    flip_joint_tensor(obs, flipped_obs, 58 + num_motion_prims + 1 + 1)

    # Flip motion primitive deviation
    flip_joint_tensor(obs, flipped_obs, 58 + num_motion_prims + 1 + 1 + 23)

    return torch.vstack((obs, flipped_obs))

def mirror_actions(actions):
    if actions is None:
        return None

    actions = actions.clone()
    flip_actions = actions.clone()
    flip_joint_tensor(actions, flip_actions, 1)

    return torch.vstack((actions, flip_actions))

def data_augmentation_func(env, obs, actions, obs_type):
    if obs_type == "policy":
        obs_batch = mirror_observation_policy(obs, len(env.cfg.motion_prim_cfg.motion_data_filenames))
    elif obs_type == "critic":
        obs_batch = mirror_observation_critic(obs, len(env.cfg.motion_prim_cfg.motion_data_filenames))
    else:
        raise ValueError(f"Invalid observation type: {obs_type}")

    mean_actions_batch = mirror_actions(actions)
    return obs_batch, mean_actions_batch
