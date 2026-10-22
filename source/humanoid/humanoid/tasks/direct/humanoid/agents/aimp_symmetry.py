"""Left/right mirror symmetry of the AIMP / VAIMP teacher (PPO, MLP) for rsl-rl symmetry augmentation and mirror loss.

Observation layout (aimp_env.py / vaimp_env.py, the same for "policy" and "critic"; the policy drops the base linear
velocity unless use_base_lin_vel_obs):
  base lin vel 3 | base ang vel 3 | projected gravity 3 | joint pos 23 | joint vel 23 | commands (vx, vy, wz, one-hot
  motion prims, motionless flag) | actions (frequency, 23 joint offsets) | motion prim deviation 23 |
  sin, cos of the motion prim phase | motion prim frequency | height scan (VAIMP)
Actions: frequency, 23 joint offsets from the motion prim.

Mirroring about the sagittal (x-z) plane: y components of linear quantities and x, z components of angular ones change
sign; left and right joints swap and roll and yaw joints change sign; the height scan rays swap y -> -y. The mirrored
state of a reference with left/right symmetric half cycles (ref(phase + 0.5) = mirror(ref(phase)), true of
resampled_walkslow_loop_wide.npz) is the same state half a cycle later, so the phase moves by 0.5 (the observation
encodes the phase in [0, 1) as sin and cos of it in radians); the deviation from the reference then simply mirrors.
Motionless envs (phase held at 0, symmetric standing pose) keep their phase. The motion prim one-hot is unchanged, which
assumes every reference is left/right symmetric by itself (not the turn left / turn right pair of the rotation task).
"""

from __future__ import annotations

import torch

_CACHE = {}


def _mirror_maps(env):
    """Joint permutation and signs, height scan ray permutation and observation offsets, built once per env."""
    u = env.unwrapped
    key = id(u)
    if key in _CACHE:
        return _CACHE[key]
    names = [u.robot.joint_names[i] for i in u.actuated_joint_ids]
    perm, sign = [], []
    for n in names:
        m = n.replace("left_", "@").replace("right_", "left_").replace("@", "right_")
        perm.append(names.index(m))
        sign.append(-1.0 if ("roll" in n or "yaw" in n) else 1.0)
    dev = u.device
    perm = torch.tensor(perm, device=dev)
    sign = torch.tensor(sign, device=dev)

    ray_perm = None
    if hasattr(u, "height_scanner"):
        starts = u.height_scanner.ray_starts[0, :, :2]  # [rays, (x, y)] in the sensor frame
        mirrored = starts * torch.tensor([1.0, -1.0], device=dev)
        dist = torch.norm(mirrored[:, None, :] - starts[None, :, :], dim=-1)
        ray_perm = torch.argmin(dist, dim=1)
        assert torch.all(dist.min(dim=1).values < 1e-3), "height scan grid is not symmetric about y = 0"

    num_prims = u.motion_prim.num_motion_prims
    _CACHE[key] = dict(perm=perm, sign=sign, ray_perm=ray_perm, num_prims=num_prims,
                       use_lin_vel=u.cfg.use_base_lin_vel_obs, distill=getattr(u.cfg, "distill", False))
    return _CACHE[key]


def _mirror_joints(x, maps):
    return x[..., maps["perm"]] * maps["sign"]


def mirror_obs(obs: torch.Tensor, maps: dict, has_lin_vel: bool, has_height: bool) -> torch.Tensor:
    out = obs.clone()
    i = 0
    if has_lin_vel:
        out[..., i + 1] = -obs[..., i + 1]
        i += 3
    out[..., i] = -obs[..., i]  # base ang vel x, z
    out[..., i + 2] = -obs[..., i + 2]
    i += 3
    out[..., i + 1] = -obs[..., i + 1]  # projected gravity y
    i += 3
    for _ in range(2):  # joint pos, joint vel
        out[..., i:i + 23] = _mirror_joints(obs[..., i:i + 23], maps)
        i += 23
    out[..., i + 1] = -obs[..., i + 1]  # commands vy, wz
    out[..., i + 2] = -obs[..., i + 2]
    motionless = obs[..., i + 3 + maps["num_prims"]] != 0.0
    i += 3 + maps["num_prims"] + 1
    i += 1  # previous frequency action
    out[..., i:i + 23] = _mirror_joints(obs[..., i:i + 23], maps)  # previous joint offset actions
    i += 23
    out[..., i:i + 23] = _mirror_joints(obs[..., i:i + 23], maps)  # motion prim deviation
    i += 23
    phase = torch.atan2(obs[..., i], obs[..., i + 1])  # in [0, 1)
    shifted = torch.where(motionless, phase, torch.remainder(phase + 0.5, 1.0))
    out[..., i] = torch.sin(shifted)
    out[..., i + 1] = torch.cos(shifted)
    i += 2
    i += 1  # frequency
    if has_height:
        n = maps["ray_perm"].numel()
        out[..., i:i + n] = obs[..., i:i + n][..., maps["ray_perm"]]
        i += n
    assert i == obs.shape[-1], f"observation layout mismatch: parsed {i} of {obs.shape[-1]}"
    return out


def mirror_actions(actions: torch.Tensor, maps: dict) -> torch.Tensor:
    out = actions.clone()
    out[..., 1:] = _mirror_joints(actions[..., 1:], maps)
    return out


def data_augmentation_func(env, obs=None, actions=None):
    """rsl-rl (>= 5) symmetry hook: returns the batch followed by its mirror image."""
    maps = _mirror_maps(env)
    obs_aug, actions_aug = None, None
    if obs is not None:
        mirrored = obs.clone()
        has_height = maps["ray_perm"] is not None
        mirrored["policy"] = mirror_obs(obs["policy"], maps, maps["use_lin_vel"], has_height and not maps["distill"])
        mirrored["critic"] = mirror_obs(obs["critic"], maps, True, has_height)
        obs_aug = torch.cat([obs, mirrored], dim=0)
    if actions is not None:
        actions_aug = torch.cat([actions, mirror_actions(actions, maps)], dim=0)
    return obs_aug, actions_aug
