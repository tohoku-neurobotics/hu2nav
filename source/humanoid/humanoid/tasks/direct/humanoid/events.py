from __future__ import annotations
from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg
import isaaclab.utils.math as math_utils

if TYPE_CHECKING:
    from .g1_env import G1Env
    from .vaimp_env import VAIMPEnv


def resample_velocity_commands(
    env: G1Env,
    env_ids: torch.Tensor,
    sample_cooldown_s: float = 1.5
):
    # Do not resample envs in quick succession
    valid_mask = env.steps_since_resample[env_ids] > int(sample_cooldown_s / env.step_dt)
    valid_env_ids = env_ids[valid_mask]

    if len(valid_env_ids) > 0:
        env.sample_new_commands(valid_env_ids)

def randomize_rigid_body_com(
    env: G1Env,
    env_ids: torch.Tensor | None,
    com_range: dict[str, tuple[float, float]],
    asset_cfg: SceneEntityCfg,
):
    """Randomize the center of mass (CoM) of rigid bodies by adding a random value sampled from the given ranges.

    .. note::
        This function uses CPU tensors to assign the CoM. It is recommended to use this function
        only during the initialization of the environment.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    
    # Resolve env ids
    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device="cpu")
    else:
        env_ids = env_ids.cpu()

    # Resolve body indices
    if asset_cfg.body_ids == slice(None):
        body_ids = torch.arange(asset.num_bodies, dtype=torch.int, device="cpu")
    else:
        body_ids = torch.tensor(asset_cfg.body_ids, dtype=torch.int, device="cpu")

    # Sample random COM values
    range_list = [com_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z"]]
    ranges = torch.tensor(range_list, device="cpu")
    rand_samples = math_utils.sample_uniform(ranges[:, 0], ranges[:, 1], (len(env_ids), 3), device="cpu").unsqueeze(1)

    # Get the current COM of the bodies (num_assets, num_bodies)
    coms = asset.root_physx_view.get_coms().clone()

    # Randomize the COM in range
    coms[env_ids[:, None], body_ids, :3] += rand_samples

    # Set the new COMs
    asset.root_physx_view.set_coms(coms, env_ids)

