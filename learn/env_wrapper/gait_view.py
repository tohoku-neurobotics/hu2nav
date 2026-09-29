import torch


def gait_view_indices(obs_dim: int, gait_start: int, num_prims: int, prim_ids: list[int] | None) -> torch.Tensor:
    """Column indices that keep an observation's layout but shrink its gait block.

    The gait block is [one-hot over num_prims motion primitives, motionless flag] starting at gait_start.
    prim_ids selects the one-hot columns to keep (the motionless flag is always kept);
    None drops the whole block.
    """
    gait_cols = [] if prim_ids is None else [gait_start + i for i in prim_ids] + [gait_start + num_prims]
    gait_end = gait_start + num_prims + 1
    return torch.tensor(list(range(gait_start)) + gait_cols + list(range(gait_end, obs_dim)), dtype=torch.long)

