import torch
from tensordict import TensorDict


def gait_view_indices(obs_dim: int, gait_start: int, num_prims: int, prim_ids: list[int] | None) -> torch.Tensor:
    """Column indices that keep an observation's layout but shrink its gait block.

    The gait block is [one-hot over num_prims motion primitives, motionless flag] starting at gait_start.
    prim_ids selects the one-hot columns to keep (the motionless flag is always kept);
    None drops the whole block.
    """
    gait_cols = [] if prim_ids is None else [gait_start + i for i in prim_ids] + [gait_start + num_prims]
    gait_end = gait_start + num_prims + 1
    return torch.tensor(list(range(gait_start)) + gait_cols + list(range(gait_end, obs_dim)), dtype=torch.long)


class GaitView:
    """Presents a multi-primitive locomotion env to a policy trained with a subset of its primitives.

    Used to construct and load a frozen student whose observation one-hot covers only its own
    primitives, e.g. the walk student (walkslow_loop) or the rotation student (turn left/right),
    while both run on one env holding all primitives.
    """

    def __init__(self, env, prim_ids: list[int], policy_gait_start: int, critic_gait_start: int):
        self.env = env
        self.num_prims = env.unwrapped.motion_prim.num_motion_prims
        obs = env.get_observations()
        self.indices = {
            "policy": gait_view_indices(obs["policy"].shape[-1], policy_gait_start, self.num_prims, prim_ids).to(env.device),
            "critic": gait_view_indices(obs["critic"].shape[-1], critic_gait_start, self.num_prims, prim_ids).to(env.device),
        }

    def view(self, obs: TensorDict) -> TensorDict:
        return TensorDict(
            {key: obs[key][:, index] for key, index in self.indices.items()}, batch_size=[self.env.num_envs]
        )

    def get_observations(self) -> TensorDict:
        return self.view(self.env.get_observations())

    def __getattr__(self, name):
        # num_envs, num_actions, device, cfg, ... from the wrapped env
        return getattr(self.env, name)
