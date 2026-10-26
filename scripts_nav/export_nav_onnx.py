"""Export a hierarchical LiDAR navigation policy (policy/actor_critic_lidar.py, trained by train_lidar.py) to one ONNX file.

The ONNX model is the deterministic policy (act_inference): inputs
    humanoid    [B, H]          locomotion student observation without the gait block + its LSTM hidden state h (256)
    lidar       [B, 1, 6, 1800] 6 stacked LiDAR scans in metres (newest first)
    goal_action [B, 4]          goal distance / 10, goal angle / pi, last v / v_max, last omega / omega_max
output
    command     [B, 2]          v = v_max * sigmoid(a0), omega = omega_max * tanh(a1)
v_max and omega_max are those the policy was trained with (policy/actor_critic_lidar.py at the time; the run policy
used 0.5 m/s and 1.0 rad/s). The check compares onnxruntime against the PyTorch policy on random inputs.

Usage:
    python scripts_nav/export_nav_onnx.py model_4480.pt nav_policy.onnx --v_max 0.5 --omega_max 1.0
"""
import argparse

import numpy as np
import onnxruntime as ort
import torch

from policy.actor_critic_lidar import ActorCritic

LIDAR_SHAPE = (1, 6, 1800)


class NavPolicy(torch.nn.Module):
    def __init__(self, ac, v_max, omega_max):
        super().__init__()
        self.ac, self.v_max, self.omega_max = ac, v_max, omega_max

    def forward(self, humanoid, lidar, goal_action):
        state = torch.cat((self.ac.encoder_humanoid(humanoid), self.ac.encoder_lidar(lidar), goal_action), dim=-1)
        raw = self.ac.actor(state)
        return torch.stack([self.v_max * torch.sigmoid(raw[..., 0]), self.omega_max * torch.tanh(raw[..., 1])], dim=-1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("onnx")
    parser.add_argument("--v_max", type=float, required=True)
    parser.add_argument("--omega_max", type=float, required=True)
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    humanoid_dim = ckpt["encoder_humanoid_state_dict"]["0.weight"].shape[1]
    goal_dim = ckpt["actor_state_dict"]["0.weight"].shape[1] - 128
    ac = ActorCritic((humanoid_dim,), LIDAR_SHAPE, goal_dim, 2)
    ac.encoder_humanoid.load_state_dict(ckpt["encoder_humanoid_state_dict"])
    ac.encoder_lidar.load_state_dict(ckpt["encoder_lidar_state_dict"])
    ac.actor.load_state_dict(ckpt["actor_state_dict"])
    ac.eval()
    policy = NavPolicy(ac, args.v_max, args.omega_max).eval()

    dummy = (torch.zeros(1, humanoid_dim), torch.zeros(1, *LIDAR_SHAPE), torch.zeros(1, goal_dim))
    torch.onnx.export(policy, dummy, args.onnx, export_params=True, opset_version=17, dynamo=False,
                      input_names=["humanoid", "lidar", "goal_action"], output_names=["command"],
                      dynamic_axes={n: {0: "batch"} for n in ["humanoid", "lidar", "goal_action", "command"]})

    # check against PyTorch on random inputs in the training ranges
    g = torch.Generator().manual_seed(0)
    n = 256
    humanoid = torch.randn(n, humanoid_dim, generator=g)
    lidar = 0.27 + (6.0 - 0.27) * torch.rand(n, *LIDAR_SHAPE, generator=g)
    goal = torch.rand(n, goal_dim, generator=g) * 2 - 1
    with torch.no_grad():
        ref = policy(humanoid, lidar, goal).numpy()
        ref_ac = ac.scale_action(ac.actor(torch.cat((ac.encoder_humanoid(humanoid), ac.encoder_lidar(lidar), goal), -1))).numpy()
    sess = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
    out = sess.run(None, {"humanoid": humanoid.numpy(), "lidar": lidar.numpy(), "goal_action": goal.numpy()})[0]
    print(f"humanoid {humanoid_dim}, lidar {LIDAR_SHAPE}, goal_action {goal_dim}; v_max {args.v_max}, omega_max {args.omega_max}")
    print(f"max |onnx - torch| = {np.abs(out - ref).max():.2e}")
    print(f"command ranges on random inputs: v {out[:, 0].min():.3f}..{out[:, 0].max():.3f}, "
          f"omega {out[:, 1].min():.3f}..{out[:, 1].max():.3f}")
    # policy/actor_critic_lidar.py's current scale_action, for reference (it may differ from the trained limits)
    print(f"max |onnx - current actor_critic_lidar.scale_action| = {np.abs(out - ref_ac).max():.2e}")


if __name__ == "__main__":
    main()
