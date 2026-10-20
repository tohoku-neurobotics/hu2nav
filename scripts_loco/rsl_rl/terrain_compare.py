"""Per-terrain comparison of locomotion policies at fixed terrain difficulty.

Every env is placed on one tile of the training terrain (row = difficulty level, column = sub-terrain type) and runs
one episode with the task's training command distribution, without the terrain curriculum and without pushes. Per
sub-terrain type and level: fall rate, distance from the start, linear (x) and yaw velocity tracking errors. Results
are written to a CSV; --compare prints several CSVs side by side.

usage:
  python scripts_loco/rsl_rl/terrain_compare.py --headless --task VAIMP-v0 \
      --checkpoint logs/rsl_rl/vaimp/2026-09-30_19-33-50_walk/model_10200.pt --out logs/terrain_compare/walk.csv
  python scripts_loco/rsl_rl/terrain_compare.py --headless --task VAIMP-WalkWide-v0 \
      --checkpoint logs/rsl_rl/vaimp_walk_wide/<run>/model_N.pt --out logs/terrain_compare/walk_wide.csv
  python scripts_loco/rsl_rl/terrain_compare.py --compare logs/terrain_compare/walk.csv logs/terrain_compare/walk_wide.csv
"""

import argparse
import csv
import os
import sys
from collections import defaultdict


def compare(paths, fall_limit):
    tables = {}
    for path in paths:
        with open(path) as f:
            tables[os.path.splitext(os.path.basename(path))[0]] = list(csv.DictReader(f))
    labels = list(tables)
    types = list(dict.fromkeys(r["type"] for t in tables.values() for r in t))
    levels = sorted({int(r["level"]) for t in tables.values() for r in t})
    width = max(12, *(len(l) for l in labels))

    def cell(label, terrain, level, key):
        rows = [r for r in tables[label] if (terrain is None or r["type"] == terrain) and int(r["level"]) == level]
        n = sum(int(r["n"]) for r in rows)
        return sum(float(r[key]) * int(r["n"]) for r in rows) / n if n else float("nan")

    for key, name in (("fall_rate", "fall rate"), ("distance", "distance (m)"), ("lin_err", "|vx error| (m/s)"),
                      ("yaw_err", "|wz error| (rad/s)")):
        print(f"\n== {name}")
        print(f"{'terrain':22s} {'level':>5s} " + " ".join(f"{l:>{width}s}" for l in labels))
        for terrain in types + [None]:
            for level in levels:
                values = " ".join(f"{cell(l, terrain, level, key):{width}.3f}" for l in labels)
                print(f"{terrain or 'all':22s} {level:5d} {values}")

    # hardest level each policy handles with a fall rate below fall_limit (and every easier level too)
    print(f"\n== highest level with fall rate < {fall_limit:.0%} on it and all easier levels")
    print(f"{'terrain':22s} " + " ".join(f"{l:>{width}s}" for l in labels))
    for terrain in types + [None]:
        best = []
        for label in labels:
            top = -1
            for level in levels:
                if cell(label, terrain, level, "fall_rate") >= fall_limit:
                    break
                top = level
            best.append(top)
        print(f"{terrain or 'all':22s} " + " ".join(f"{b:{width}d}" for b in best))


if "--compare" in sys.argv:
    p = argparse.ArgumentParser()
    p.add_argument("--compare", nargs="+", required=True)
    p.add_argument("--fall_limit", type=float, default=0.1)
    a = p.parse_args()
    compare(a.compare, a.fall_limit)
    sys.exit(0)


from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip

parser = argparse.ArgumentParser(description="Per-terrain comparison of locomotion policies.")
parser.add_argument("--task", type=str, required=True, help="Training task of the policy, e.g. VAIMP-WalkWide-v0.")
parser.add_argument("--out", type=str, required=True, help="Output CSV.")
parser.add_argument("--num_envs", type=int, default=4000, help="Envs, spread evenly over the terrain tiles.")
parser.add_argument("--turn_in_place_prob", type=float, default=None,
                    help="Override the share of zero forward velocity commands (default: the task's).")
parser.add_argument("--seed", type=int, default=0)
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import importlib.metadata as metadata

import gymnasium as gym
import torch
from rsl_rl.runners import OnPolicyRunner

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
from isaaclab_tasks.utils import parse_env_cfg

import humanoid.tasks  # noqa: F401


def main():
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs)
    agent_cfg = cli_args.parse_rsl_rl_cfg(args_cli.task, args_cli)
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, metadata.version("rsl-rl-lib"))

    env_cfg.seed = args_cli.seed
    env_cfg.enable_curriculum = False
    env_cfg.events.push_robot = None
    env_cfg.events.base_external_force_torque = None
    if args_cli.turn_in_place_prob is not None:
        env_cfg.commands.turn_in_place_envs_prob = args_cli.turn_in_place_prob

    env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    u = env.unwrapped
    device = u.device

    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(args_cli.checkpoint)
    policy = runner.get_inference_policy(device=device)

    # one env per tile, cycling over the levels first, then over the columns
    gen = env_cfg.terrain.terrain_generator
    ids = torch.arange(u.num_envs, device=device)
    levels = ids % gen.num_rows
    cols = (ids // gen.num_rows) % gen.num_cols
    u.terrain.terrain_levels[:] = levels
    u.terrain.terrain_types[:] = cols
    u.terrain.env_origins[:] = u.terrain.terrain_origins[levels, cols]
    obs, _ = env.reset()
    u.episode_length_buf[:] = 0  # a full reset spreads the episode lengths out
    obs = env.get_observations()

    done_once = torch.zeros(u.num_envs, dtype=torch.bool, device=device)
    fell = torch.zeros_like(done_once)
    distance = torch.zeros(u.num_envs, device=device)
    lin_err = torch.zeros(u.num_envs, device=device)
    yaw_err = torch.zeros(u.num_envs, device=device)
    steps = torch.zeros(u.num_envs, device=device)

    while not torch.all(done_once):
        alive = ~done_once
        data = u.robot.data
        distance[alive] = torch.norm(data.root_pos_w[alive, :2] - u.terrain.env_origins[alive, :2], dim=1)
        lin_err += alive * torch.abs(u.commands[:, 0] - data.root_lin_vel_b[:, 0])
        yaw_err += alive * torch.abs(u.commands[:, 2] - data.root_ang_vel_w[:, 2])
        steps += alive
        with torch.inference_mode():
            obs, _, dones, extras = env.step(policy(obs))
        dones = dones.bool()
        fell |= alive & dones & ~extras["time_outs"].bool()
        done_once |= dones

    names = list(gen.sub_terrains)
    types = u.terrain_type_map[cols]
    groups = defaultdict(list)
    for i in range(u.num_envs):
        groups[(names[int(types[i])], int(levels[i]))].append(i)

    os.makedirs(os.path.dirname(os.path.abspath(args_cli.out)), exist_ok=True)
    with open(args_cli.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["type", "level", "n", "fall_rate", "distance", "lin_err", "yaw_err"])
        for (name, level), idx in sorted(groups.items(), key=lambda kv: (names.index(kv[0][0]), kv[0][1])):
            idx = torch.tensor(idx, device=device)
            n = steps[idx].clamp(min=1)
            w.writerow([name, level, len(idx), f"{fell[idx].float().mean():.4f}", f"{distance[idx].mean():.3f}",
                        f"{(lin_err[idx] / n).mean():.4f}", f"{(yaw_err[idx] / n).mean():.4f}"])
    print(f"[INFO] wrote {args_cli.out}: overall fall rate {fell.float().mean():.3f}")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
