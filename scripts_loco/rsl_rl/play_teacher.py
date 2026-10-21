"""Play a locomotion teacher (privileged height scan, rsl-rl OnPolicyRunner checkpoint) in Isaac Sim with a scripted
command sequence, optionally recording a video that follows robot 0.

The commands (vx, wz) are set on every robot every N_LOCO = 10 policy steps (5 Hz), as from the navigation policy,
and repeat the play_gaits.py script: stand, walk, walk and turn, turn in place both ways, faster, stop.

Run from the repo root, e.g.
  python scripts_loco/rsl_rl/play_teacher.py --headless --video --terrain rough \
      --checkpoint logs/rsl_rl/vaimp_walk_wide/<run>/model_14999.pt
"""

import argparse
import os
import sys

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip

parser = argparse.ArgumentParser(description="Play a locomotion teacher with scripted commands.")
parser.add_argument("--task", type=str, default="VAIMP-WalkWide-Play-v0", help="Play task of the teacher.")
parser.add_argument("--terrain", type=str, default="rough",
                    help="rough (training terrains), flat, or one training sub-terrain, e.g. boxes, hf_pyramid_slope.")
parser.add_argument("--difficulty", type=float, nargs=2, default=None,
                    help="Difficulty range of the terrain tiles (default: the task's).")
parser.add_argument("--num_envs", type=int, default=9, help="Number of robots.")
parser.add_argument("--seed", type=int, default=1, help="Seed used for the environment.")
parser.add_argument("--max_time", type=float, default=None, help="Stop after this many simulated seconds.")
parser.add_argument("--video", action="store_true", default=False, help="Record a video of robot 0.")
parser.add_argument("--video_length", type=int, default=1400, help="Length of the recorded video (in policy steps).")
parser.add_argument("--name", type=str, default=None, help="Output folder name (default: <terrain>).")
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
if args_cli.video:
    args_cli.enable_cameras = True
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import copy
import importlib.metadata as metadata

import gymnasium as gym
import torch
from rsl_rl.runners import OnPolicyRunner

import isaaclab.terrains as terrain_gen
from isaaclab.envs import DirectRLEnvCfg, ViewerCfg
from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg, RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils.hydra import hydra_task_config

import humanoid.tasks  # noqa: F401

N_LOCO = 10  # policy steps per command update, as per navigation step

# (seconds, vx, wz), as in play_gaits.py
SCRIPT = [
    (2.0, 0.0, 0.0),
    (4.0, 0.5, 0.0),
    (4.0, 0.5, 0.5),
    (4.0, 0.0, 0.6),
    (4.0, 0.0, -0.6),
    (4.0, 1.0, 0.0),
    (4.0, 0.3, -0.5),
    (2.0, 0.0, 0.0),
]


def script_commands(t):
    t = t % sum(d for d, _, _ in SCRIPT)
    for duration, vx, wz in SCRIPT:
        if t < duration:
            return vx, wz
        t -= duration
    return 0.0, 0.0


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg: DirectRLEnvCfg, agent_cfg: RslRlBaseRunnerCfg):
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, metadata.version("rsl-rl-lib"))
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = args_cli.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device
    device = env_cfg.sim.device

    # commands come from the script only
    env_cfg.sample_commands = False
    env_cfg.events.resample_commands = None
    env_cfg.episode_length_s = 60.0  # longer than the video, no timeouts

    # render every policy step and follow robot 0
    env_cfg.sim.render_interval = env_cfg.decimation
    env_cfg.viewer = ViewerCfg(eye=(2.5, 2.5, 1.5), lookat=(0.0, 0.0, 0.0), origin_type="asset_root",
                               env_index=0, asset_name="robot")
    env_cfg.terrain.terrain_generator = copy.deepcopy(env_cfg.terrain.terrain_generator)
    gen = env_cfg.terrain.terrain_generator
    if args_cli.terrain == "flat":
        gen.sub_terrains = {"flat": terrain_gen.MeshPlaneTerrainCfg(proportion=1.0)}
    elif args_cli.terrain != "rough":
        gen.sub_terrains = {args_cli.terrain: gen.sub_terrains[args_cli.terrain]}
        gen.sub_terrains[args_cli.terrain].proportion = 1.0
    if args_cli.difficulty is not None:
        gen.difficulty_range = tuple(args_cli.difficulty)

    log_dir = os.path.abspath(os.path.join("logs", "loco", "play_teacher", args_cli.name or args_cli.terrain))
    env_cfg.log_dir = log_dir
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos"),
            "step_trigger": lambda step: step == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print(f"[INFO] Recording a video to {video_kwargs['video_folder']}")
        env = gym.wrappers.RecordVideo(env, **video_kwargs)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    u = env.unwrapped

    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(args_cli.checkpoint)
    policy = runner.get_inference_policy(device=device)
    print(f"[INFO] Loaded teacher {args_cli.checkpoint}")

    robot = u.robot
    dt = u.step_dt
    prim = torch.zeros(u.num_envs, dtype=torch.long, device=device)
    obs = env.get_observations()
    step, n_falls = 0, 0
    while simulation_app.is_running():
        t = step * dt
        with torch.inference_mode():
            if step % N_LOCO == 0:
                vx, wz = script_commands(t)
                u.set_commands(torch.tensor([[vx, 0.0, wz]], device=device).repeat(u.num_envs, 1), prim)
                obs = env.get_observations()
            obs, _, dones, extras = env.step(policy(obs))
        n_falls += int((dones.bool() & ~extras["time_outs"].bool()).sum().item())
        if step % int(round(1.0 / dt)) == 0:  # status of robot 0 once per second
            print(f"[t={t:6.1f}s] command vx={vx:4.2f} wz={wz:+5.2f} | robot 0 measured "
                  f"vx={robot.data.root_lin_vel_b[0, 0].item():+5.2f} wz={robot.data.root_ang_vel_b[0, 2].item():+5.2f} | "
                  f"falls (all robots) {n_falls}", flush=True)
        step += 1
        if args_cli.video and step >= args_cli.video_length:
            break
        if args_cli.max_time is not None and step * dt >= args_cli.max_time:
            break
    print(f"[INFO] {step} steps, falls (all robots) {n_falls}", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
