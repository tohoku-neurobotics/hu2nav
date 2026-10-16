"""Visualize the frozen locomotion students in Isaac Sim, driven by the keyboard or a scripted command sequence.

Same setup as the deployed navigation stack (play_lidar.py), without the navigation policy:
  --gait walk_rotation  walk student, rotation (turn-in-place) student below 0.1 m/s   (VAIMP-Nav-Rotation-Distill-v0)
  --gait walk           walk student alone, also for turning in place                 (VAIMP-Nav-Rotation-Distill-v0)
  --gait run            run student alone                                            (VAIMP-Nav-Run-Distill-v0)
Commands (vx, wz) go to every robot and are applied every N_LOCO = 10 locomotion steps (5 Hz), as from the
navigation policy. The camera follows robot 0.

Keyboard (click the viewport first):
  UP / DOWN     forward speed +- 0.1 m/s   (0 ... 1.0)
  LEFT / RIGHT  yaw rate +- 0.1 rad/s      (-1.0 ... 1.0, positive turns left)
  SPACE         stop (both zero)
  N             next robot for the camera

Run from the repo root, e.g.
  python scripts_loco/rsl_rl/play_gaits.py --gait walk_rotation
  python scripts_loco/rsl_rl/play_gaits.py --gait run --control script --terrain flat
  python scripts_loco/rsl_rl/play_gaits.py --gait walk_rotation --control script --headless --video
"""

import argparse
import os
import sys

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip

GAIT_TASKS = {
    "walk_rotation": "VAIMP-Nav-Rotation-Distill-v0",
    "walk": "VAIMP-Nav-Rotation-Distill-v0",
    "run": "VAIMP-Nav-Run-Distill-v0",
}

parser = argparse.ArgumentParser(description="Visualize the walk, rotation and run locomotion students.")
parser.add_argument("--gait", choices=list(GAIT_TASKS), default="walk_rotation", help="Locomotion students to play.")
parser.add_argument("--control", choices=["keyboard", "script"], default="keyboard",
                    help="keyboard: drive with the arrow keys; script: repeat a fixed command sequence.")
parser.add_argument("--terrain", choices=["rough", "flat"], default="rough", help="Training terrains or a flat floor.")
parser.add_argument("--num_envs", type=int, default=9, help="Number of robots.")
parser.add_argument("--seed", type=int, default=1, help="Seed used for the environment.")
parser.add_argument("--walk_checkpoint", type=str, default="./logs/rsl_rl/vaimp_distill/2026-10-01_15-25-58_walk/model_14999.pt")
parser.add_argument("--rotation_checkpoint", type=str,
                    default="./logs/rsl_rl/vaimp_rotation_distill/2026-10-02_21-57-36_rotation_student_flat/model_14999.pt")
parser.add_argument("--run_checkpoint", type=str, default="./logs/rsl_rl/vaimp_distill/2026-10-01_15-28-35_run/model_14999.pt")
parser.add_argument("--real-time", action="store_true", default=True, help="Run in real time if possible (default).")
parser.add_argument("--fast", dest="real_time", action="store_false", help="Run as fast as possible.")
parser.add_argument("--max_time", type=float, default=None, help="Stop after this many simulated seconds.")
parser.add_argument("--video", action="store_true", default=False, help="Record a video of robot 0.")
parser.add_argument("--video_length", type=int, default=1500, help="Length of the recorded video (in policy steps).")
# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
args_cli.task = GAIT_TASKS[args_cli.gait]
if args_cli.video:
    args_cli.enable_cameras = True
if args_cli.control == "keyboard" and args_cli.headless:
    sys.exit("[ERROR] --control keyboard needs the GUI: drop --headless or use --control script.")

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import copy
import importlib.metadata as metadata
import time
import weakref

import gymnasium as gym
import torch

import isaaclab.terrains as terrain_gen
from isaaclab.envs import DirectRLEnvCfg, ViewerCfg
from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg, handle_deprecated_rsl_rl_cfg

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils.hydra import hydra_task_config

import humanoid.tasks  # noqa: F401

# repo root for learn/
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))
from learn.env_wrapper import LocoEnvWrapper  # noqa: E402
from learn.walk_rotation import ROTATION_LINEAR_VEL_THRESHOLD, WalkRotationLocomotion  # noqa: E402

N_LOCO = 10  # locomotion steps per command update, as per navigation step
VX_RANGE = (0.0, 1.0)  # forward speed range the students were trained on
WZ_RANGE = (-1.0, 1.0)
STEP_VX, STEP_WZ = 0.1, 0.1

# (seconds, vx, wz): stand, walk, walk and turn, turn in place both ways, faster, stop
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


class KeyboardCommands:
    """Sticky (vx, wz) commands changed by key presses."""

    def __init__(self):
        import carb
        import omni

        self.vx, self.wz = 0.0, 0.0
        self.camera_env_step = 0
        self._carb = carb
        self._input = carb.input.acquire_input_interface()
        self._keyboard = omni.appwindow.get_default_app_window().get_keyboard()
        self._sub = self._input.subscribe_to_keyboard_events(
            self._keyboard, lambda event, *args, obj=weakref.proxy(self): obj._on_key(event)
        )

    def _on_key(self, event):
        if event.type != self._carb.input.KeyboardEventType.KEY_PRESS:
            return True
        key = event.input.name
        if key == "UP":
            self.vx += STEP_VX
        elif key == "DOWN":
            self.vx -= STEP_VX
        elif key == "LEFT":
            self.wz += STEP_WZ
        elif key == "RIGHT":
            self.wz -= STEP_WZ
        elif key == "SPACE":
            self.vx, self.wz = 0.0, 0.0
        elif key == "N":
            self.camera_env_step += 1
        self.vx = round(min(max(self.vx, VX_RANGE[0]), VX_RANGE[1]), 2)
        self.wz = round(min(max(self.wz, WZ_RANGE[0]), WZ_RANGE[1]), 2)
        return True

    def __call__(self, t):
        return self.vx, self.wz

    def close(self):
        self._input.unsubscribe_to_keyboard_events(self._keyboard, self._sub)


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

    # render every policy step and follow robot 0
    env_cfg.sim.render_interval = env_cfg.decimation
    env_cfg.viewer = ViewerCfg(eye=(2.5, 2.5, 1.5), lookat=(0.0, 0.0, 0.0), origin_type="asset_root",
                               env_index=0, asset_name="robot")
    # a small terrain grid (the robots spawn on random tiles), or one flat tile type
    env_cfg.terrain.terrain_generator = copy.deepcopy(env_cfg.terrain.terrain_generator)
    env_cfg.terrain.terrain_generator.num_rows = 5
    env_cfg.terrain.terrain_generator.num_cols = 5
    if args_cli.terrain == "flat":
        env_cfg.terrain.terrain_generator.sub_terrains = {"flat": terrain_gen.MeshPlaneTerrainCfg(proportion=1.0)}

    log_dir = os.path.abspath(os.path.join("logs", "loco", "play_gaits", args_cli.gait))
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
    env = LocoEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    if args_cli.gait == "run":
        main_checkpoint, rotation_checkpoint = args_cli.run_checkpoint, None
    elif args_cli.gait == "walk":
        main_checkpoint, rotation_checkpoint = args_cli.walk_checkpoint, None
    else:
        main_checkpoint, rotation_checkpoint = args_cli.walk_checkpoint, args_cli.rotation_checkpoint
    loco = WalkRotationLocomotion(env, env_cfg, agent_cfg, main_checkpoint, rotation_checkpoint, device)

    commands = KeyboardCommands() if args_cli.control == "keyboard" else script_commands
    if args_cli.control == "keyboard":
        print("[INFO] Keyboard: UP/DOWN speed, LEFT/RIGHT yaw rate, SPACE stop, N next robot (click the viewport first)")
    robot = env.unwrapped.robot
    viewport = getattr(env.unwrapped, "viewport_camera_controller", None)
    dt = env.unwrapped.step_dt

    obs = loco.reset()
    step, camera_env, n_resets = 0, 0, 0
    while simulation_app.is_running():
        start = time.time()
        t = step * dt
        with torch.inference_mode():
            if step % N_LOCO == 0:
                vx, wz = commands(t)
                obs = loco.command(torch.tensor([[vx, 0.0, wz]], device=device).repeat(env.num_envs, 1))
            obs, _, terminated, truncated, _ = env.step(loco.act(obs).to(device))
            dones = terminated | truncated
            # a fallen robot restarts standing until the next command
            obs = loco.handle_dones(dones, dones, obs)

        if args_cli.control == "keyboard" and viewport is not None and commands.camera_env_step % env.num_envs != camera_env:
            camera_env = commands.camera_env_step % env.num_envs
            viewport.set_view_env_index(camera_env)
        n_resets += int(dones.sum().item())
        if step % int(round(1.0 / dt)) == 0:  # status of the followed robot once per second
            gait = args_cli.gait if args_cli.gait != "walk_rotation" else ("rotation" if loco.use_rotation[camera_env] else "walk")
            print(f"[t={t:6.1f}s] robot {camera_env}: command vx={vx:4.2f} wz={wz:+5.2f} | student {gait:8s} | "
                  f"measured vx={robot.data.root_lin_vel_b[camera_env, 0].item():+5.2f} "
                  f"wz={robot.data.root_ang_vel_b[camera_env, 2].item():+5.2f} | episode resets (falls, timeouts) {n_resets}")

        step += 1
        if args_cli.video and step >= args_cli.video_length:
            break
        if args_cli.max_time is not None and step * dt >= args_cli.max_time:
            break
        sleep = dt - (time.time() - start)
        if args_cli.real_time and sleep > 0:
            time.sleep(sleep)

    if args_cli.control == "keyboard":
        commands.close()
    env.close()


if __name__ == "__main__":
    print(f"[INFO] Gait '{args_cli.gait}' (rotation student below {ROTATION_LINEAR_VEL_THRESHOLD} m/s for walk_rotation),"
          f" task {args_cli.task}")
    main()
    simulation_app.close()
