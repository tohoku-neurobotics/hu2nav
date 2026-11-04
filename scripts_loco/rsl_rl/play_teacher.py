"""Play a locomotion teacher (privileged height scan, rsl-rl OnPolicyRunner checkpoint) or, with --student, a student
(distillation checkpoint) in Isaac Sim with a scripted command sequence, optionally recording a video that follows
robot 0.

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
parser.add_argument("--task", type=str, default=None,
                    help="Play task (default: VAIMP-WalkBlend-Play-v0, with --student VAIMP-WalkBlend-Distill-Play-v0).")
parser.add_argument("--student", action="store_true", default=False,
                    help="The checkpoint is a student (rsl-rl DistillationRunner, recurrent).")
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
parser.add_argument("--dump_contacts", type=str, default=None,
                    help="Save per-step foot contact, sole height, foot pitch and commands of all robots to this .npz.")
parser.add_argument("--script", type=str, default="gaits",
                    choices=["gaits", "turn", "walkturn", "nav", "turn_full", "nav_full", "yaw_stress"],
                    help="Command sequence: gaits (as play_gaits.py), turn (turning in place at several yaw rates, "
                         "walk <-> turn switches) or walkturn (walking and turning at once, up to 1.0 m/s and 1.0 "
                         "rad/s) or nav (up to 0.5 m/s and 0.7 rad/s) or turn_full / nav_full (as turn / nav for commands up to 0.6 m/s and "
                         "1.0 rad/s); all but gaits also print stepping and feet crossing statistics per segment.")
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
if args_cli.task is None:
    args_cli.task = "VAIMP-WalkBlend-Distill-Play-v0" if args_cli.student else "VAIMP-WalkBlend-Play-v0"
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
from rsl_rl.runners import DistillationRunner, OnPolicyRunner

import isaaclab.terrains as terrain_gen
import isaaclab.utils.math as math_utils
from isaaclab.envs import DirectRLEnvCfg, ViewerCfg
from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg, RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils.hydra import hydra_task_config

import humanoid.tasks  # noqa: F401

N_LOCO = 10  # policy steps per command update, as per navigation step

# (seconds, vx, wz), as in play_gaits.py
SCRIPTS = {}
SCRIPTS["gaits"] = [
    (2.0, 0.0, 0.0),
    (4.0, 0.5, 0.0),
    (4.0, 0.5, 0.5),
    (4.0, 0.0, 0.6),
    (4.0, 0.0, -0.6),
    (4.0, 1.0, 0.0),
    (4.0, 0.3, -0.5),
    (2.0, 0.0, 0.0),
]
# turning in place at increasing yaw rates both ways (up to the navigation policy's 0.7 rad/s limit), then switches between walking and turning in place
SCRIPTS["turn"] = [
    (2.0, 0.0, 0.0),
    (4.0, 0.0, 0.3),
    (4.0, 0.0, 0.5),
    (4.0, 0.0, 0.7),
    (2.0, 0.0, 0.0),
    (4.0, 0.0, -0.3),
    (4.0, 0.0, -0.5),
    (4.0, 0.0, -0.7),
    (2.0, 0.0, 0.0),
    (3.0, 0.5, 0.0),
    (3.0, 0.0, 0.6),
    (3.0, 0.5, 0.0),
    (3.0, 0.0, -0.6),
    (2.0, 0.0, 0.0),
]
# walking while turning both ways, at increasing speeds and yaw rates
SCRIPTS["walkturn"] = [(2.0, 0.0, 0.0), (2.0, 0.5, 0.0)] + [
    (4.0, vx, sign * wz) for vx, wz in ((0.3, 0.7), (0.6, 0.7), (1.0, 0.7), (0.6, 1.0), (1.0, 1.0)) for sign in (1, -1)
] + [(2.0, 0.0, 0.0)]
# the navigation envelope: up to 0.5 m/s forward and 0.7 rad/s yaw, both ways
SCRIPTS["nav"] = [(2.0, 0.0, 0.0)] + [
    (3.0, vx, sign * wz) for vx in (0.2, 0.35, 0.5) for wz in (0.35, 0.7) for sign in (1, -1)
] + [(2.0, 0.0, 0.0)]
# turning in place up to 1.0 rad/s both ways, then walk <-> turn switches (44 s), for the walk with yaw rates up to 1.0 rad/s
SCRIPTS["turn_full"] = [(2.0, 0.0, 0.0)] + [(4.0, 0.0, wz) for wz in (0.3, 0.6, 1.0)] + [(2.0, 0.0, 0.0)] + [
    (4.0, 0.0, -wz) for wz in (0.3, 0.6, 1.0)
] + [(2.0, 0.0, 0.0), (3.0, 0.6, 0.0), (3.0, 0.0, 1.0), (3.0, 0.6, 0.0), (3.0, 0.0, -1.0), (2.0, 0.0, 0.0)]
# walking while turning: up to 0.6 m/s forward and 1.0 rad/s yaw, both ways (40 s)
SCRIPTS["nav_full"] = [(2.0, 0.0, 0.0)] + [
    (3.0, vx, sign * wz) for vx in (0.2, 0.4, 0.6) for wz in (0.5, 1.0) for sign in (1, -1)
] + [(2.0, 0.0, 0.0)]
# yaw-rate stress (44 s): full +-1.0 rad/s reversals every 1 s then every 0.5 s, turning in place and while walking,
# then arbitrary (vx, wz) jumps every second — harsher than the navigation policy ever commands (its reversals
# > 0.5 rad/s are 2.4% of sign flips at a 0.2 s period)
SCRIPTS["yaw_stress"] = ([(2.0, 0.0, 0.0)]
                         + [(1.0, 0.0, (-1) ** k * 1.0) for k in range(8)] + [(1.0, 0.0, 0.0)]
                         + [(0.5, 0.0, (-1) ** k * 1.0) for k in range(8)] + [(1.0, 0.0, 0.0)]
                         + [(1.0, 0.5, (-1) ** k * 1.0) for k in range(8)]
                         + [(0.5, 0.5, (-1) ** k * 1.0) for k in range(12)] + [(1.0, 0.6, 0.0)]
                         + [(1.0, 0.6, 1.0), (1.0, 0.0, -1.0), (1.0, 0.3, 0.7), (1.0, 0.6, -1.0), (1.0, 0.0, 1.0),
                            (1.0, 0.6, -0.5), (1.0, 0.2, 1.0), (1.0, 0.0, -0.7), (1.0, 0.5, 1.0), (1.0, 0.0, -1.0)]
                         + [(3.0, 0.0, 0.0)])
SCRIPT = SCRIPTS[args_cli.script]


def script_segment(t):
    """Index and (vx, wz) of the script segment at time t."""
    t = t % sum(d for d, _, _ in SCRIPT)
    for i, (duration, vx, wz) in enumerate(SCRIPT):
        if t < duration:
            return i, vx, wz
        t -= duration
    return len(SCRIPT) - 1, 0.0, 0.0


def script_commands(t):
    return script_segment(t)[1:]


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
                               env_index=0, asset_name="robot", resolution=(960, 540))
    # GPU PhysX buffers sized for a few robots (the defaults are for thousands), to fit next to a training run
    physx = env_cfg.sim.physx
    physx.gpu_max_rigid_contact_count = 2**20
    physx.gpu_max_rigid_patch_count = 2**16
    physx.gpu_found_lost_pairs_capacity = 2**18
    physx.gpu_found_lost_aggregate_pairs_capacity = 2**20
    physx.gpu_total_aggregate_pairs_capacity = 2**18
    physx.gpu_heap_capacity = 2**24
    physx.gpu_temp_buffer_capacity = 2**22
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

    runner_class = DistillationRunner if args_cli.student else OnPolicyRunner
    runner = runner_class(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(args_cli.checkpoint)
    policy = runner.get_inference_policy(device=device)
    print(f"[INFO] Loaded {'student' if args_cli.student else 'teacher'} {args_cli.checkpoint}")

    robot = u.robot
    dt = u.step_dt
    prim = torch.zeros(u.num_envs, dtype=torch.long, device=device)
    obs = env.get_observations()
    step, n_falls = 0, 0
    # stepping statistics per script segment, over all robots: steps (touchdowns) per foot, mean air time of these
    # swings, mean peak lift of the sole (lowest toe or heel point, as the reference clearance) above its touchdown
    # height, mean horizontal foot speed while in contact (slip);
    # feet crossing: lateral distance of the left foot from the right one in the heading frame (nominal ~0.33 m,
    # negative = legs crossed), mean over robots of its minimum, share of time below 0.10 m, falls; stance foot pitch:
    # mean toe-down pitch of the feet while in contact (positive: heel up) and the share of contact time above 10 deg
    feet = u.feet_link_ids
    print(f"[INFO] feet (L, R): {[robot.body_names[i] for i in feet]}")
    pitch_bodies = [robot.body_names.index("pelvis"), robot.body_names.index("torso_link")]

    def forward_pitch(quat):
        """Forward lean of bodies in degrees (negative: leaning back), from the world height of their x axis."""
        x_axis = math_utils.quat_apply(quat, torch.tensor([1.0, 0.0, 0.0], device=quat.device).expand(*quat.shape[:-1], 3))
        return torch.rad2deg(torch.asin(-x_axis[..., 2].clamp(-1.0, 1.0)))
    sole_points = torch.tensor(u.cfg.feet_sole_points, device=device)

    def sole_z():
        quat = robot.data.body_quat_w[:, feet].unsqueeze(2).expand(-1, -1, len(sole_points), -1)
        points_z = math_utils.quat_apply(quat, sole_points.expand(*quat.shape[:-1], 3))[..., 2]
        return robot.data.body_pos_w[:, feet, 2] + points_z.min(dim=-1)[0] - u.cfg.feet_sole_radius
    stats = None
    seg = -1
    prev_act = None  # action smoothness: |Δaction| per step and direction flips (actuator-chatter proxy)
    prev_d_act = None
    # per-joint target flips, the hardware chatter metric (tools/analyse_motor_bag.py): the commanded joint
    # position (processed_actions) reverses direction by more than 2 deg on two consecutive policy steps
    flip_deg = 2.0 * 3.14159265 / 180.0
    prev_tgt, prev_d_tgt = None, None
    flip_cnt = None
    flip_n = 0
    jump_hist = []
    dump = {"contact": [], "z": [], "fp": [], "cmd": []} if args_cli.dump_contacts else None

    def report(seg, st):
        if st is None or seg < 0:
            return
        _, vx_s, wz_s = SCRIPT[seg]
        dur = SCRIPT[seg][0]
        n = st["steps"].sum(0) / u.num_envs  # per foot
        air = st["air"].sum(0) / st["steps"].sum(0).clamp(min=1)
        lift = st["lift"].sum(0) / st["steps"].sum(0).clamp(min=1)
        slip = st["slip"] / st["contact"].clamp(min=1)
        weight = robot.data.default_mass.sum(dim=1)[0].item() * 9.81
        fz_max = st["fz_max"] / weight
        fz_mean = st["fz_sum"] / st["contact"].clamp(min=1) / weight
        foot_pitch = st["foot_pitch"] / st["contact"].clamp(min=1)
        heel_up = 100 * st["heel_up"] / st["contact"].clamp(min=1)
        yaw = st["wz"] / st["n"]
        speed = st["vx"] / st["n"]
        print(f"[segment vx={vx_s:.1f} wz={wz_s:+.1f}, {dur:.0f}s] measured vx {speed:+.2f} wz {yaw:+.2f}"
              f" | steps L/R {n[0]:.1f}/{n[1]:.1f}"
              f" | air time L/R {air[0]:.2f}/{air[1]:.2f}s | lift L/R {100 * lift[0]:.1f}/{100 * lift[1]:.1f}cm"
              f" | contact slip L/R {100 * slip[0]:.1f}/{100 * slip[1]:.1f}cm/s"
              f" | Fz peak L/R {fz_max[0]:.2f}/{fz_max[1]:.2f}BW, stance mean {fz_mean[0]:.2f}/{fz_mean[1]:.2f}BW"
              f" | stance foot pitch L/R {foot_pitch[0]:+.1f}/{foot_pitch[1]:+.1f}deg, >10deg {heel_up[0]:.0f}/{heel_up[1]:.0f}%"
              f" | feet lateral min {100 * st['lat_min'].mean().item():.1f}cm, <10cm {100 * st['narrow'] / st['n']:.1f}%"
              f", crossed {100 * st['crossed'] / st['n']:.1f}%"
              f" | pitch pelvis/torso {st['pitch'][0] / st['n']:+.1f}/{st['pitch'][1] / st['n']:+.1f}deg"
              f" | act rate {st['act_rate'] / st['n']:.4f}, flips {100 * st['act_flip'] / st['n']:.1f}%"
              f" | falls {st['falls']}", flush=True)

    while simulation_app.is_running():
        t = step * dt
        with torch.inference_mode():
            if step % N_LOCO == 0:
                vx, wz = script_commands(t)
                u.set_commands(torch.tensor([[vx, 0.0, wz]], device=device).repeat(u.num_envs, 1), prim)
                obs = env.get_observations()
            acts = policy(obs)
            obs, _, dones, extras = env.step(acts)
            tgt = env.unwrapped.processed_actions.clone()
            if prev_tgt is not None:
                d_tgt = tgt - prev_tgt
                d_tgt[dones.bool()] = 0.0  # a reset is not a target jump
                jump_hist.append(d_tgt.abs().cpu())
                if prev_d_tgt is not None:
                    flips = (d_tgt * prev_d_tgt < 0.0) & (d_tgt.abs() > flip_deg) & (prev_d_tgt.abs() > flip_deg)
                    flip_cnt = flips.float().mean(0) if flip_cnt is None else flip_cnt + flips.float().mean(0)
                    flip_n += 1
                prev_d_tgt = d_tgt
            prev_tgt = tgt
            if args_cli.student:
                policy.reset(dones.bool())
        fell = dones.bool() & ~extras["time_outs"].bool()
        n_falls += int(fell.sum().item())
        if args_cli.script != "gaits":
            i = script_segment(t)[0]
            if i != seg:
                report(seg, stats)
                seg = i
                z0 = torch.zeros(u.num_envs, 2, device=device)
                stats = {"steps": z0.clone(), "air": z0.clone(), "lift": z0.clone(), "slip": torch.zeros(2, device=device),
                         "contact": torch.zeros(2, device=device), "wz": 0.0, "vx": 0.0, "n": 0,
                         "lat_min": torch.full((u.num_envs,), 1.0, device=device), "narrow": 0.0, "crossed": 0.0, "falls": 0,
                         "pitch": torch.zeros(2, device=device), "foot_pitch": torch.zeros(2, device=device),
                         "heel_up": torch.zeros(2, device=device),
                         "fz_max": torch.zeros(2, device=device), "fz_sum": torch.zeros(2, device=device),
                         "act_rate": 0.0, "act_flip": 0.0,
                         "z_td": sole_z(), "z_max": sole_z()}
            sensor = u.contact_sensor
            contact = sensor.data.current_contact_time[:, u.feet_ids] > 0.0
            first = sensor.compute_first_contact(dt)[:, u.feet_ids]
            z = sole_z()
            stats["z_max"] = torch.where(contact, stats["z_max"], torch.maximum(stats["z_max"], z))
            stats["steps"] += first
            stats["air"] += sensor.data.last_air_time[:, u.feet_ids] * first
            stats["lift"] += (stats["z_max"] - stats["z_td"]).clamp(min=0.0) * first
            stats["z_td"] = torch.where(contact, z, stats["z_td"])
            stats["z_max"] = torch.where(contact, z, stats["z_max"])
            speed = torch.norm(robot.data.body_lin_vel_w[:, feet, :2], dim=-1)
            stats["slip"] += (speed * contact).sum(0)
            stats["contact"] += contact.sum(0)
            fp = forward_pitch(robot.data.body_quat_w[:, feet])
            stats["foot_pitch"] += (fp * contact).sum(0)
            stats["heel_up"] += ((fp > 10.0) & contact).sum(0)
            if dump is not None:
                dump["contact"].append(contact.cpu().numpy())
                dump["z"].append(z.cpu().numpy())
                dump["fp"].append(fp.cpu().numpy())
                dump["cmd"].append((vx, wz))
            # vertical contact force: max over the sensor history (physics steps), as the training reward measures it
            fz = sensor.data.net_forces_w_history[:, :, u.feet_ids, 2].abs().max(dim=1)[0]
            stats["fz_max"] = torch.maximum(stats["fz_max"], fz.max(dim=0)[0])
            stats["fz_sum"] += (fz * contact).sum(0)
            stats["wz"] += robot.data.root_ang_vel_b[:, 2].mean().item()
            stats["vx"] += robot.data.root_lin_vel_b[:, 0].mean().item()
            d = robot.data.body_pos_w[:, feet[0], :2] - robot.data.body_pos_w[:, feet[1], :2]  # left - right
            h = robot.data.heading_w
            lateral = -torch.sin(h) * d[:, 0] + torch.cos(h) * d[:, 1]
            lateral = torch.where(fell, torch.ones_like(lateral), lateral)  # just reset: not a crossing
            stats["lat_min"] = torch.minimum(stats["lat_min"], lateral)
            stats["narrow"] += (lateral < 0.10).float().mean().item()
            stats["crossed"] += (lateral < 0.0).float().mean().item()
            stats["falls"] += int(fell.sum().item())
            stats["pitch"] += forward_pitch(robot.data.body_quat_w[:, pitch_bodies]).mean(0)
            if prev_act is not None:
                d_act = acts - prev_act
                stats["act_rate"] += d_act.abs().mean().item()
                if prev_d_act is not None:
                    stats["act_flip"] += ((d_act * prev_d_act) < 0.0).float().mean().item()
                prev_d_act = d_act.clone()
            prev_act = acts.clone()
            stats["n"] += 1
        if step % int(round(1.0 / dt)) == 0:  # status of robot 0 once per second
            print(f"[t={t:6.1f}s] command vx={vx:4.2f} wz={wz:+5.2f} | robot 0 measured "
                  f"vx={robot.data.root_lin_vel_b[0, 0].item():+5.2f} wz={robot.data.root_ang_vel_b[0, 2].item():+5.2f} | "
                  f"falls (all robots) {n_falls}", flush=True)
        step += 1
        if args_cli.video and step >= args_cli.video_length:
            break
        if args_cli.max_time is not None and step * dt >= args_cli.max_time:
            break
    if args_cli.script != "gaits":
        report(seg, stats)
    if flip_cnt is not None:
        jumps = torch.cat(jump_hist, 0)  # (steps*envs, joints), rad
        p99 = torch.quantile(jumps, 0.99, dim=0) * 180.0 / 3.14159265
        flip_pct = 100.0 * flip_cnt / flip_n
        order = torch.argsort(flip_pct, descending=True)
        names = [robot.joint_names[i] for i in u.actuated_joint_ids]
        print("[INFO] target flips (>2deg direction reversal on consecutive steps) / p99 jump per step:")
        for j in order[:8].tolist():
            print(f"    {names[j]:24s} {flip_pct[j].item():5.1f}%  {p99[j].item():5.1f} deg")
    print(f"[INFO] {step} steps, falls (all robots) {n_falls}", flush=True)
    if dump is not None:
        import numpy as np
        np.savez(args_cli.dump_contacts, contact=np.array(dump["contact"]), z=np.array(dump["z"]),
                 fp=np.array(dump["fp"]), cmd=np.array(dump["cmd"]))
        print(f"[INFO] contact dump saved to {args_cli.dump_contacts}", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
