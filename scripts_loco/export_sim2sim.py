"""Dump everything a MuJoCo replica of a VAIMP student (rotation, walk, run or wide walk) or, with --teacher, of a VAIMP
teacher needs, plus an Isaac reference trace.

Writes <out>/sim2sim_config.json (joint order, defaults, gains, scales, motion prim cfg) and
<out>/isaac_trace.npz (per-step policy obs, actions, joint/base states) for a single robot on a plane.
"""
import argparse
from isaaclab.app import AppLauncher
parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", required=True); parser.add_argument("--out", required=True)
parser.add_argument("--mode", choices=["walk", "run", "rotation", "walk_wide"], default="rotation")
parser.add_argument("--teacher", action="store_true", help="the checkpoint is a teacher (OnPolicyRunner, height scan)")
parser.add_argument("--vx", type=float, default=0.0); parser.add_argument("--wz", type=float, default=0.6); parser.add_argument("--steps", type=int, default=300)
AppLauncher.add_app_launcher_args(parser)
args, _ = parser.parse_known_args(); args.headless = True
app = AppLauncher(args).app

import json, os, numpy as np, torch, gymnasium as gym
import humanoid.tasks  # noqa
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg, load_cfg_from_registry
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
from rsl_rl.runners import DistillationRunner, OnPolicyRunner
import importlib.metadata as metadata

TASK = {"rotation": "VAIMP-Rotation", "walk_wide": "VAIMP-WalkWide"}.get(args.mode, "VAIMP") + ("-v0" if args.teacher else "-Distill-v0")
cfg = parse_env_cfg(TASK, device="cuda:0", num_envs=1)
if args.mode == "run":
    cfg.motion_prim_cfg.motion_data_filenames = {"run_loop": "modified_run-hug.npz"}
    cfg.motion_prim_cfg.motion_data_vel = {"run_loop": 1.0}
cfg.sample_commands = False
cfg.events.resample_commands = None
cfg.events.push_robot = None
cfg.events.base_external_force_torque = None
cfg.observation_noises.enable = False
cfg.enable_curriculum = False
cfg.motion_prim_cfg.use_fixed_initialization = True
import copy, isaaclab.terrains as terrain_gen
cfg.terrain.terrain_generator = copy.deepcopy(cfg.terrain.terrain_generator)
cfg.terrain.terrain_generator.sub_terrains = {"flat": terrain_gen.MeshPlaneTerrainCfg(proportion=1.0)}
cfg.spawn_across_terrain = False  # phase 0, frequency 0 at reset (deterministic)
agent = handle_deprecated_rsl_rl_cfg(load_cfg_from_registry(TASK, "rsl_rl_cfg_entry_point"), metadata.version("rsl-rl-lib"))
env = gym.make(TASK, cfg=cfg); e = env.unwrapped
venv = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
runner = (OnPolicyRunner if args.teacher else DistillationRunner)(venv, agent.to_dict(), log_dir=None, device="cuda:0")
runner.load(args.checkpoint)
policy = runner.get_inference_policy(device="cuda:0")

r = e.robot
ids = list(e.actuated_joint_ids) if not torch.is_tensor(e.actuated_joint_ids) else e.actuated_joint_ids.tolist()
names = [r.joint_names[i] for i in ids]
d = r.data
mp = cfg.motion_prim_cfg
conf = dict(
    joint_names=names, all_joint_names=list(r.joint_names), body_names=list(r.body_names),
    default_joint_pos=d.default_joint_pos[0, ids].tolist(),
    stiffness=d.joint_stiffness[0, ids].tolist(), damping=d.joint_damping[0, ids].tolist(),
    armature=d.joint_armature[0, ids].tolist(),
    friction=(d.joint_friction_coeff[0, ids].tolist() if hasattr(d, "joint_friction_coeff") else None),
    effort_limit=d.joint_effort_limits[0, ids].tolist(),
    velocity_limit=d.joint_vel_limits[0, ids].tolist(),
    actuators={k: type(v).__name__ for k, v in r.actuators.items()},
    sim_dt=cfg.sim.dt, decimation=cfg.decimation,
    frequency_action_scale=cfg.frequency_action_scale, offset_action_scale=cfg.offset_action_scale,
    clip_actions=agent.clip_actions,
    motion_data_dir=mp.motion_data_dir, motion_data_filenames=dict(mp.motion_data_filenames),
    motion_data_vel=dict(mp.motion_data_vel), frequency_bins_range=list(mp.frequency_bins_range),
    max_motion_frames=mp.max_motion_frames, frequency_idx_range=list(mp.frequency_idx_range),
    use_seamless_transitions=mp.use_seamless_transitions, transition_duration_frames=mp.transition_duration_frames,
    transition_table_phase_bins=mp.transition_table_phase_bins,
    init_root_pos=d.default_root_state[0, :3].tolist(), init_root_quat=d.default_root_state[0, 3:7].tolist(),
    observation_space=cfg.observation_space, teacher=args.teacher,
    use_base_lin_vel_obs=bool(args.teacher and cfg.use_base_lin_vel_obs),
    height_scan_rays=(int(e.height_scanner.data.ray_hits_w.shape[1]) if args.teacher else 0),
    physx_friction=dict(static=cfg.sim.physics_material.static_friction, dynamic=cfg.sim.physics_material.dynamic_friction),
)
os.makedirs(args.out, exist_ok=True)
json.dump(conf, open(os.path.join(args.out, "sim2sim_config.json"), "w"), indent=1)
print("[CONF]", json.dumps({k: conf[k] for k in ("joint_names", "actuators", "sim_dt", "decimation", "clip_actions")}), flush=True)


def set_commands():
    prim = torch.tensor([int(args.wz < 0) if args.mode == "rotation" else 0], device=e.device)
    e.set_commands(torch.tensor([[args.vx, 0.0, args.wz]], device=e.device), prim)


rec = {k: [] for k in ("obs", "actions", "joint_pos", "joint_vel", "root_pos", "root_quat", "root_ang_vel_b", "phase", "freq", "motion_prims", "scanner_z")}
env.reset(); e.episode_length_buf[:] = 0; set_commands()
with torch.inference_mode():
    obs = venv.get_observations()
    if hasattr(policy, "reset"):
        policy.reset()
    for t in range(args.steps):
        set_commands()
        a = policy(obs)
        rec["obs"].append(obs["policy"][0].cpu().numpy()); rec["actions"].append(a[0].cpu().numpy())
        rec["joint_pos"].append(d.joint_pos[0, ids].cpu().numpy()); rec["joint_vel"].append(d.joint_vel[0, ids].cpu().numpy())
        rec["root_pos"].append(d.root_pos_w[0].cpu().numpy()); rec["root_quat"].append(d.root_quat_w[0].cpu().numpy())
        rec["root_ang_vel_b"].append(d.root_ang_vel_b[0].cpu().numpy())
        rec["phase"].append(e.motion_prim.motion_prim_phase[0].item()); rec["freq"].append(e.motion_prim.motion_prim_frequency[0].item())
        if args.teacher:
            rec["scanner_z"].append(e.height_scanner.data.pos_w[0, 2].item())
        rec["motion_prims"].append(e.motion_prim.motion_prims[0].cpu().numpy())
        obs, _, dones, _ = venv.step(a)
        if dones.any():
            print(f"[TRACE] done at step {t}", flush=True); break
np.savez(os.path.join(args.out, "isaac_trace.npz"), **{k: np.array(v) for k, v in rec.items()})
print(f"[TRACE] saved {len(rec['obs'])} steps", flush=True)
os._exit(0)
