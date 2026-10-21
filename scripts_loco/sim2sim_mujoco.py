"""Sim2sim: run a VAIMP locomotion student (e.g. the rotation student) or teacher in MuJoCo with Unitree's G1 23-DoF model.

Replicates the Isaac Lab pipeline of AIMPEnv: 50 Hz policy (sim dt 0.005 s, decimation 4), PD control on
reference + offsets, the student observation layout and the MotionPrim reference manager. Teachers (exported with
export_sim2sim.py --teacher) also observe the base linear velocity and the height scan, which on the flat MuJoCo floor
is the torso height - 0.5 for every ray.

The Isaac-side settings (joint order, default pose, gains, motion primitive files) are read from the
sim2sim_config.json written by an Isaac export, and optionally checked against its isaac_trace.npz.

Example:
    python scripts_loco/sim2sim_mujoco.py --checkpoint logs/rsl_rl/vaimp_rotation_distill/<run>/model_14999.pt \
        --config logs/sim2sim/rotation_student/sim2sim_config.json --wz 0.6 --video out.mp4
"""
import argparse
import json
import os
import sys

import mujoco
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from modules.motion_prim import MotionPrim, MotionPrimCfg  # noqa: E402

# nominal gains of source/humanoid/humanoid/robots/unitree.py (Isaac randomizes them around these)
NOMINAL_GAINS = {  # joint name pattern -> (kp, kd, effort limit)
    "hip_pitch": (100.0, 2.0, 88.0), "hip_yaw": (100.0, 2.0, 88.0), "waist_yaw": (200.0, 5.0, 88.0),
    "hip_roll": (100.0, 2.0, 139.0), "knee": (150.0, 4.0, 139.0),
    "shoulder": (40.0, 1.0, 25.0), "elbow": (40.0, 1.0, 25.0), "wrist_roll": (40.0, 1.0, 25.0),
    "ankle": (40.0, 2.0, 35.0),
}
LEFT_FOOT, RIGHT_FOOT = "left_ankle_roll_link", "right_ankle_roll_link"


class Student(torch.nn.Module):
    """rsl-rl recurrent student: LSTM(obs) -> MLP (ELU) -> action mean."""

    def __init__(self, state_dict):
        super().__init__()
        w_ih = state_dict["rnn.rnn.weight_ih_l0"]
        self.rnn = torch.nn.LSTM(w_ih.shape[1], w_ih.shape[0] // 4)
        self.rnn.load_state_dict({k[len("rnn.rnn."):]: v for k, v in state_dict.items() if k.startswith("rnn.rnn.")})
        layers, i = [], 0
        while f"mlp.{i}.weight" in state_dict:
            w = state_dict[f"mlp.{i}.weight"]
            lin = torch.nn.Linear(w.shape[1], w.shape[0])
            lin.load_state_dict({"weight": w, "bias": state_dict[f"mlp.{i}.bias"]})
            layers += [lin, torch.nn.ELU()]
            i += 2
        self.mlp = torch.nn.Sequential(*layers[:-1])
        self.hidden = None

    def reset(self):
        self.hidden = None

    @torch.no_grad()
    def forward(self, obs):
        out, self.hidden = self.rnn(obs.view(1, 1, -1), self.hidden)
        return self.mlp(out[0, 0])


class Teacher(torch.nn.Module):
    """rsl-rl MLP actor (ELU), deterministic action mean."""

    def __init__(self, state_dict):
        super().__init__()
        layers, i = [], 0
        while f"mlp.{i}.weight" in state_dict:
            w = state_dict[f"mlp.{i}.weight"]
            lin = torch.nn.Linear(w.shape[1], w.shape[0])
            lin.load_state_dict({"weight": w, "bias": state_dict[f"mlp.{i}.bias"]})
            layers += [lin, torch.nn.ELU()]
            i += 2
        self.mlp = torch.nn.Sequential(*layers[:-1])

    def reset(self):
        pass

    @torch.no_grad()
    def forward(self, obs):
        return self.mlp(obs)


def quat_rotate_inverse(q_wxyz, v):
    w, x, y, z = q_wxyz
    r = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                  [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                  [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    return r.T @ v


class Sim2Sim:
    def __init__(self, args):
        self.args = args
        self.conf = json.load(open(args.config))
        self.joint_names = self.conf["joint_names"]
        self.num_joints = len(self.joint_names)
        self.default_pos = np.array(self.conf["default_joint_pos"])
        if args.gains == "nominal":
            gains = [next(g for key, g in NOMINAL_GAINS.items() if key in name) for name in self.joint_names]
            self.kp, self.kd, self.effort = (np.array(x) for x in zip(*gains))
        else:  # the (randomized) gains of the Isaac export
            self.kp, self.kd = np.array(self.conf["stiffness"]), np.array(self.conf["damping"])
            self.effort = np.array(self.conf["effort_limit"])
        self.decimation = self.conf["decimation"]
        self.offset_scale = self.conf["offset_action_scale"]
        self.freq_scale = self.conf["frequency_action_scale"]

        # MuJoCo model
        self.model = mujoco.MjModel.from_xml_path(args.scene)
        self.model.opt.timestep = self.conf["sim_dt"]
        if args.isaac_like_joints:  # Isaac has no passive joint damping or friction loss
            for name in self.joint_names:
                dof = self.model.joint(name).dofadr[0]
                self.model.dof_damping[dof] = 0.0
                self.model.dof_frictionloss[dof] = 0.0
        self.data = mujoco.MjData(self.model)
        self.qadr = np.array([self.model.joint(n).qposadr[0] for n in self.joint_names])
        self.vadr = np.array([self.model.joint(n).dofadr[0] for n in self.joint_names])
        self.act = np.array([self.model.actuator(n.replace("_joint", "")).id for n in self.joint_names])
        self.left_bodies = {i for i in range(self.model.nbody) if self.model.body(i).name.startswith("left_") and "hip" not in self.model.body(i).name}
        self.right_bodies = {i for i in range(self.model.nbody) if self.model.body(i).name.startswith("right_") and "hip" not in self.model.body(i).name}
        self.foot_ids = [self.model.body(LEFT_FOOT).id, self.model.body(RIGHT_FOOT).id]
        self.torso_id = self.model.body("torso_link").id

        # motion primitives, as configured by the Isaac task
        mp_cfg = MotionPrimCfg()
        for key in ("motion_data_dir", "motion_data_filenames", "motion_data_vel", "frequency_bins_range", "max_motion_frames",
                    "frequency_idx_range", "use_seamless_transitions", "transition_duration_frames", "transition_table_phase_bins"):
            setattr(mp_cfg, key, self.conf[key])
        mp_cfg.use_fixed_initialization = True
        self.mp = MotionPrim(torch.tensor(self.default_pos, dtype=torch.float), num_envs=1, num_joints=self.num_joints, cfg=mp_cfg)
        self.num_prims = self.mp.num_motion_prims

        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        self.policy = Student(ckpt["student_state_dict"]) if "student_state_dict" in ckpt else Teacher(ckpt["actor_state_dict"])
        self.actions = np.zeros(1 + self.num_joints)
        self.commands = np.zeros(3 + self.num_prims + 1)

    def reset(self):
        d = self.data
        mujoco.mj_resetData(self.model, d)
        d.qpos[:3] = self.conf["init_root_pos"]
        d.qpos[3:7] = self.conf["init_root_quat"]
        d.qpos[self.qadr] = self.default_pos
        mujoco.mj_forward(self.model, d)
        self.policy.reset()
        self.actions[:] = 0.0
        self.mp.reset(torch.tensor([0]))
        self.targets = self.default_pos.copy()

    def prim_id(self, wz):
        """Rotation task: turn left / right reference by the yaw sign; walk and run have a single reference."""
        return int(wz < 0) if self.num_prims == 2 else 0

    def set_commands(self, vx, vy, wz, prim_id):
        """Same as AIMPEnv.set_commands / apply_motionless_commands."""
        c = self.commands
        c[:] = 0.0
        c[:3] = (vx, vy, wz)
        c[3 + prim_id] = 1.0
        if np.hypot(vx, vy) < 1e-6 and abs(wz) < 1e-1:
            c[2:] = 0.0
            c[-1] = 1.0

    def observe(self):
        d = self.data
        self.mp.update_state_from_commands(torch.tensor([int(np.argmax(self.commands[3:-1]))]), torch.tensor([self.commands[-1] != 0.0]))
        q, qd = d.qpos[self.qadr], d.qvel[self.vadr]
        ang_vel = d.qvel[3:6].copy()  # free joint angular velocity is in the base frame
        gravity = quat_rotate_inverse(d.qpos[3:7], np.array([0.0, 0.0, -1.0]))
        mp = self.mp
        deviation = q - mp.get_current_motion_prims()[0].numpy()
        phase = mp.motion_prim_phase[0].item()
        lo, hi = mp.cfg.frequency_idx_range
        freq = 2.0 * (mp.motion_prim_frequency[0].item() - lo) / (hi - lo) - 1.0
        obs = [ang_vel * 0.2, gravity, q - self.default_pos, qd * 0.05, self.commands, self.actions,
               deviation, [np.sin(phase), np.cos(phase)], [freq]]
        if self.conf.get("use_base_lin_vel_obs"):  # free joint linear velocity is in the world frame
            obs.insert(0, quat_rotate_inverse(d.qpos[3:7], d.qvel[0:3]))
        if self.conf.get("height_scan_rays"):  # flat floor at z = 0
            scan = np.clip(d.xpos[self.torso_id, 2] - 0.5, -1.0, 1.0)
            obs.append(np.full(self.conf["height_scan_rays"], scan))
        return torch.tensor(np.concatenate(obs), dtype=torch.float)

    def step(self, actions):
        """One policy step: advance the reference, then decimation PD-controlled physics steps."""
        self.actions = actions.numpy().astype(np.float64)
        self.mp.advance_states(torch.tensor([self.actions[0] * self.freq_scale], dtype=torch.float))
        self.targets = self.mp.motion_prims[0].numpy() + self.actions[1:] * self.offset_scale
        d = self.data
        for _ in range(self.decimation):
            tau = self.kp * (self.targets - d.qpos[self.qadr]) - self.kd * d.qvel[self.vadr]
            d.ctrl[self.act] = np.clip(tau, -self.effort, self.effort)
            mujoco.mj_step(self.model, d)

    def feet_self_contact(self):
        """True if any left-leg body below the hip touches a right-leg body."""
        for i in range(self.data.ncon):
            con = self.data.contact[i]
            b1, b2 = self.model.geom_bodyid[con.geom1], self.model.geom_bodyid[con.geom2]
            if (b1 in self.left_bodies and b2 in self.right_bodies) or (b2 in self.left_bodies and b1 in self.right_bodies):
                return True
        return False


# (seconds, vx, wz) of --script, as in rsl_rl/play_gaits.py: stand, walk, walk and turn, turn in place both ways,
# faster, stop
SCRIPT = [(2.0, 0.0, 0.0), (4.0, 0.5, 0.0), (4.0, 0.5, 0.5), (4.0, 0.0, 0.6), (4.0, 0.0, -0.6), (4.0, 1.0, 0.0),
          (4.0, 0.3, -0.5), (2.0, 0.0, 0.0)]


def script_command(t):
    for duration, vx, wz in SCRIPT:
        if t < duration:
            return vx, wz
        t -= duration
    return 0.0, 0.0


def check_trace(sim, trace_path):
    """Feed the Isaac trace observations through the student and compare to the Isaac actions; compare the
    MuJoCo initial observation to Isaac's."""
    tr = np.load(trace_path)
    sim.policy.reset()
    act = np.stack([sim.policy(torch.tensor(o, dtype=torch.float)).numpy() for o in tr["obs"]])
    print(f"[CHECK] student actions vs Isaac: max abs diff {np.abs(act - tr['actions']).max():.2e}")
    sim.reset()
    sim.set_commands(sim.args.vx, 0.0, sim.args.wz, sim.prim_id(sim.args.wz))
    obs0 = sim.observe().numpy()
    diff = np.abs(obs0 - tr["obs"][0])
    print(f"[CHECK] initial obs vs Isaac: max abs diff {diff.max():.3f} at index {diff.argmax()}")
    sim.reset()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", required=True, help="sim2sim_config.json of the Isaac export")
    parser.add_argument("--scene", default="/home/wei/unitree_mujoco/unitree_robots/g1/scene_23dof.xml")
    parser.add_argument("--vx", type=float, default=0.0)
    parser.add_argument("--wz", type=float, default=0.6)
    parser.add_argument("--duration", type=float, default=20.0)
    parser.add_argument("--gains", choices=["nominal", "export"], default="nominal")
    parser.add_argument("--isaac_like_joints", action="store_true", help="zero the MJCF joint damping and friction loss")
    parser.add_argument("--trace", default=None, help="isaac_trace.npz to check the policy and observations against")
    parser.add_argument("--video", default=None)
    parser.add_argument("--viewer", action="store_true", help="interactive MuJoCo viewer")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--script", action="store_true", help="scripted command sequence (SCRIPT) at 5 Hz instead of --vx/--wz")
    args = parser.parse_args()
    if args.script:
        args.duration = sum(d for d, _, _ in SCRIPT)

    sim = Sim2Sim(args)
    if args.trace:
        check_trace(sim, args.trace)
    sim.reset()
    sim.set_commands(args.vx, 0.0, args.wz, sim.prim_id(args.wz))

    renderer, frames, viewer = None, [], None
    if args.video:
        renderer = mujoco.Renderer(sim.model, 480, 640)
        cam = mujoco.MjvCamera(); cam.distance, cam.elevation, cam.azimuth = 2.5, -20.0, 120.0
    if args.viewer:
        from mujoco import viewer as mj_viewer
        viewer = mj_viewer.launch_passive(sim.model, sim.data)

    steps = int(args.duration / (sim.conf["sim_dt"] * sim.decimation))
    warmup = 50
    wz_log, drift_log, vel_log, feet_dist, contact_steps, fell_at = [], [], [], [], 0, None
    for t in range(steps):
        if args.script and t % 10 == 0:
            vx, wz = script_command(t * sim.conf["sim_dt"] * sim.decimation)
            sim.set_commands(vx, 0.0, wz, sim.prim_id(wz))
        obs = sim.observe()
        sim.step(sim.policy(obs))
        d = sim.data
        if d.qpos[2] < 0.4 or quat_rotate_inverse(d.qpos[3:7], np.array([0, 0, -1.0]))[2] > -0.5:
            fell_at = t * sim.conf["sim_dt"] * sim.decimation
            break
        if t >= warmup:
            wz_log.append(d.qvel[5])  # base frame, approximately world yaw rate when upright
            drift_log.append(np.linalg.norm(d.qvel[:2]))
            vel_log.append(quat_rotate_inverse(d.qpos[3:7], d.qvel[:3])[:2])  # free joint linear velocity is in the world frame
            feet = d.xpos[sim.foot_ids, :2]
            feet_dist.append(np.linalg.norm(feet[0] - feet[1]))
            contact_steps += sim.feet_self_contact()
        if renderer is not None:
            cam.lookat[:] = d.qpos[:3]
            renderer.update_scene(d, cam)
            frames.append(renderer.render())
        if viewer is not None:
            if not viewer.is_running():
                break
            viewer.sync()
        if not args.quiet and t % 50 == 0:
            print(f"t={t * 0.02:5.1f}s cmd=({sim.commands[0]:.2f}, {sim.commands[2]:+.2f}) "
                  f"v=({quat_rotate_inverse(d.qpos[3:7], d.qvel[:3])[0]:+.2f}, {d.qvel[5]:+.2f}) z={d.qpos[2]:.3f} phase={sim.mp.motion_prim_phase[0]:.2f} freq={sim.mp.motion_prim_frequency[0]:+.2f}")

    feet_dist = np.array(feet_dist) if feet_dist else np.array([np.nan])
    result = dict(cmd_vx=args.vx, cmd_wz=args.wz, fell_at_s=fell_at,
                  vx=round(float(np.mean(vel_log, axis=0)[0]), 3) if vel_log else None,
                  vy=round(float(np.mean(vel_log, axis=0)[1]), 3) if vel_log else None,
                  wz=round(float(np.mean(wz_log)), 3) if wz_log else None,
                  drift_mps=round(float(np.mean(drift_log)), 3) if drift_log else None,
                  min_feet_dist_m=round(float(feet_dist.min()), 3), mean_feet_dist_m=round(float(feet_dist.mean()), 3),
                  time_below_0p2m=round(float((feet_dist < 0.2).mean()), 4),
                  leg_self_contact_steps=int(contact_steps))
    print("[SIM2SIM]", json.dumps(result), flush=True)

    if frames:
        import imageio
        imageio.mimsave(args.video, frames, fps=int(1.0 / (sim.conf["sim_dt"] * sim.decimation)), codec="libx264", pixelformat="yuv420p")
        print(f"[SIM2SIM] video saved to {args.video}")


if __name__ == "__main__":
    main()
