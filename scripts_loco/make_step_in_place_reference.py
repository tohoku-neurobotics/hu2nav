"""Stepping-in-place reference made from the wide walk, for turning in place with the same timing as the walk.

Every frequency bin of resampled_walkslow_loop_wide.npz (one gait cycle, Unitree RL Gym joint order) is replaced by
IK on the G1 MuJoCo model (pelvis fixed): hip pitch, hip roll, knee, ankle pitch and ankle roll of each leg are solved
for the ankle roll link pose
  - fore-aft: the foot of the default standing pose, i.e. no forward and backward sweep;
  - lateral position and sole roll: the walk's (stance width, sway);
  - height: the default standing depth plus one sin^2 swing bump over the walk's swing window of that foot, with
    --lift_scale times the walk's peak clearance;
  - sole pitch: flat.
Hip yaw follows the walk (toe-out); waist and arms are held at their mean (no arm swing). The walk's features are
taken from its longest bin as functions of the phase, low-passed to the first --harmonics Fourier harmonics (the
resampled walk repeats frames, and its per-frame clearance in the pelvis frame has spurious bumps at heel strike and
toe-off), and evaluated at the phase t / n of every frame of every bin. Joint velocities are recomputed (50 Hz
frames); the root x is held still.

usage: python scripts_loco/make_step_in_place_reference.py \
    source/humanoid/humanoid/references/resampled_walkslow_loop_wide.npz \
    source/humanoid/humanoid/references/resampled_step_in_place_wide.npz --lift_scale 1.3
"""
import argparse

import mujoco
import numpy as np

SCENE = "/home/wei/unitree_mujoco/unitree_robots/g1/scene_23dof.xml"
ORDER = ["left_hip_pitch", "left_hip_roll", "left_hip_yaw", "left_knee", "left_ankle_pitch", "left_ankle_roll",
         "right_hip_pitch", "right_hip_roll", "right_hip_yaw", "right_knee", "right_ankle_pitch", "right_ankle_roll",
         "waist_yaw", "left_shoulder_pitch", "left_shoulder_roll", "left_shoulder_yaw", "left_elbow", "left_wrist_roll",
         "right_shoulder_pitch", "right_shoulder_roll", "right_shoulder_yaw", "right_elbow", "right_wrist_roll"]
LEGS = {"left": [0, 1, 3, 4, 5], "right": [6, 7, 9, 10, 11]}  # hip pitch, hip roll, knee, ankle pitch, ankle roll
HIP_YAW = [2, 8]
UPPER = list(range(12, 23))  # waist and arms
# default standing pose (sim2sim_config.json of the VAIMP tasks), Unitree RL Gym order
DEFAULT = np.array([-0.1, 0.0, 0.0, 0.3, -0.2, 0.0, -0.1, 0.0, 0.0, 0.3, -0.2, 0.0,
                    0.0, 0.3, 0.25, 0.0, 0.97, 0.15, 0.3, -0.25, 0.0, 0.97, -0.15])


class LegIK:
    def __init__(self):
        self.m = mujoco.MjModel.from_xml_path(SCENE)
        self.d = mujoco.MjData(self.m)
        self.qadr = np.array([self.m.joint(n + "_joint").qposadr[0] for n in ORDER])
        self.foot = {s: self.m.body(f"{s}_ankle_roll_link").id for s in LEGS}
        self.spheres = {s: [g for g in range(self.m.ngeom) if self.m.geom_bodyid[g] == b
                            and self.m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE] for s, b in self.foot.items()}

    def kin(self, q):
        d = self.d
        d.qpos[:] = 0.0
        d.qpos[3] = 1.0
        d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, d)

    def feet(self, q):
        """Per leg: ankle roll link (x, y, z) in the pelvis frame, sole pitch and roll."""
        self.kin(q)
        out = {}
        for s, b in self.foot.items():
            r = self.d.xmat[b].reshape(3, 3)
            out[s] = np.array([*self.d.xpos[b], np.arctan2(-r[2, 0], r[0, 0]), np.arctan2(r[2, 1], r[2, 2])])
        return out

    def sole_heights(self, q):
        """Per leg: lowest sole point height in the pelvis frame."""
        self.kin(q)
        return {s: min(self.d.geom_xpos[g, 2] - self.m.geom_size[g, 0] for g in gs) for s, gs in self.spheres.items()}

    def solve(self, q, targets, iters=50):
        """Damped Newton on the five leg joints of each leg for its (x, y, z, pitch, roll) target."""
        q = q.copy()
        for _ in range(iters):
            f = self.feet(q)
            err = {s: targets[s] - f[s] for s in LEGS}
            if max(np.abs(e).max() for e in err.values()) < 1e-5:
                break
            for s, idx in LEGS.items():
                jac = np.zeros((5, 5))
                for k, j in enumerate(idx):
                    dq = q.copy()
                    dq[j] += 1e-4
                    jac[:, k] = (self.feet(dq)[s] - f[s]) / 1e-4
                step = np.linalg.solve(jac.T @ jac + 1e-4 * np.eye(5), jac.T @ err[s])
                q[idx] += np.clip(step, -0.2, 0.2)
        return q, max(np.abs(e).max() for e in err.values())


def lowpass(x, harmonics):
    """Periodic low-pass of x[n, ...] sampled at phases t / n; returns a function of the phase."""
    n = len(x)
    c = np.fft.rfft(x, axis=0)[: harmonics + 1] / n

    def f(phase):
        phase = np.asarray(phase)[:, None] if np.ndim(x) > 1 else np.asarray(phase)
        k = np.arange(harmonics + 1)
        e = np.exp(2j * np.pi * np.multiply.outer(np.asarray(phase).reshape(-1), k))  # [m, K]
        w = np.where(k == 0, 1.0, 2.0)
        return np.real((e * w) @ c)
    return f


def swing_window(clearance, threshold=0.01):
    """Start phase and length of the longest (circular) run with clearance above threshold."""
    n = len(clearance)
    up = clearance > threshold
    best, start = (0, 0), None
    for i in range(2 * n):
        if up[i % n] and start is None:
            start = i
        if (not up[i % n] or i == 2 * n - 1) and start is not None:
            best = max(best, (min(i - start, n), start % n))
            start = None
    length, s0 = best
    return s0 / n, length / n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("inp")
    p.add_argument("out")
    p.add_argument("--lift_scale", type=float, default=1.3, help="scale of the walk's peak foot clearance")
    p.add_argument("--harmonics", type=int, default=4, help="Fourier harmonics kept of the walk's features")
    a = p.parse_args()
    z = np.load(a.inp)
    ja = z["joint_angles_resampled"].copy()
    jv = z["joint_velocities_resampled"].copy()
    root = z["root_state_resampled"].copy()
    lens = z["length_resampled"].astype(int)
    ik = LegIK()
    stand = ik.feet(DEFAULT)

    # walk features over the phase, from its longest bin
    ref = int(np.argmax(lens))
    walk = ja[ref, : lens[ref]].astype(np.float64)
    feats = {s: [] for s in LEGS}
    clear = {s: [] for s in LEGS}
    for qt in walk:
        f, h = ik.feet(qt), ik.sole_heights(qt)
        for s in LEGS:
            feats[s].append(f[s][[1, 4]])  # lateral position, sole roll
            clear[s].append(h[s] - min(h.values()))
    lateral = {s: lowpass(np.array(feats[s]), a.harmonics) for s in LEGS}
    hip_yaw = lowpass(walk[:, HIP_YAW], a.harmonics)
    swing = {s: swing_window(np.array(clear[s])) for s in LEGS}
    peak = {s: a.lift_scale * max(clear[s]) for s in LEGS}
    upper = walk[:, UPPER].mean(axis=0)
    for s in LEGS:
        print(f"{s}: swing from phase {swing[s][0]:.3f} for {swing[s][1]:.3f} of the cycle, peak clearance {100 * peak[s]:.1f} cm")

    def lift(s, phase):
        u = ((phase - swing[s][0]) % 1.0) / swing[s][1]
        return np.where(u < 1.0, peak[s] * np.sin(np.pi * np.clip(u, 0.0, 1.0)) ** 2, 0.0)

    worst = 0.0
    for b, n in enumerate(lens):
        phase = np.arange(n) / n
        lat = {s: lateral[s](phase) for s in LEGS}
        yaw = hip_yaw(phase)
        out = np.empty((n, ja.shape[2]))
        for t in range(n):
            targets = {s: np.array([stand[s][0], lat[s][t, 0], stand[s][2] + lift(s, phase[t]), 0.0, lat[s][t, 1]])
                       for s in LEGS}
            init = out[t - 1].copy() if t else DEFAULT.copy()  # warm start from the previous frame
            init[HIP_YAW] = yaw[t]
            init[UPPER] = upper
            out[t], e = ik.solve(init, targets)
            if e > 1e-3:
                print(f"bin {b} frame {t}: IK error {e:.3f}")
            worst = max(worst, e)
        ja[b, :n] = out
        jv[b, :n] = (np.roll(out, -1, 0) - np.roll(out, 1, 0)) / (2 * 0.02)
        root[b, :, 0] = root[b, 0, 0]
    out = {k: z[k] for k in z.files}
    out["joint_angles_resampled"], out["joint_velocities_resampled"], out["root_state_resampled"] = ja, jv, root
    np.savez(a.out, **out)
    print(f"wrote {a.out}: {len(lens)} bins, lift scale {a.lift_scale}, worst IK error {worst:.1e}")


if __name__ == "__main__":
    main()
