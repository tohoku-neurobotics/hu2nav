"""Raise the swing foot of a single-cycle, left/right symmetric reference, e.g. resampled_mummy_walk_sym.npz.

The mummy walk lifts the swing foot at most about 4 cm and puts it down while it still moves forward, so policies
imitating it drag their feet. Over the swing of each leg (the phases where the foot moves forward relative to the
pelvis, from the middle frequency bin) the leg is shortened by a smooth bump a(phase) = A sin^2: hip pitch -a, knee
+2a, ankle pitch -a, which keeps the foot pitch (the sum of the three) and, for equal thigh and shank lengths, roughly
its fore-aft position. A is found by bisection so that the swing foot peaks `--clearance` above the stance foot with
the pelvis level (MuJoCo forward kinematics of the G1 23-dof model). The right leg gets the same bump half a cycle
later, so a symmetric input stays symmetric. Every bin is one cycle; joint velocities are recomputed; root states are
copied.

usage: python scripts_loco/make_raised_swing_reference.py <in.npz> <out.npz> [--clearance 0.08]
(MuJoCo is needed, e.g. the mujoco_sim2sim env python)
"""
import argparse

import mujoco
import numpy as np

from visualize_reference_mujoco import ORDER, SCENE

DT = 0.02
LEGS = {"left": (0, 3, 4), "right": (6, 9, 10)}  # hip pitch, knee, ankle pitch indices (Unitree RL Gym order)


class Kinematics:
    def __init__(self):
        self.m = mujoco.MjModel.from_xml_path(SCENE)
        self.d = mujoco.MjData(self.m)
        self.qadr = [self.m.joint(n + "_joint").qposadr[0] for n in ORDER]
        sphere = mujoco.mjtGeom.mjGEOM_SPHERE
        self.geoms = {s: [g for g in range(self.m.ngeom) if f"{s}_ankle_roll" in self.m.body(self.m.geom_bodyid[g]).name
                          and self.m.geom_type[g] == sphere] for s in LEGS}
        self.bodies = {s: self.m.body(f"{s}_ankle_roll_link").id for s in LEGS}

    def feet(self, q):
        """[frames, 2] sole heights and [frames, 2] ankle x of left, right with the pelvis fixed and level."""
        h, x = np.zeros((len(q), 2)), np.zeros((len(q), 2))
        for t in range(len(q)):
            self.d.qpos[:] = 0.0
            self.d.qpos[2], self.d.qpos[3] = 1.0, 1.0
            self.d.qpos[self.qadr] = q[t]
            mujoco.mj_kinematics(self.m, self.d)
            for i, s in enumerate(LEGS):
                h[t, i] = min(self.d.geom_xpos[g][2] - self.m.geom_size[g][0] for g in self.geoms[s])
                x[t, i] = self.d.xpos[self.bodies[s]][0]
        return h, x


def swing_window(x_left):
    """(start, length) in phase of the longest circular run where the left foot moves forward."""
    n = len(x_left)
    fwd = np.roll(x_left, -1) - np.roll(x_left, 1) > 0.0
    k = int(np.argmin(fwd))  # a backward frame: runs do not wrap past it
    order = (np.arange(n) + k) % n
    best, run_start, run = (0, 0), None, 0
    for i, idx in enumerate(order):
        if fwd[idx]:
            run_start = idx if run == 0 else run_start
            run += 1
            best = max(best, (run, run_start))
        else:
            run = 0
    return best[1] / n, best[0] / n


def bump(phase, start, length):
    u = np.mod(phase - start, 1.0) / length
    return np.where(u < 1.0, np.sin(np.pi * np.clip(u, 0.0, 1.0)) ** 2, 0.0)


def raise_swing(q, amplitude, start, length):
    phase = np.arange(len(q)) / len(q)
    out = q.copy()
    for side, offset in (("left", 0.0), ("right", 0.5)):
        a = amplitude * bump(phase - offset, start, length)
        hip, knee, ankle = LEGS[side]
        out[:, hip] -= a
        out[:, knee] += 2.0 * a
        out[:, ankle] -= a
    return out


def clearance(kin, q):
    h, _ = kin.feet(q)
    rel = h - h.min(1, keepdims=True)
    return rel.max(0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("inp")
    p.add_argument("out")
    p.add_argument("--clearance", type=float, default=0.08, help="peak swing foot height above the stance foot (m)")
    a = p.parse_args()
    z = np.load(a.inp)
    lens = z["length_resampled"].astype(int)
    mid = len(lens) // 2
    kin = Kinematics()
    q_mid = z["joint_angles_resampled"][mid, : lens[mid]].astype(np.float64)
    _, x = kin.feet(q_mid)
    start, length = swing_window(x[:, 0])

    lo, hi = 0.0, 0.5
    for _ in range(30):
        amp = 0.5 * (lo + hi)
        lo, hi = (amp, hi) if clearance(kin, raise_swing(q_mid, amp, start, length)).min() < a.clearance else (lo, amp)
    amp = 0.5 * (lo + hi)

    ja = np.zeros_like(z["joint_angles_resampled"])
    jv = np.zeros_like(ja)
    for b, n in enumerate(lens):
        qs = raise_swing(z["joint_angles_resampled"][b, :n].astype(np.float64), amp, start, length)
        ja[b, :n] = qs
        jv[b, :n] = (np.roll(qs, -1, 0) - np.roll(qs, 1, 0)) / (2 * DT)
    np.savez(a.out, joint_angles_resampled=ja, joint_velocities_resampled=jv,
             root_state_resampled=z["root_state_resampled"], length_resampled=z["length_resampled"])
    before, after = clearance(kin, q_mid), clearance(kin, ja[mid, : lens[mid]])
    print(f"wrote {a.out}: left swing phase {start:.2f} + {length:.2f}, bump amplitude {amp:.3f} rad (knee +{2 * amp:.3f}), "
          f"peak swing clearance L/R {before[0] * 100:.1f}/{before[1] * 100:.1f} -> {after[0] * 100:.1f}/{after[1] * 100:.1f} cm")


if __name__ == "__main__":
    main()
