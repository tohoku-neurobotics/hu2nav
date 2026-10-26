"""Add the swing foot clearance of a reference to its npz, for the reference swing reward (feet_swing_reference in
vaimp_env.py).

Key `feet_clearance_phase` [samples, 2]: sole height of the left and right foot above the lower foot over one loop of
the reference (phase 0 to 1), with the pelvis fixed and level, from MuJoCo forward kinematics of the G1 23-dof model.
The frequency bins of a reference are time scalings of the same loop, so the middle bin stands for all of them. All
other keys are kept as they are.

usage: python scripts_loco/add_reference_feet_clearance.py <ref.npz> [<ref.npz> ...] [--samples 200]
(MuJoCo is needed, e.g. the mujoco_sim2sim env python)
"""
import argparse

import numpy as np

from make_raised_swing_reference import Kinematics


def main():
    p = argparse.ArgumentParser()
    p.add_argument("refs", nargs="+")
    p.add_argument("--samples", type=int, default=200)
    a = p.parse_args()
    kin = Kinematics()
    for path in a.refs:
        z = dict(np.load(path))
        lens = z["length_resampled"].astype(int)
        mid = len(lens) // 2
        q = z["joint_angles_resampled"][mid, : lens[mid]].astype(np.float64)
        h, _ = kin.feet(q)
        h = h - h.min(1, keepdims=True)
        phase = np.arange(lens[mid]) / lens[mid]
        grid = np.arange(a.samples) / a.samples
        clearance = np.stack([np.interp(grid, phase, h[:, i], period=1.0) for i in range(2)], axis=1)
        z["feet_clearance_phase"] = clearance
        np.savez(path, **z)
        print(f"{path}: peak clearance L/R {clearance[:, 0].max() * 100:.1f}/{clearance[:, 1].max() * 100:.1f} cm, "
              f"a foot above 2 cm {np.mean(clearance.max(1) > 0.02) * 100:.0f}% of the loop")


if __name__ == "__main__":
    main()
