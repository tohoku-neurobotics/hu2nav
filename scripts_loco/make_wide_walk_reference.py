"""Wide-stance, left/right symmetric version of the walkslow_loop reference.

Every frequency bin of resampled_walkslow_loop_reduce.npz (one gait cycle, Unitree RL Gym joint order) is changed by
  1. symmetrization: q(t) <- (q(t) + M q(t + T/2)) / 2, M = left/right swap with roll and yaw joints negated, so the right
     leg repeats the mirrored left leg half a cycle later;
  2. stance width: hip roll abduction +d (left) / -d (right), ankle roll -d / +d so the soles stay level;
  3. toe-out: the mean hip yaw is set to +-toe (left +, right -) keeping the oscillation.
Joint velocities are recomputed (50 Hz frames); root states are copied unchanged (unused by MotionPrim).

usage: make_wide_walk.py <in.npz> <out.npz> --hip_roll_deg 7 --toe_deg 3
"""
import argparse

import numpy as np

# Unitree RL Gym order
LEFT = list(range(0, 6)) + list(range(13, 18))
RIGHT = list(range(6, 12)) + list(range(18, 23))
NEGATE = [1, 2, 5, 7, 8, 11, 12, 14, 15, 17, 19, 20, 22]  # hip roll/yaw, ankle roll, waist yaw, shoulder roll/yaw, wrist roll
L_HIP_ROLL, L_HIP_YAW, L_ANKLE_ROLL, R_HIP_ROLL, R_HIP_YAW, R_ANKLE_ROLL = 1, 2, 5, 7, 8, 11


def mirror(q):
    m = q.copy()
    m[..., LEFT], m[..., RIGHT] = q[..., RIGHT], q[..., LEFT]
    m[..., NEGATE] *= -1
    return m


def periodic_shift(q, shift):
    """q(t + shift) for a periodic sequence of n frames, fractional shift by linear interpolation."""
    n = len(q)
    t = (np.arange(n) + shift) % n
    i0 = np.floor(t).astype(int)
    a = (t - i0)[:, None]
    return (1 - a) * q[i0] + a * q[(i0 + 1) % n]


def transform(q, d, toe):
    n = len(q)
    q = 0.5 * (q + mirror(periodic_shift(q, n / 2)))
    q[:, L_HIP_ROLL] += d
    q[:, R_HIP_ROLL] -= d
    q[:, L_ANKLE_ROLL] -= d
    q[:, R_ANKLE_ROLL] += d
    q[:, L_HIP_YAW] += toe - q[:, L_HIP_YAW].mean()
    q[:, R_HIP_YAW] += -toe - q[:, R_HIP_YAW].mean()
    return q


def main():
    p = argparse.ArgumentParser()
    p.add_argument("inp")
    p.add_argument("out")
    p.add_argument("--hip_roll_deg", type=float, default=7.0)
    p.add_argument("--toe_deg", type=float, default=3.0)
    a = p.parse_args()
    z = np.load(a.inp)
    ja = z["joint_angles_resampled"].copy()
    jv = z["joint_velocities_resampled"].copy()
    lens = z["length_resampled"].astype(int)
    d, toe = np.radians(a.hip_roll_deg), np.radians(a.toe_deg)
    for b, n in enumerate(lens):
        q = transform(ja[b, :n].astype(np.float64), d, toe)
        ja[b, :n] = q
        jv[b, :n] = (np.roll(q, -1, 0) - np.roll(q, 1, 0)) / (2 * 0.02)
    out = {k: z[k] for k in z.files}
    out["joint_angles_resampled"], out["joint_velocities_resampled"] = ja, jv
    np.savez(a.out, **out)
    print(f"wrote {a.out}: hip roll +-{a.hip_roll_deg} deg, toe-out {a.toe_deg} deg, {len(lens)} bins")


if __name__ == "__main__":
    main()
