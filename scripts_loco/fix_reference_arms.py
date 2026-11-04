"""Hold the arm joints of a reference npz at a constant pose, like the run-hug reference.

The walk blend swings the arms up to ~36 deg peak-to-peak (shoulder yaw) at walking speeds, and the 25 Hz target
chatter measured on the G1 hardware (2026-10-30) is arm-dominated: a policy trained to use its arms keeps using
them for high-frequency balance corrections, which limit-cycles under the real loop's latency. The run-hug
reference holds the arms perfectly still at every speed and its student chatters far less, so this script does the
same to any reference: every arm column is set to the in-place anchor's constant arm pose (the gait's mean arm
pose, which make_speed_blend_reference.py already uses for the slowest bin) and the arm velocities are zeroed.

Usage:
    python scripts_loco/fix_reference_arms.py \
        source/humanoid/humanoid/references/resampled_walkslow_loop_wide_blend_taper.npz \
        source/humanoid/humanoid/references/resampled_walkslow_loop_wide_blend_taper_armfix.npz
"""

import argparse

import numpy as np

# Unitree RL Gym joint order (see make_step_in_place_reference.py): 0-11 legs, 12 waist_yaw, 13-22 arms
ARMS = list(range(13, 23))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src")
    p.add_argument("dst")
    args = p.parse_args()

    z = dict(np.load(args.src))
    ja, jv, length = z["joint_angles_resampled"], z["joint_velocities_resampled"], z["length_resampled"].astype(int)

    # the slowest bin is the in-place anchor whose arms are already constant at the gait's mean pose
    anchor = ja[-1, : length[-1]][:, ARMS]
    spread = np.degrees(anchor.max(0) - anchor.min(0)).max()
    assert spread < 1.0, f"slowest bin's arms move {spread:.1f} deg p2p; expected the constant in-place anchor"
    arm_pose = anchor.mean(axis=0)

    before = max(np.degrees(np.ptp(ja[b, : length[b]][:, ARMS], axis=0)).max() for b in range(ja.shape[0]))
    ja[:, :, ARMS] = arm_pose
    jv[:, :, ARMS] = 0.0
    z["joint_angles_resampled"], z["joint_velocities_resampled"] = ja, jv
    np.savez(args.dst, **z)

    print(f"arm pose held at {np.round(arm_pose, 3)} rad")
    print(f"worst arm peak-to-peak across bins: {before:.1f} deg -> 0.0 deg; wrote {args.dst}")


if __name__ == "__main__":
    main()
