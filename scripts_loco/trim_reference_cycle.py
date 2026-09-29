"""Cut a multi-stride resampled reference down to one gait cycle (left + right step).

The cycle starts in double support right before a left swing (from the FK swing schedule at the
nominal frequency bin) and its length is chosen near the leg-joint autocorrelation period so that
the loop closes best. The remaining closure error is spread linearly over the cycle. Every frequency
bin is cut at the same relative start/length, since bins are time-resampled copies of one motion.

    python scripts_loco/trim_reference_cycle.py \
        --src source/humanoid/humanoid/references/modified_run-hug.npz \
        --dst source/humanoid/humanoid/references/modified_run-hug_cycle.npz
"""
import argparse
import os

import numpy as np

from modules.reference_gait import ReferenceRobot, swing_schedule

REFERENCES_DIR = os.path.join(os.path.dirname(__file__), "..", "source", "humanoid", "humanoid", "references")


def leg_period(legs, min_lag, max_lag, min_score=0.5):
    """First autocorrelation peak of the leg joints (one cycle, not a multiple of it)."""
    x = legs - legs.mean(0)
    scores = np.array([
        (x[:-k] * x[k:]).sum() / np.sqrt((x[:-k] ** 2).sum() * (x[k:] ** 2).sum()) for k in range(min_lag, max_lag)
    ])
    for i in range(1, len(scores) - 1):
        if scores[i] > min_score and scores[i] >= scores[i - 1] and scores[i] >= scores[i + 1]:
            return min_lag + i
    return min_lag + int(np.argmax(scores))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", required=True)
    parser.add_argument("--dst", required=True)
    parser.add_argument("--robot", default=os.path.join(REFERENCES_DIR, "robot_23dof.json"))
    parser.add_argument("--lift_threshold", type=float, default=0.015)
    parser.add_argument("--period_search", type=int, default=4, help="+- frames around the autocorrelation period")
    args = parser.parse_args()

    data = dict(np.load(args.src))
    lengths = data["length_resampled"].astype(int)
    nominal = (len(lengths) - 1) // 2
    length = lengths[nominal]
    q = data["joint_angles_resampled"][nominal, :length]
    legs = q[:, :12]

    # swing state per frame: 0 double support, 1 left swing, 2 right swing
    swing = swing_schedule(ReferenceRobot(args.robot), q, args.lift_threshold, phase_bins=length)
    state = np.where(swing[:, 0], 1, np.where(swing[:, 1], 2, 0))
    # double-support frames right before a left swing
    starts = [f for f in range(length - 1) if state[f] == 0 and state[f + 1] == 1]

    period = leg_period(legs, 10, length // 2)
    best = None
    for start in starts:
        for p in range(period - args.period_search, period + args.period_search + 1):
            if start + p >= length:
                continue
            # loop closure: pose and velocity continuity at the seam
            error = np.abs(legs[start + p] - legs[start]).max() + np.abs(
                (legs[start + p] - legs[start + p - 1]) - (legs[start + 1] - legs[start])
            ).max()
            if best is None or error < best[0]:
                best = (error, start, p)
    _, start, p = best
    print(f"nominal bin {nominal}: {length} frames, period ~{period}, cycle frames [{start}, {start + p}) "
          f"= {p / 50.0:.2f} s, seam error before correction {np.abs(legs[start + p] - legs[start]).max():.4f} rad")

    num_bins = len(lengths)
    new_lengths = np.zeros(num_bins)
    max_len = int(np.ceil(p * lengths.max() / length)) + 1
    out = {
        "joint_angles_resampled": np.zeros((num_bins, max_len, data["joint_angles_resampled"].shape[-1])),
        "joint_velocities_resampled": np.zeros((num_bins, max_len, data["joint_velocities_resampled"].shape[-1])),
        "root_state_resampled": np.zeros((num_bins, max_len, data["root_state_resampled"].shape[-1])),
    }
    for b in range(num_bins):
        s_b = int(round(start * lengths[b] / length))
        p_b = max(int(round(p * lengths[b] / length)), 2)
        joints = data["joint_angles_resampled"][b, s_b:s_b + p_b + 1].copy()
        # spread the seam error so that frame p_b (= next loop's frame 0) equals frame 0
        ramp = np.linspace(0.0, 1.0, p_b + 1)[:, None]
        joints += ramp * (joints[0] - joints[-1])
        out["joint_angles_resampled"][b, :p_b] = joints[:p_b]
        out["joint_velocities_resampled"][b, :p_b] = data["joint_velocities_resampled"][b, s_b:s_b + p_b]
        out["root_state_resampled"][b, :p_b] = data["root_state_resampled"][b, s_b:s_b + p_b]
        new_lengths[b] = p_b
    out["length_resampled"] = new_lengths

    np.savez(args.dst, **out)
    print(f"saved {args.dst}: lengths bin 0/{nominal}/{num_bins - 1} = "
          f"{int(new_lengths[0])}/{int(new_lengths[nominal])}/{int(new_lengths[-1])} frames")


if __name__ == "__main__":
    main()
