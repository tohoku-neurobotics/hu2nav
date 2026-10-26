"""Single-cycle, left/right symmetric version of a multi-cycle looping reference, e.g. modified_mummy_walk.npz.

The frequency bins of the input are time scalings of one loop of `cycles` gait cycles (Unitree RL Gym joint order,
50 Hz frames). From the longest bin:
  1. cycle averaging: the loop is cut at the left knee flexion peaks and every cycle is time-warped piecewise
     linearly so that its left knee peak lands at phase 0 and its right knee peak at phase 0.5, then the cycles are
     averaged (cycle lengths and the left/right timing vary, so averaging at a fixed period would blur them); the mean
     cycle is smoothed to `harmonics` Fourier harmonics;
  2. symmetrization: q(t) <- (q(t) + M q(t + T/2)) / 2 (M: left/right swap with roll and yaw joints negated, as in
     make_wide_walk_reference.py), so the right leg repeats the mirrored left leg half a cycle later.
Every output bin is one such cycle of round(n / cycles) frames, n the input bin length. Joint velocities are
recomputed. Root states are rebuilt for one cycle (x advancing at the loop's mean speed, y, roll, pitch and yaw zero);
MotionPrim does not use them, the MuJoCo playback does.

usage: python scripts_loco/make_symmetric_reference.py <in.npz> <out.npz> [--cycles 5] [--harmonics 10]
"""
import argparse

import numpy as np

from make_wide_walk_reference import mirror

DT = 0.02
L_KNEE, R_KNEE = 3, 9
SAMPLES = 400  # samples per time-warped cycle


def circular_interp(q, t):
    """q at fractional frame indices t of a periodic sequence."""
    n = len(q)
    t = np.mod(t, n)
    i0 = np.floor(t).astype(int)
    a = (t - i0)[:, None]
    return (1 - a) * q[i0] + a * q[(i0 + 1) % n]


def cycle_starts(q, cycles):
    """Frames of the `cycles` left knee flexion peaks of a periodic loop, one per cycle."""
    n = len(q)
    knee = q[:, L_KNEE]
    starts, period = [], n / cycles
    first = int(np.argmax(knee[: int(round(period))]))
    for c in range(cycles):
        centre = first + c * period
        window = np.arange(int(round(centre - 0.3 * period)), int(round(centre + 0.3 * period)) + 1)
        starts.append(window[np.argmax(knee[window % n])])
    return np.array(starts)


def warp(q, start, end):
    """Cycle [start, end) of a loop resampled to SAMPLES, with its right knee peak moved to phase 0.5; returns the
    cycle and the original phase of that peak."""
    frames = np.arange(start, end)
    mid = frames[np.argmax(q[frames % len(q), R_KNEE])]
    phase = np.arange(SAMPLES) / SAMPLES
    t = np.where(phase < 0.5, start + (mid - start) * phase / 0.5, mid + (end - mid) * (phase - 0.5) / 0.5)
    return circular_interp(q, t), (mid - start) / (end - start)


def mean_cycle(q, cycles):
    """[SAMPLES, joints] mean of the time-warped cycles, the rms spread of the cycles around it, the cycle lengths and
    the original phases of the right knee peaks."""
    starts = cycle_starts(q, cycles)
    ends = np.append(starts[1:], starts[0] + len(q))
    warped, mids = zip(*(warp(q, s, e) for s, e in zip(starts, ends)))
    warped = np.stack(warped)
    mean = warped.mean(0)
    return mean, np.sqrt(np.mean((warped - mean) ** 2)), ends - starts, np.array(mids)


def fourier(cycle, harmonics):
    return np.fft.rfft(cycle, axis=0)[: harmonics + 1] / len(cycle)


def symmetrize(c):
    """(q(t) + M q(t + T/2)) / 2 in the Fourier domain: the half cycle shift multiplies harmonic k by (-1)^k."""
    sign = (-1.0) ** np.arange(len(c))[:, None]
    return 0.5 * (c + mirror(c.real) * sign + 1j * mirror(c.imag) * sign)


def evaluate(c, n):
    """One cycle of n frames from the rfft coefficients of a real signal."""
    phase = 2 * np.pi * np.outer(np.arange(n) / n, np.arange(len(c)))
    w = np.full(len(c), 2.0)
    w[0] = 1.0
    return (np.cos(phase) * w) @ c.real - (np.sin(phase) * w) @ c.imag


def main():
    p = argparse.ArgumentParser()
    p.add_argument("inp")
    p.add_argument("out")
    p.add_argument("--cycles", type=int, default=5, help="gait cycles in each loop of the input")
    p.add_argument("--harmonics", type=int, default=10, help="harmonics kept per gait cycle")
    a = p.parse_args()
    z = np.load(a.inp)
    lens = z["length_resampled"].astype(int)
    longest = int(np.argmax(lens))
    q = z["joint_angles_resampled"][longest, : lens[longest]].astype(np.float64)
    cycle, spread, cycle_lens, mids = mean_cycle(q, a.cycles)
    smooth = evaluate(fourier(cycle, a.harmonics), SAMPLES)
    c = symmetrize(fourier(cycle, a.harmonics))

    m = np.round(lens / a.cycles).astype(int)
    num_bins, num_joints = len(lens), q.shape[1]
    ja = np.zeros((num_bins, m.max(), num_joints))
    jv = np.zeros_like(ja)
    rs = np.zeros((num_bins, m.max(), 6))
    for b, n in enumerate(lens):
        qs = evaluate(c, m[b])
        ja[b, : m[b]] = qs
        jv[b, : m[b]] = (np.roll(qs, -1, 0) - np.roll(qs, 1, 0)) / (2 * DT)
        root = z["root_state_resampled"][b, :n]
        speed = (root[-1, 0] - root[0, 0]) / ((n - 1) * DT)
        rs[b, : m[b], 0] = speed * DT * np.arange(m[b])
        rs[b, : m[b], 2] = root[:, 2].mean()
    np.savez(a.out, joint_angles_resampled=ja, joint_velocities_resampled=jv, root_state_resampled=rs,
             length_resampled=m.astype(np.float64))
    print(f"wrote {a.out}: {num_bins} bins, cycle lengths {m.min()}-{m.max()} frames (middle {m[num_bins // 2]})")
    print(f"input cycles (bin {longest}): lengths {cycle_lens.tolist()} frames, right knee peak at phase "
          f"{np.round(mids, 2).tolist()} (moved to 0.5), rms spread around the mean cycle "
          f"{spread:.3f} rad; smoothing to {a.harmonics} harmonics changes it by at most "
          f"{np.abs(smooth - cycle).max():.3f} rad")


if __name__ == "__main__":
    main()
