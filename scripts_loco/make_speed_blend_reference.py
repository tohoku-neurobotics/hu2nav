"""Rebuild the slow half of a reference's frequency bins by amplitude blending instead of time stretching.

The frequency bins of a resampled reference are time scalings of one loop: the slow bins stretch the whole cycle, so
the foot air time grows with 1/speed (the wide walk's slowest bin is a 2.28 s cycle, 0.63 m/s — below that there is no
reference at all, and turning in place has no stepping reference). This script keeps the fast half (bins up to the
native one) unchanged and replaces every slower bin by a blend at the NATIVE cadence:

    q_bin(phase) = alpha * q_gait(phase) + (1 - alpha) * q_inplace(phase),   alpha = v_bin / v_native

with v_bin falling linearly from the native speed to 0 at the last bin. q_inplace is a step-in-place anchor built from
the gait itself by leg IK on the G1 MuJoCo model (as make_step_in_place_reference.py): the fore-aft foot sweep is
removed (feet held at the standing pose fore-aft), while the gait's lateral weight shift, sole roll, hip yaw (toe-out)
and its own sole clearance profile (lift_scale times, low-passed to --harmonics Fourier harmonics so multi-stride
loops keep every swing) are kept at the native cycle length; waist and arms are held at their mean. So the slow bins
step in place with the gait's timing: the air time never exceeds the native swing time, the speed axis reaches 0 m/s,
and the slowest bins are a stepping base for turning in place (the rotation command needs stepping even at zero
forward speed). `feet_clearance_phase` is recomputed as the pointwise minimum over the blend (alpha 0, 0.5, 1), so the
swing-reference reward stays achievable at every speed.

--inplace_len quickens the slow bins' cadence on top of the blend: their cycle length tapers linearly from the native
one down to this many frames at the last bin (rounded to even, keeping the half-cycle mirror symmetry exact). A slow
clip's native cadence is too slow to balance in place: the 2026-10-27 walk teacher against a 1.52 s in-place cycle
stepped at twice the reference cadence when turning (mincing double-taps), while the run blend, whose native cycle is
0.79 s, turns cleanly. 40 frames = 0.80 s cycle matches the run's proven in-place cadence.

usage (MuJoCo needed, e.g. the mujoco_sim2sim env python):
  python scripts_loco/make_speed_blend_reference.py \
      source/humanoid/humanoid/references/resampled_walkslow_loop_wide.npz \
      source/humanoid/humanoid/references/resampled_walkslow_loop_wide_blend.npz \
      --native_speed 0.9429 --lift_scale 1.3
  python scripts_loco/make_speed_blend_reference.py \
      source/humanoid/humanoid/references/resampled_walkslow_loop_wide.npz \
      source/humanoid/humanoid/references/resampled_walkslow_loop_wide_blend_taper.npz \
      --native_speed 0.9429 --lift_scale 1.3 --clearance_from_anchor --inplace_len 40
  python scripts_loco/make_speed_blend_reference.py \
      source/humanoid/humanoid/references/modified_run-hug.npz \
      source/humanoid/humanoid/references/modified_run-hug_blend.npz --native_speed 1.6 --harmonics 10
"""
import argparse

import numpy as np

from make_step_in_place_reference import DEFAULT, HIP_YAW, LEGS, UPPER, LegIK, lowpass


def gait_features(ik, q_loop, harmonics):
    """Phase functions of the loop: per-leg (lateral, sole roll), sole clearance, hip yaw; plus the mean upper body."""
    feats, clear = {s: [] for s in LEGS}, {s: [] for s in LEGS}
    for qt in q_loop:
        f, h = ik.feet(qt), ik.sole_heights(qt)
        for s in LEGS:
            feats[s].append(f[s][[1, 4]])
            clear[s].append(h[s] - min(h.values()))
    lateral = {s: lowpass(np.array(feats[s]), harmonics) for s in LEGS}
    clearance = {s: lowpass(np.array(clear[s]), harmonics) for s in LEGS}
    return lateral, clearance, lowpass(q_loop[:, HIP_YAW], harmonics), q_loop[:, UPPER].mean(axis=0)


def step_in_place_anchor(ik, q_loop, harmonics, lift_scale):
    """The loop with the fore-aft foot sweep removed by IK: in-place stepping at the loop's cadence."""
    lateral, clearance, hip_yaw, upper = gait_features(ik, q_loop, harmonics)
    stand = ik.feet(DEFAULT)
    n = len(q_loop)
    phase = np.arange(n) / n
    lat = {s: lateral[s](phase) for s in LEGS}
    lift = {s: lift_scale * np.clip(clearance[s](phase), 0.0, None).reshape(-1) for s in LEGS}
    yaw = hip_yaw(phase)
    out = np.empty_like(q_loop)
    worst = 0.0
    for t in range(n):
        targets = {s: np.array([stand[s][0], lat[s][t, 0], stand[s][2] + lift[s][t], 0.0, lat[s][t, 1]])
                   for s in LEGS}
        init = out[t - 1].copy() if t else DEFAULT.copy()
        init[HIP_YAW] = yaw[t]
        init[UPPER] = upper
        out[t], e = ik.solve(init, targets)
        worst = max(worst, e)
    return out, worst


def swing_stats(ik, q_loop, cycle_s, threshold=0.01):
    """Longest air time (s) and peak clearance (m) over both feet, and the fore-aft ankle sweep (m)."""
    h = np.array([[v for v in ik.sole_heights(qt).values()] for qt in q_loop])
    x = np.array([[ik.feet(qt)[s][0] for s in LEGS] for qt in q_loop])
    h = h - h.min(axis=1, keepdims=True)
    n = len(q_loop)
    air = 0
    for i in range(2):
        up = np.concatenate([h[:, i] > threshold] * 2)
        run, best = 0, 0
        for u in up:
            run = run + 1 if u else 0
            best = max(best, min(run, n))
        air = max(air, best)
    return air / n * cycle_s, h.max(), x.max(axis=0) - x.min(axis=0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("inp")
    p.add_argument("out")
    p.add_argument("--native_speed", type=float, required=True, help="speed of the native (middle) bin, m/s")
    p.add_argument("--lift_scale", type=float, default=1.0, help="scale of the gait's sole clearance in the anchor")
    p.add_argument("--harmonics", type=int, default=6, help="Fourier harmonics kept of the gait's phase features")
    p.add_argument("--clearance_samples", type=int, default=200)
    p.add_argument("--inplace_len", type=int, default=None,
                   help="cycle length (frames) of the last bin: the slow bins' cadence tapers linearly from the "
                        "native length to this (default: keep the native cadence)")
    p.add_argument("--clearance_from_anchor", action="store_true",
                   help="feet_clearance_phase from the step-in-place anchor (alpha 0) instead of the pointwise minimum "
                        "over the blend: the full stepping demand for the swing-reference reward (the minimum proved "
                        "too lenient: the pivot foot never lifted when turning in place)")
    a = p.parse_args()

    z = dict(np.load(a.inp))
    ja, jv, root = z["joint_angles_resampled"], z["joint_velocities_resampled"], z["root_state_resampled"]
    lens = z["length_resampled"].astype(int)
    mid = len(lens) // 2
    n = lens[mid]
    gait = ja[mid, :n].astype(np.float64)
    dt = 0.02

    ik = LegIK()
    anchor, worst = step_in_place_anchor(ik, gait, a.harmonics, a.lift_scale)
    print(f"anchor: {n} frames at the native cadence ({n * dt:.2f} s cycle), worst IK error {worst:.1e}")

    old_cycle = lens[-1] * dt
    old_air, _, old_sweep = swing_stats(ik, ja[len(lens) - 1, : lens[-1]].astype(np.float64), old_cycle)
    phase_src = np.arange(n) / n
    for k in range(mid + 1, len(lens)):
        alpha = (len(lens) - 1 - k) / (len(lens) - 1 - mid)
        q = alpha * gait + (1 - alpha) * anchor
        nk = n
        if a.inplace_len is not None:
            nk = n + (a.inplace_len - n) * (k - mid) / (len(lens) - 1 - mid)
            nk = max(2, int(round(nk / 2)) * 2)  # even: phase + 0.5 lands on a frame (half-cycle mirror symmetry)
            phase_dst = np.arange(nk) / nk
            q = np.stack([np.interp(phase_dst, phase_src, q[:, j], period=1.0) for j in range(q.shape[1])], axis=1)
        ja[k] = 0.0
        jv[k] = 0.0
        ja[k, :nk] = q
        jv[k, :nk] = (np.roll(q, -1, 0) - np.roll(q, 1, 0)) / (2 * dt)
        root[k] = root[mid]  # unused by MotionPrim; the native bin's, with the x advance scaled to the bin's speed
        root[k, :nk, 0] = root[mid, 0, 0] + alpha * (np.interp(np.arange(nk) / nk * n, np.arange(n),
                                                               root[mid, :n, 0]) - root[mid, 0, 0])
        lens[k] = nk
    z["length_resampled"] = lens.astype(z["length_resampled"].dtype)

    # the swing-reference target: pointwise minimum of the blend's clearance so it is achievable at every speed
    grid = np.arange(a.clearance_samples) / a.clearance_samples
    phase = np.arange(n) / n
    per_alpha = []
    for alpha in (0.0, 0.5, 1.0):
        q = alpha * gait + (1 - alpha) * anchor
        h = np.array([[v for v in ik.sole_heights(qt).values()] for qt in q])
        h = h - h.min(axis=1, keepdims=True)
        per_alpha.append(np.stack([np.interp(grid, phase, h[:, i], period=1.0) for i in range(2)], axis=1))
    z["feet_clearance_phase"] = per_alpha[0] if a.clearance_from_anchor else np.min(per_alpha, axis=0)

    np.savez(a.out, **z)

    v = lambda k: a.native_speed * (n / lens[k] if k <= mid else (len(lens) - 1 - k) / (len(lens) - 1 - mid))
    print(f"wrote {a.out}: speeds {v(len(lens) - 1):.2f}-{v(0):.2f} m/s "
          f"(was {a.native_speed * n / lens[-1]:.2f}-{a.native_speed * n / lens[0]:.2f})")
    print(f"old slowest bin: {old_cycle:.2f} s cycle (time-stretched), air time {old_air:.2f} s, "
          f"fore-aft sweep L/R {old_sweep[0]:.2f}/{old_sweep[1]:.2f} m")
    for k in [0, mid, (mid + len(lens)) // 2, len(lens) - 1]:
        air, peak, sweep = swing_stats(ik, ja[k, : lens[k]].astype(np.float64), lens[k] * dt)
        print(f"bin {k:3d}: {v(k):.2f} m/s, cycle {lens[k] * dt:.2f} s, air time {air:.2f} s, "
              f"peak clearance {100 * peak:.1f} cm, fore-aft sweep L/R {sweep[0]:.2f}/{sweep[1]:.2f} m")
    c = z["feet_clearance_phase"]
    print(f"feet_clearance_phase: peak L/R {100 * c[:, 0].max():.1f}/{100 * c[:, 1].max():.1f} cm, "
          f"a foot above 2 cm {100 * np.mean(c.max(1) > 0.02):.0f}% of the loop")


if __name__ == "__main__":
    main()
