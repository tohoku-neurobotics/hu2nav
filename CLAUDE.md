# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Hierarchical RL for human-aware Unitree G1 humanoid navigation over uneven terrain. A **navigation policy** (0.2 s period, outputs linear/angular velocity) runs on a lightweight 2D crowd simulator; it commands a **locomotion policy** (0.02 s period) running in Isaac Lab. The two are coupled step-by-step in the top-level training/play scripts.

There is no test suite or linter; "testing" means running training/play scripts. `humanoid_yang/` is an untracked copy of an older snapshot of this repo — ignore it unless told otherwise.

## Setup

```bash
pip install stable-baselines3[extra]
python -m pip install -e source/humanoid      # Isaac Lab extension: registers gym tasks via `import humanoid.tasks`
pip install -e .                              # makes environment/, policy/, learn/, ... importable
cd C_library && python setup.py build_ext --inplace   # Cython LiDAR raycaster, required by environment/env.py
```

Also needed: Python-RVO2 (ORCA) and PySocialForce (SFM) for human motion; Isaac Lab + `rsl-rl-lib>=3.0.1`. The G1 USD model and reference motion data are gitignored and must be downloaded into `source/humanoid/humanoid/robots/g1_usd` and `source/humanoid/humanoid/references`. Absolute paths to these are hardcoded in `modules/motion_prim.py` (`motion_data_dir`) and `source/humanoid/humanoid/robots/unitree.py` (`UNITREE_MODEL_DIR`).

## Training pipeline (run from repo root)

1. Locomotion teacher (privileged terrain maps):
   `python scripts_loco/rsl_rl/train.py --headless --max_iterations 12000 --task VAIMP-v0`
2. Locomotion student distillation (set `teacher_load_run`/`teacher_load_checkpoint` in `scripts_loco/rsl_rl/train.py` first):
   `python scripts_loco/rsl_rl/train.py --headless --task VAIMP-Distill-v0`
   The deployed gaits are the speed-blend pair (walk and run gaits that also turn in place; the narrow walk's feet collide on hardware when it rotates in place, and a separate rotation policy was tried and dropped): same two stages with `--task VAIMP-WalkBlend-v0` then `--task VAIMP-WalkBlend-Distill-v0 --teacher_checkpoint <teacher .pt>` (walk), and `VAIMP-RunBlend-v0` / `VAIMP-RunBlend-Distill-v0` (run). References `resampled_walkslow_loop_wide_blend_taper_armfix.npz` and `modified_run-hug_blend.npz` are built by `scripts_loco/make_speed_blend_reference.py` (slow speed bins step in place at a natural cadence instead of stretching the cycle) and `scripts_loco/fix_reference_arms.py` (constant reference arms; moving arms made the student's arm targets chatter on hardware). The cfgs are deliberately the plain `VAIMPEnvCfg` recipe plus the reference swap; the run teacher additionally raises the feet contact-force penalty (scale and clip in `VAIMPRunBlendEnvCfg`) for quieter landings. `scripts_loco/rsl_rl/play_teacher.py --script turn_full|nav_full` prints per-segment gait statistics (contact-force peaks, lift, feet lateral distance) and records video with `--video`; `--student` plays distillation checkpoints.
3. Navigation pre-training on the 2D crowd sim only (no Isaac): `python scripts_nav/train.py` → `logs/run_xxx/crowd_navigation_lidar/`
4. Hierarchical training (nav policy trained on top of the frozen distilled loco policy in Isaac): `python train.py --headless` (default task `VAIMP-Nav-Distill-v0`) → `logs/nav/asymmetric_rl/`. `train_lidar.py` is the LiDAR-only ablation (→ `logs/nav/humanoid_lidar/`). `co_train.py` is an older variant.

Evaluation/visualization: `play.py`, `play_lidar.py`, `play_lidar_dwa.py` (DWA baseline), `play_all.py`, `visualize_play.py`, `scripts_nav/play.py`, `replay_episode*.py`, `statistic_results.py`.

**Checkpoint paths are hardcoded** (run timestamp + `model_N.pt`) inside each train/play script (e.g. `teacher_student_load_run`, `nav_warm_start_path`, `loco_path`), not passed via CLI. Update them when switching runs. `unified_policy_learning.txt` and `log_training_*.txt` are result notes/logs.

## Architecture

- **Isaac Lab tasks** — `source/humanoid/humanoid/tasks/direct/humanoid/`. `__init__.py` registers gym IDs pairing an env cfg with an RSL-RL agent cfg (`agents/`). The main family is `VAIMP-*` (`vaimp_env.py` / `vaimp_env_cfg.py`): `VAIMP-v0` teacher, `VAIMP-Distill-v0` student, `VAIMP-Nav-*` variants used under navigation. `G1Rough-*`, `Isaac-Velocity-Rough-G1-*` are older/baseline tasks. Motion-prior imitation uses `modules/motion_prim.py`.
- **Loco runners** — `learn/runners/` (`OnPolicyRunnerLoco`, `DistillationRunnerLoco`) and `learn/env_wrapper/LocoEnvWrapper` adapt RSL-RL for use inside the hierarchical loop (the loco env also returns `extras['robot_pose']`).
- **Crowd sim** — `environment/env.py::CrowdSim` (gymnasium, numpy, CPU): humans driven by ORCA/SFM (`policy/orca.py`, `policy/sfm.py`), static obstacles, 1800-beam LiDAR via `C_library`, 6-frame stack. Observations dict: `lidar`, `goal_action`, `robot`, `obstacles`. Rewards/termination (success, collision, out_area, timeout, fall) live in `step()`. `env_wrapper.MultiEnvManager` vectorizes it. `env_for_generalization.py`, `env_for_visualization.py`, `env_with_replay.py` are forked copies for eval — changes to `env.py` usually need mirroring there.
- **Two nav policy packages**:
  - `policy_nav/` — standalone nav policies for crowd-sim-only pre-training (`*_lidar`, `*_human`, default variants for ablations).
  - `policy/` — humanoid-aware nav policies used in the hierarchical loop; actor takes the loco observation + loco student hidden state (`humanoid` input) in addition to LiDAR/goal; the critic is asymmetric (uses privileged obstacle states via `EncoderObstacles` + a decoder/autoencoder loss). Pre-trained `policy_nav` checkpoints are loaded as warm start via `load_warm_start`.
- **Coupling loop** (`train.py` and play scripts): each nav step, the nav action `[v, ω]` is expanded to `[v, 0, ω]` and written directly into loco observation slices (`obs['policy'][:, 52:55]`, `obs['critic'][:, 55:58]`); loco runs `N_LOCO` steps; the resulting Isaac robot pose is converted to the crowd-sim frame (`quadruped_w_2_init`, `OFFSET_X`) and fed back to `CrowdSim.step()` as a 7-dim "action" (measured v, ω, x, y, yaw, terminated, truncated). Resets propagate between the two envs. Changing the loco observation layout breaks these hardcoded indices.
