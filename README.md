# HU2NUT: Human-Aware Humanoid Navigation Over Uneven Terrain via Hierarchical Deep Reinforcement Learning

[Paper (arXiv:2612.12609)](https://arxiv.org/abs/2612.12609) | [Project page](https://tohoku-neurobotics.github.io/hu2nut.github.io/) | [Video](https://youtu.be/n2JmWolG69w)

HU2NUT is a hierarchical deep reinforcement learning framework for human-aware navigation of a
Unitree G1 humanoid over uneven terrain. A high-level **navigation policy** (5 Hz, outputs linear
and angular velocity commands from sequential LiDAR scans) commands a low-level **locomotion
policy** (50 Hz, imitation-guided, proprioception only). The two are coupled step by step: the
navigation policy runs on a lightweight 2D crowd simulator while the locomotion policy runs the
full-body G1 in Isaac Lab, and the simulated robot pose is fed back to the crowd simulator.

This branch contains the three simulation training pipelines and their play/evaluation scripts:

1. **Locomotion** — teacher–student training of the walk and run gaits in Isaac Lab.
2. **Navigation pre-training in open space** — the navigation policy alone on the 2D crowd simulator.
3. **Unified navigation in open space** — the extended navigation policy trained on top of the
   frozen locomotion student in the coupled Isaac Lab + crowd simulation.

## Installation

Requirements: [Isaac Sim + Isaac Lab](https://isaac-sim.github.io/IsaacLab/) with
`rsl-rl-lib>=3.0.1`, Python 3.11 (the Isaac Lab conda environment).

```bash
pip install stable-baselines3[extra]
python -m pip install -e source/humanoid      # Isaac Lab extension: registers the gym tasks
pip install -e .                              # makes environment/, policy/, learn/, ... importable
```

### Human motion models (crowd simulator)
- [ORCA (Python-RVO2)](https://github.com/sybrenstuvel/Python-RVO2)
  ```bash
  git clone https://github.com/sybrenstuvel/Python-RVO2.git
  cd Python-RVO2
  pip install Cython
  python setup.py build
  python setup.py install
  ```
- SFM — install [PySocialForceWei](https://github.com/zw199502/PySocialForceWei), our modified
  version of [PySocialForce](https://github.com/yuxiang-gao/PySocialForce), not the upstream package:
  ```bash
  git clone https://github.com/zw199502/PySocialForceWei.git
  cd PySocialForceWei
  pip install -e '.[test,plot]'
  # remove numpy>=1.19 from requirements.txt to avoid a conflict
  pip install lark
  ```

### LiDAR raycaster (Cython)
```bash
cd C_library
python setup.py build_ext --inplace
```

### G1 USD model and reference motions
Please contact us to request the USD model and reference motions.
Put the G1 USD model and the reference trajectories for imitation learning into
`source/humanoid/humanoid/robots/g1_usd` and `source/humanoid/humanoid/references`, and update the
two hardcoded absolute paths:
- `modules/motion_prim.py`: `motion_data_dir`
- `source/humanoid/humanoid/robots/unitree.py`: `UNITREE_MODEL_DIR`

## Training

Run every command from the repo root. Checkpoint paths of frozen/pre-trained policies are
hardcoded in the scripts (run timestamp + `model_N.pt`); update them when you switch runs.

### 1. Locomotion policies (teacher, then student)
Stage 1 trains a teacher with privileged terrain maps; stage 2 distills it into an LSTM student
that uses only proprioception (no terrain maps, no base linear velocity). The students are what
navigation uses. The deployed gaits are the speed-blend pair (walk and run gaits that also turn in
place). Their references `resampled_walkslow_loop_wide_blend_taper_armfix.npz` /
`modified_run-hug_blend.npz` are built by `scripts_loco/make_speed_blend_reference.py` and
`scripts_loco/fix_reference_arms.py`.

```bash
# walk gait
python scripts_loco/rsl_rl/train.py --headless --task VAIMP-WalkBlend-v0 --max_iterations 12000
python scripts_loco/rsl_rl/train.py --headless --task VAIMP-WalkBlend-Distill-v0 --teacher_checkpoint logs/rsl_rl/vaimp/<run>/model_N.pt
# run gait
python scripts_loco/rsl_rl/train.py --headless --task VAIMP-RunBlend-v0 --max_iterations 12000
python scripts_loco/rsl_rl/train.py --headless --task VAIMP-RunBlend-Distill-v0 --teacher_checkpoint logs/rsl_rl/vaimp/<run>/model_N.pt
```

Logs: `logs/rsl_rl/{vaimp,vaimp_distill}/`. Without `--teacher_checkpoint`, distillation uses the
teacher hardcoded in `scripts_loco/rsl_rl/train.py`.

### 2. Navigation pre-training in open space (2D crowd simulator only, no Isaac Sim)
```bash
python scripts_nav/train.py        # -> logs/run_xxx/crowd_navigation_lidar/
```
The crowd simulator (`environment/env.py`) populates an open area with ORCA/SFM pedestrians and
static obstacles; the policy observes stacked LiDAR scans and the goal.

### 3. Unified navigation in open space (navigation policy on top of the frozen student in Isaac Lab)
The pre-trained navigation policy is extended with the locomotion-state inputs and trained in the
coupled physics simulation. Set the locomotion student (`student_checkpoints`) and the pre-trained
navigation initialization (`nav_warm_start_path`) in `train_lidar.py`, then

```bash
python train_lidar.py --headless --task VAIMP-Nav-WalkBlend-Distill-v0    # on the walk student
python train_lidar.py --headless --task VAIMP-Nav-RunBlend-Distill-v0    # on the run student
```
-> `logs/nav/humanoid_lidar/<run>/`

## Play

### Locomotion students only (Isaac Sim, keyboard or scripted commands)
```bash
python scripts_loco/rsl_rl/play_gaits.py --gait run                                # run student, as deployed
python scripts_loco/rsl_rl/play_gaits.py --gait walk                               # walk student
python scripts_loco/rsl_rl/play_gaits.py --gait run --control script --terrain flat
python scripts_loco/rsl_rl/play_gaits.py --gait run --control script --headless --video   # -> logs/loco/play_gaits/<gait>/videos/
python scripts_loco/rsl_rl/play_teacher.py --headless --video --script turn --checkpoint <teacher .pt>   # teacher turning in place
```
Keyboard (click the viewport first): UP/DOWN forward speed ±0.1 m/s (0 to 1.0), LEFT/RIGHT yaw
rate ±0.1 rad/s (−1.0 to 1.0, positive turns left), SPACE stop, N camera to the next robot.
`--control script` repeats stand, walk, walk and turn, turn in place left/right, fast walk, stop.
Other options: `--num_envs` (default 9), `--terrain rough|flat`, `--fast` (not real time),
`--max_time <s>`, `--walk_checkpoint/--run_checkpoint`. The terminal prints the command and the
measured velocity of the followed robot every second.

### Navigation (Isaac Sim + crowd simulator; 500 episodes with success/collision/fall rates and navigation time)
```bash
python play_lidar.py --headless --task VAIMP-Nav-RunBlend-Distill-v0     # unified navigation, run student
python play_lidar.py --headless --task VAIMP-Nav-WalkBlend-Distill-v0   # unified navigation, walk student
python play_lidar_dwa.py --headless --task VAIMP-Nav-RunBlend-Distill-v0   # DWA baseline
python scripts_nav/play.py                                               # pre-trained policy in the crowd simulator alone
```
The navigation checkpoint is `nav_path_prefix` in `play_lidar.py` (`--nav_checkpoint N` overrides
the iteration). Drop `--headless` to watch, with fewer `--num_envs`. Trajectories are saved next
to the checkpoint (`*_log_trajectories.npz`).

### Export for deployment
- navigation policy: `play_lidar.py` writes TorchScript and ONNX to `<run>/exported/`
- locomotion students to ONNX (from the stateless TorchScript students or a distillation checkpoint):
  `python scripts_loco/export_students_onnx.py <student_jit.pt> <student.onnx>` (needs `pip install onnxruntime`)
- MuJoCo sim2sim check of a student: `scripts_loco/export_sim2sim.py`, `scripts_loco/sim2sim_mujoco.py`

## Citation

```bibtex
@article{zhu2026hu2nut,
  title={HU2NUT: Human-Aware Humanoid Navigation Over Uneven Terrain via Hierarchical Deep Reinforcement Learning},
  author={Wei Zhu and Zhongkai Gu and Irfan Tito Kurniawan and Mitsuhiro Hayashibe},
  journal={arXiv preprint arXiv:2612.12609},
  year={2026},
}
```
