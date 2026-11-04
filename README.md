## Locomotion
```bash
pip install stable-baselines3[extra]
python -m pip install -e source/humanoid
pip install -e .
```

## human motion generator
- [ORCA](https://github.com/sybrenstuvel/Python-RVO2)
- install in anaconda env
```bash
git clone https://github.com/sybrenstuvel/Python-RVO2.git
cd Python-RVO2
pip install Cython
python setup.py build
python setup.py install
```
- [SFM](https://github.com/yuxiang-gao/PySocialForce)
- install in anaconda env
```bash
git git clone https://github.com/yuxiang-gao/PySocialForce.git
cd PySocialForce
pip install -e '.[test,plot]'
# remove numpy>=1.19 from requirements.txt to avoid conflict
pip install lark
# run linting and tests
pylint pysocialforce
pytest tests/*.py
```

## LiDAR scan generator
- go to C_library
- run `python setup.py build_ext --inplace`

## g1 usd file and reference dataset
- download reference trajectories for imitation learning and g1 usd file for isaacsim. put them into the corresponding folders as shown below
- change motion_prim.py, `motion_data_dir = "/home/wei/humanoid_social_navigation/hierarchical_G1/source/humanoid/humanoid/references"`
- change unitree.py, `UNITREE_MODEL_DIR = "/home/wei/humanoid_social_navigation/hierarchical_G1/source/humanoid/humanoid/robots/g1_usd"`

## Train

Run every command from the repo root. Checkpoint paths of the frozen policies are hardcoded in the scripts
(run timestamp + `model_N.pt`); update them when you switch runs.

### 1. Locomotion policies (teacher, then student)
Stage 1 trains a teacher with privileged terrain maps, stage 2 distills it into a student without terrain
maps and base linear velocity (LSTM). The students are what navigation uses.

- walk (reference `resampled_walkslow_loop_reduce.npz`)
  ```bash
  python scripts_loco/rsl_rl/train.py --headless --max_iterations 12000 --task VAIMP-v0
  python scripts_loco/rsl_rl/train.py --headless --task VAIMP-Distill-v0 --teacher_checkpoint logs/rsl_rl/vaimp/<run>/model_N.pt
  ```
- run: the same two commands after switching the reference in `VAIMPEnvCfg.__post_init__`
  (`vaimp_env_cfg.py`, `motion_data_filenames`) from `"walkslow_loop": "resampled_walkslow_loop_reduce.npz"`
  to `"run_loop": "modified_run-hug.npz"`
- deployed speed-blend gaits (walk and run that also turn in place; the narrow walk makes the feet collide when it
  turns in place). References `resampled_walkslow_loop_wide_blend_taper_armfix.npz` / `modified_run-hug_blend.npz`
  are built by `scripts_loco/make_speed_blend_reference.py` and `scripts_loco/fix_reference_arms.py`
  ```bash
  python scripts_loco/rsl_rl/train.py --headless --task VAIMP-WalkBlend-v0 --max_iterations 12000
  python scripts_loco/rsl_rl/train.py --headless --task VAIMP-WalkBlend-Distill-v0 --teacher_checkpoint logs/rsl_rl/vaimp/<run>/model_N.pt
  python scripts_loco/rsl_rl/train.py --headless --task VAIMP-RunBlend-v0 --max_iterations 12000
  python scripts_loco/rsl_rl/train.py --headless --task VAIMP-RunBlend-Distill-v0 --teacher_checkpoint logs/rsl_rl/vaimp/<run>/model_N.pt
  ```
Logs: `logs/rsl_rl/{vaimp,vaimp_distill}/`. Without `--teacher_checkpoint`,
distillation uses the teacher hardcoded in `scripts_loco/rsl_rl/train.py`.

### 2. Navigation pre-training (2D crowd simulator only, no Isaac Sim)
```bash
python scripts_nav/train.py        # -> logs/run_xxx/crowd_navigation_lidar/
```

### 3. Hierarchical navigation training (navigation policy on top of the frozen students in Isaac Sim)
Set the student (`teacher_student_load_run`) and the pre-trained warm start (`nav_warm_start_path`) in `train_lidar.py`, then
```bash
python train_lidar.py --headless --task VAIMP-Nav-Run-Distill-v0        # run student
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
Keyboard (click the viewport first): UP/DOWN forward speed +-0.1 m/s (0 to 1.0), LEFT/RIGHT yaw rate +-0.1 rad/s
(-1.0 to 1.0, positive turns left), SPACE stop, N camera to the next robot. `--control script` repeats stand, walk,
walk and turn, turn in place left/right, fast walk, stop. Other options: `--num_envs` (default 9), `--terrain rough|flat`,
`--fast` (not real time), `--max_time <s>`, `--walk_checkpoint/--run_checkpoint`.
The terminal prints the command and the measured velocity of the followed robot every second.

### Navigation (Isaac Sim + crowd simulator, 500 episodes, success/collision/fall rates and navigation time)
```bash
python play_lidar.py --headless --task VAIMP-Nav-Run-Distill-v0        # trained run navigation policy
python play_lidar.py --headless --task VAIMP-Nav-Run-Distill-v0 --nav_warm_start   # crowd-sim pre-trained policy only
python play_lidar_dwa.py --headless --task VAIMP-Nav-Run-Distill-v0    # DWA baseline
python scripts_nav/play.py                                             # pre-trained policy in the crowd simulator alone
```
The navigation checkpoint is `nav_path_prefix` in `play_lidar.py`. Drop `--headless` to watch, with fewer
`--num_envs`. Trajectories are saved next to the checkpoint (`*_log_trajectories.npz`).

### Export for deployment
- navigation policy: `play_lidar.py` writes TorchScript and ONNX to `<run>/exported/`
- locomotion students to ONNX (from the stateless TorchScript students in `logs/deploy/` or a distillation checkpoint):
  `python scripts_loco/export_students_onnx.py <student_jit.pt> <student.onnx>` (needs `pip install onnxruntime`)
- MuJoCo sim2sim check of a student: `scripts_loco/export_sim2sim.py`, `scripts_loco/sim2sim_mujoco.py`
