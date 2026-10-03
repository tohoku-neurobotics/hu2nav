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

## train a two-stage locomotion policy
- stage 1, train a teacher policy with fully known environments including terrain maps, `python scripts_loco/rsl_rl/train.py --headless --max_iterations 12000 --task VAIMP-v0`
- stage 2, specify the tearcher checkpoint, `teacher_load_run = '2026-03-16_14-16-04'`, `teacher_load_checkpoint = 'model_9800.pt'`, then train a student policy by distilling terrain maps and body linear velocities, `python scripts_loco/rsl_rl/train.py --headless --task VAIMP-Distill-v0`
- after pre-training, the teacher policy and student policy will be set as warm-start for navigation policy, then the navigation policy and locomotion policy will be co-trained.

## train a navigation policy
- `python scripts_nav/train.py`