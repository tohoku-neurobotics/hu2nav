# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import gymnasium as gym

from . import agents

##
# Register Gym environments.
##

gym.register(
    id="Isaac-Velocity-Rough-G1-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rough_env_cfg_isaaclab:G1RoughEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg_isaaclab:G1RoughPPORunnerCfg",
    },
)


gym.register(
    id="Isaac-Velocity-Rough-G1-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rough_env_cfg_isaaclab:G1RoughEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg_isaaclab:G1RoughPPORunnerCfg",
    },
)

gym.register(
    id="Isaac-Velocity-Rough-Distill-G1-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rough_env_cfg_isaaclab:G1RoughEnvDistillCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg_isaaclab:G1RoughDistillationRunnerRecurrentCfg",
    },
)


gym.register(
    id="Isaac-Velocity-Rough-G1-Distill-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rough_env_cfg_isaaclab:G1RoughEnvDistillCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg_isaaclab:G1RoughDistillationRunnerRecurrentCfg",
    },
)

gym.register(
    id="G1Rough-v0",
    entry_point=f"{__name__}.g1_rough_env:G1RoughEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.g1_env_cfg:G1RoughEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1RoughPPORunnerCfg",
    },
)

gym.register(
    id="G1Rough-Play-v0",
    entry_point=f"{__name__}.g1_rough_env:G1RoughEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.g1_env_cfg:G1RoughEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1RoughPPORunnerCfg",
    },
)

gym.register(
    id="G1Rough-Distill-v0",
    entry_point=f"{__name__}.g1_env:G1Env",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.g1_env_cfg:G1RoughDistillEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_distillation_cfg:G1RoughDistillationRunnerRecurrentCfg",
    },
)

gym.register(
    id="G1Rough-Distill-Play-v0",
    entry_point=f"{__name__}.g1_env:G1Env",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.g1_env_cfg:G1RoughDistillEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_distillation_cfg:G1RoughDistillationRunnerRecurrentCfg",
    },
)

gym.register(
    id="VAIMP-v0",
    entry_point=f"{__name__}.vaimp_env:VAIMPEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.vaimp_env_cfg:VAIMPEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:VAIMPPPORunnerCfg",
    },
)

gym.register(
    id="VAIMP-Play-v0",
    entry_point=f"{__name__}.vaimp_env:VAIMPEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.vaimp_env_cfg:VAIMPEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:VAIMPPPORunnerCfg",
    },
)

gym.register(
    id="VAIMP-Nav-v0",
    entry_point=f"{__name__}.vaimp_env:VAIMPEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.vaimp_env_cfg:VAIMPNavEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:VAIMPPPORunnerCfg",
    },
)


gym.register(
    id="VAIMP-Nav-Distill-v0",
    entry_point=f"{__name__}.vaimp_env:VAIMPEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.vaimp_env_cfg:VAIMPNavDistillEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_distillation_cfg:G1RoughNavDistillationRunnerRecurrentCfg",
    },
)


# G1RoughDistillationRunnerRecurrentCfg or G1RoughDistillationRunnerCfg
# G1RoughDistillationRunnerRecurrentCfg works better
gym.register(
    id="VAIMP-Distill-v0",
    entry_point=f"{__name__}.vaimp_env:VAIMPEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.vaimp_env_cfg:VAIMPDistillEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_distillation_cfg:G1RoughDistillationRunnerRecurrentCfg",
    },
)

gym.register(
    id="VAIMP-Distill-Play-v0",
    entry_point=f"{__name__}.vaimp_env:VAIMPEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.vaimp_env_cfg:VAIMPDistillEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_distillation_cfg:G1RoughDistillationRunnerRecurrentCfg",
    },
)

# Single wide-stance walking gait that also turns in place, teacher and student
gym.register(
    id="VAIMP-WalkWide-v0",
    entry_point=f"{__name__}.vaimp_env:VAIMPEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.vaimp_env_cfg:VAIMPWalkWideEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:VAIMPWalkWidePPORunnerCfg",
    },
)

# wide walk teacher with left/right symmetry augmentation and mirror loss (agents/aimp_symmetry.py)
gym.register(
    id="VAIMP-WalkWide-Sym-v0",
    entry_point=f"{__name__}.vaimp_env:VAIMPEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.vaimp_env_cfg:VAIMPWalkWideEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:VAIMPWalkWideSymPPORunnerCfg",
    },
)

gym.register(
    id="VAIMP-WalkWide-Play-v0",
    entry_point=f"{__name__}.vaimp_env:VAIMPEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.vaimp_env_cfg:VAIMPWalkWideEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:VAIMPWalkWidePPORunnerCfg",
    },
)

gym.register(
    id="VAIMP-WalkWide-Distill-v0",
    entry_point=f"{__name__}.vaimp_env:VAIMPEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.vaimp_env_cfg:VAIMPWalkWideDistillEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_distillation_cfg:G1WalkWideDistillationRunnerRecurrentCfg",
    },
)

gym.register(
    id="VAIMP-WalkWide-Distill-Play-v0",
    entry_point=f"{__name__}.vaimp_env:VAIMPEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.vaimp_env_cfg:VAIMPWalkWideDistillEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_distillation_cfg:G1WalkWideDistillationRunnerRecurrentCfg",
    },
)

# wide walk restricted to the navigation commands (up to 0.6 m/s, 0.8 rad/s): teacher fine-tuning with symmetry, student.
# Play with VAIMP-WalkWide-Play-v0 / VAIMP-WalkWide-Distill-Play-v0.
gym.register(
    id="VAIMP-WalkWideNav-Sym-v0",
    entry_point=f"{__name__}.vaimp_env:VAIMPEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.vaimp_env_cfg:VAIMPWalkWideNavEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:VAIMPWalkWideSymPPORunnerCfg",
    },
)

gym.register(
    id="VAIMP-WalkWideNav-Distill-v0",
    entry_point=f"{__name__}.vaimp_env:VAIMPEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.vaimp_env_cfg:VAIMPWalkWideNavDistillEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_distillation_cfg:G1WalkWideDistillationRunnerRecurrentCfg",
    },
)

# The navigation wide walk with the reference swing reward (turning in place) and a stronger upright penalty, resumed
# from the navigation teacher; play with VAIMP-WalkWide-Play-v0 / VAIMP-WalkWide-Distill-Play-v0
gym.register(
    id="VAIMP-WalkWideNavLift-Sym-v0",
    entry_point=f"{__name__}.vaimp_env:VAIMPEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.vaimp_env_cfg:VAIMPWalkWideNavLiftEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:VAIMPWalkWideSymPPORunnerCfg",
    },
)

gym.register(
    id="VAIMP-WalkWideNavLift-Distill-v0",
    entry_point=f"{__name__}.vaimp_env:VAIMPEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.vaimp_env_cfg:VAIMPWalkWideNavLiftDistillEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_distillation_cfg:G1WalkWideDistillationRunnerRecurrentCfg",
    },
)

# The staged navigation teacher (forward commands narrowed to 0.6 m/s at 15000, yaw rate +-1.0 rad/s throughout, gait
# penalties ramped in at 17000-19000) in one run from
# scratch with symmetry, 22000 iterations; distill with VAIMP-WalkWideNavLift-Distill-v0
gym.register(
    id="VAIMP-WalkWideNavSchedule-Sym-v0",
    entry_point=f"{__name__}.vaimp_env:VAIMPEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.vaimp_env_cfg:VAIMPWalkWideNavScheduleEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:VAIMPWalkWideSymPPORunnerCfg",
    },
)

# The wide walk teacher on the speed-blend reference (slow bins step in place at the native cadence, speeds
# 0-1.89 m/s; scripts_loco/make_speed_blend_reference.py), single stage, with symmetry
gym.register(
    id="VAIMP-WalkWideBlend-Sym-v0",
    entry_point=f"{__name__}.vaimp_env:VAIMPEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.vaimp_env_cfg:VAIMPWalkWideBlendEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:VAIMPWalkWideSymPPORunnerCfg",
    },
)

gym.register(
    id="VAIMP-WalkWideBlendLift-Sym-v0",
    entry_point=f"{__name__}.vaimp_env:VAIMPEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.vaimp_env_cfg:VAIMPWalkWideBlendLiftEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:VAIMPWalkWideSymPPORunnerCfg",
    },
)

# From-scratch stage without symmetry (the sym runner is unproven from scratch and its docstring says "meant for
# resuming"; 2026-10-27_11-17-08 with it collapsed). Train this first, then resume with
# VAIMP-WalkWideBlendLift-Sym-v0 for the mirror fine-tune.
gym.register(
    id="VAIMP-WalkWideBlendLift-v0",
    entry_point=f"{__name__}.vaimp_env:VAIMPEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.vaimp_env_cfg:VAIMPWalkWideBlendLiftEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:VAIMPWalkWidePPORunnerCfg",
    },
)

gym.register(
    id="VAIMP-WalkWideBlend-Play-v0",
    entry_point=f"{__name__}.vaimp_env:VAIMPEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.vaimp_env_cfg:VAIMPWalkWideBlendEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:VAIMPWalkWidePPORunnerCfg",
    },
)

# The run teacher on the speed-blend run reference (slow bins jog in place at the native cadence, speeds 0-3.2 m/s)
gym.register(
    id="VAIMP-RunBlend-v0",
    entry_point=f"{__name__}.vaimp_env:VAIMPEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.vaimp_env_cfg:VAIMPRunBlendEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:VAIMPPPORunnerCfg",
    },
)

gym.register(
    id="VAIMP-RunBlend-Distill-v0",
    entry_point=f"{__name__}.vaimp_env:VAIMPEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.vaimp_env_cfg:VAIMPRunBlendDistillEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_distillation_cfg:G1RoughDistillationRunnerRecurrentCfg",
    },
)

gym.register(
    id="VAIMP-RunBlend-Play-v0",
    entry_point=f"{__name__}.vaimp_env:VAIMPEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.vaimp_env_cfg:VAIMPRunBlendEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:VAIMPPPORunnerCfg",
    },
)

# The walk teacher on the tapered speed-blend wide-walk reference: the run-blend teacher recipe verbatim (plain
# VAIMPEnvCfg + reference swap), with the slow bins' in-place cadence quickened to the run's proven 0.80 s cycle
gym.register(
    id="VAIMP-WalkBlend-v0",
    entry_point=f"{__name__}.vaimp_env:VAIMPEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.vaimp_env_cfg:VAIMPWalkBlendEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:VAIMPPPORunnerCfg",
    },
)

gym.register(
    id="VAIMP-WalkBlend-Play-v0",
    entry_point=f"{__name__}.vaimp_env:VAIMPEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.vaimp_env_cfg:VAIMPWalkBlendEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:VAIMPPPORunnerCfg",
    },
)

gym.register(
    id="VAIMP-WalkBlend-Distill-v0",
    entry_point=f"{__name__}.vaimp_env:VAIMPEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.vaimp_env_cfg:VAIMPWalkBlendDistillEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_distillation_cfg:G1RoughDistillationRunnerRecurrentCfg",
    },
)

gym.register(
    id="VAIMP-WalkBlend-Distill-Play-v0",
    entry_point=f"{__name__}.vaimp_env:VAIMPEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.vaimp_env_cfg:VAIMPWalkBlendDistillEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_distillation_cfg:G1RoughDistillationRunnerRecurrentCfg",
    },
)

gym.register(
    id="VAIMP-RunBlend-Distill-Play-v0",
    entry_point=f"{__name__}.vaimp_env:VAIMPEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.vaimp_env_cfg:VAIMPRunBlendDistillEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_distillation_cfg:G1RoughDistillationRunnerRecurrentCfg",
    },
)

# Symmetric mummy walk (resampled_mummy_walk_sym.npz), commands up to 0.5 m/s and 1.0 rad/s, teacher and student
gym.register(
    id="VAIMP-Mummy-v0",
    entry_point=f"{__name__}.vaimp_env:VAIMPEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.vaimp_env_cfg:VAIMPMummyEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:VAIMPMummyPPORunnerCfg",
    },
)

gym.register(
    id="VAIMP-Mummy-Play-v0",
    entry_point=f"{__name__}.vaimp_env:VAIMPEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.vaimp_env_cfg:VAIMPMummyEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:VAIMPMummyPPORunnerCfg",
    },
)

gym.register(
    id="VAIMP-Mummy-Distill-v0",
    entry_point=f"{__name__}.vaimp_env:VAIMPEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.vaimp_env_cfg:VAIMPMummyDistillEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_distillation_cfg:G1MummyDistillationRunnerRecurrentCfg",
    },
)

gym.register(
    id="VAIMP-Mummy-Distill-Play-v0",
    entry_point=f"{__name__}.vaimp_env:VAIMPEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.vaimp_env_cfg:VAIMPMummyDistillEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_distillation_cfg:G1MummyDistillationRunnerRecurrentCfg",
    },
)

# baseline: the mummy walk teacher with the original, unsymmetrized reference (modified_mummy_walk.npz)
gym.register(
    id="VAIMP-MummyOriginal-v0",
    entry_point=f"{__name__}.vaimp_env:VAIMPEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.vaimp_env_cfg:VAIMPMummyOriginalEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:VAIMPMummyPPORunnerCfg",
    },
)

gym.register(
    id="VAIMP-MummyOriginal-Play-v0",
    entry_point=f"{__name__}.vaimp_env:VAIMPEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.vaimp_env_cfg:VAIMPMummyOriginalEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:VAIMPMummyPPORunnerCfg",
    },
)

# the mummy walk teacher against foot dragging: swing foot raised in the reference (High) or a swing foot height
# penalty (Swing)
gym.register(
    id="VAIMP-MummyHigh-v0",
    entry_point=f"{__name__}.vaimp_env:VAIMPEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.vaimp_env_cfg:VAIMPMummyHighEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:VAIMPMummyPPORunnerCfg",
    },
)

gym.register(
    id="VAIMP-MummyHigh-Play-v0",
    entry_point=f"{__name__}.vaimp_env:VAIMPEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.vaimp_env_cfg:VAIMPMummyHighEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:VAIMPMummyPPORunnerCfg",
    },
)

gym.register(
    id="VAIMP-MummyFast-v0",
    entry_point=f"{__name__}.vaimp_env:VAIMPEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.vaimp_env_cfg:VAIMPMummyFastEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:VAIMPMummyPPORunnerCfg",
    },
)

gym.register(
    id="VAIMP-MummyFast-Play-v0",
    entry_point=f"{__name__}.vaimp_env:VAIMPEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.vaimp_env_cfg:VAIMPMummyFastEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:VAIMPMummyPPORunnerCfg",
    },
)

gym.register(
    id="VAIMP-MummySwing-v0",
    entry_point=f"{__name__}.vaimp_env:VAIMPEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.vaimp_env_cfg:VAIMPMummySwingEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:VAIMPMummyPPORunnerCfg",
    },
)

gym.register(
    id="VAIMP-MummySwing-Play-v0",
    entry_point=f"{__name__}.vaimp_env:VAIMPEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.vaimp_env_cfg:VAIMPMummySwingEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:VAIMPMummyPPORunnerCfg",
    },
)

# Navigation with the frozen run student
gym.register(
    id="VAIMP-Nav-Run-Distill-v0",
    entry_point=f"{__name__}.vaimp_env:VAIMPEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.vaimp_env_cfg:VAIMPNavRunDistillEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_distillation_cfg:G1RoughNavDistillationRunnerRecurrentCfg",
    },
)

# Navigation with the frozen wide-walk student
gym.register(
    id="VAIMP-Nav-WalkWide-Distill-v0",
    entry_point=f"{__name__}.vaimp_env:VAIMPEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.vaimp_env_cfg:VAIMPNavWalkWideDistillEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_distillation_cfg:G1RoughNavDistillationRunnerRecurrentCfg",
    },
)

# Navigation with the frozen run-blend student (speed-blend run reference, slow bins jog in place)
gym.register(
    id="VAIMP-Nav-RunBlend-Distill-v0",
    entry_point=f"{__name__}.vaimp_env:VAIMPEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.vaimp_env_cfg:VAIMPNavRunBlendDistillEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_distillation_cfg:G1RoughNavDistillationRunnerRecurrentCfg",
    },
)

# Navigation with the frozen walk-blend taper student (wide stance, 0.80 s in-place cycle)
gym.register(
    id="VAIMP-Nav-WalkBlend-Distill-v0",
    entry_point=f"{__name__}.vaimp_env:VAIMPEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.vaimp_env_cfg:VAIMPNavWalkBlendDistillEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_distillation_cfg:G1RoughNavDistillationRunnerRecurrentCfg",
    },
)
