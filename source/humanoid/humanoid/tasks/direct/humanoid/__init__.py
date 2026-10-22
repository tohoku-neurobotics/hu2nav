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

# Turning in place on uneven terrain imitating turn-left/turn-right references, teacher and student
gym.register(
    id="VAIMP-Rotation-v0",
    entry_point=f"{__name__}.vaimp_env:VAIMPEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.vaimp_env_cfg:VAIMPRotationEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:VAIMPRotationPPORunnerCfg",
    },
)

gym.register(
    id="VAIMP-Rotation-Play-v0",
    entry_point=f"{__name__}.vaimp_env:VAIMPEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.vaimp_env_cfg:VAIMPRotationEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:VAIMPRotationPPORunnerCfg",
    },
)

gym.register(
    id="VAIMP-Rotation-Distill-v0",
    entry_point=f"{__name__}.vaimp_env:VAIMPEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.vaimp_env_cfg:VAIMPRotationDistillEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_distillation_cfg:G1RotationDistillationRunnerRecurrentCfg",
    },
)

gym.register(
    id="VAIMP-Rotation-Distill-Play-v0",
    entry_point=f"{__name__}.vaimp_env:VAIMPEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.vaimp_env_cfg:VAIMPRotationDistillEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_distillation_cfg:G1RotationDistillationRunnerRecurrentCfg",
    },
)

# Single wide-stance walking gait that also turns in place (no rotation policy), teacher and student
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

# Navigation with the frozen walk and rotation students sharing one env
gym.register(
    id="VAIMP-Nav-Rotation-Distill-v0",
    entry_point=f"{__name__}.vaimp_env:VAIMPEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.vaimp_env_cfg:VAIMPNavRotationDistillEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_distillation_cfg:G1RoughNavDistillationRunnerRecurrentCfg",
    },
)

# Navigation with the frozen run student alone
gym.register(
    id="VAIMP-Nav-Run-Distill-v0",
    entry_point=f"{__name__}.vaimp_env:VAIMPEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.vaimp_env_cfg:VAIMPNavRunDistillEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_distillation_cfg:G1RoughNavDistillationRunnerRecurrentCfg",
    },
)
