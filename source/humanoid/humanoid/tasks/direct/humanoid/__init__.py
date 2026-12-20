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
    id="Isaac-Velocity-Rough-G1-Walk-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rough_env_cfg_isaaclab:G1RoughWalkCmdEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg_isaaclab:G1RoughWalkPPORunnerCfg",
    },
)

gym.register(
    id="Isaac-Velocity-Rough-G1-Walk-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rough_env_cfg_isaaclab:G1RoughWalkCmdEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg_isaaclab:G1RoughWalkPPORunnerCfg",
    },
)

# the stock-recipe policy as the frozen low level under navigation (dwa-stock / stock-decoupled baselines)
gym.register(
    id="Isaac-Velocity-Rough-G1-Walk-Nav-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rough_env_cfg_isaaclab:G1RoughWalkCmdNavEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg_isaaclab:G1RoughWalkPPORunnerCfg",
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
