# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import (
    RslRlDistillationAlgorithmCfg,
    RslRlDistillationRunnerCfg,
    RslRlMLPModelCfg,
    RslRlRNNModelCfg,
)


@configclass
class G1RoughDistillationRunnerCfg(RslRlDistillationRunnerCfg):
    num_steps_per_env = 48
    max_iterations = 6000
    save_interval = 20
    experiment_name = "vaimp_distill"
    obs_groups = {"student": ["policy"], "teacher": ["critic"]}
    student = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=False,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.1),
    )
    teacher = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=False,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.0),
    )
    algorithm = RslRlDistillationAlgorithmCfg(
        num_learning_epochs=2,
        learning_rate=1.0e-3,
        gradient_length=15,
    )


@configclass
class G1RoughDistillationRunnerRecurrentCfg(G1RoughDistillationRunnerCfg):
    student = RslRlRNNModelCfg(
        hidden_dims=[128, 128, 128],
        activation="elu",
        obs_normalization=False,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.1),
        rnn_type="lstm",
        rnn_hidden_dim=256,
        rnn_num_layers=1,
    )
    teacher = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=False,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.0),
    )

@configclass
class G1RoughNavDistillationRunnerRecurrentCfg(G1RoughDistillationRunnerRecurrentCfg):
    num_steps_per_env = 1280   # 128(navigation steps) * 10(loco steps)


@configclass
class G1RotationDistillationRunnerRecurrentCfg(G1RoughDistillationRunnerRecurrentCfg):
    experiment_name = "vaimp_rotation_distill"


@configclass
class G1WalkWideDistillationRunnerRecurrentCfg(G1RoughDistillationRunnerRecurrentCfg):
    experiment_name = "vaimp_walk_wide_distill"
