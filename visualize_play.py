# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
This script demonstrates different legged robots.

.. code-block:: bash

    # Usage
    ./isaaclab.sh -p scripts/demos/quadrupeds.py

"""

"""Launch Isaac Sim Simulator first."""

import argparse

from isaaclab.app import AppLauncher

# add argparse arguments
parser = argparse.ArgumentParser(description="This script demonstrates different legged robots.")
parser.add_argument("--gait", type=str, default="walk", choices=["walk", "run"],
                    help="Locomotion gait at or above the rotation threshold (below it, turn in place).")
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli = parser.parse_args()

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import numpy as np
import torch
import os
import random
import math

import isaaclab.sim as sim_utils
from isaaclab.sensors import ContactSensor
from isaaclab.sensors import ContactSensorCfg
from isaaclab.terrains import TerrainImporter, TerrainImporterCfg
import isaaclab.utils.math as math_utils
from isaaclab.assets import (
    ArticulationCfg,
    Articulation,
    RigidObjectCfg,
    RigidObject,
)
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab.actuators import ImplicitActuatorCfg

from source.humanoid.humanoid.robots.unitree import UNITREE_G1_23DOF_CFG
from source.humanoid.humanoid.tasks.direct.humanoid.terrains import ROUGH_TERRAINS_CFG
from modules.motion_prim import MotionPrim, MotionPrimCfg
from humanoid.tasks.direct.humanoid.vaimp_env_cfg import GAIT_MOTION_PRIMS
from learn.env_wrapper import gait_view_indices

from environment.env_for_visualization import CrowdSim

# --- Define the master seed ---
GLOBAL_SEED = 4
ORIGIN_INDEX = 256

# navigation period is 0.2s and locomotion period is 0.02s, so 0.2/0.02=20 locomotion observations are used
N_LOCO = 10  
# time_step and init robot pose refers to environment/env.py
NAV_TIME_STEP = 0.2
OFFSET_X = 4.0
HIDDEN_SIZE = 256
# below this navigation linear velocity command, the locomotion policy turns in place with zero linear
# velocity, because low-speed rotation while walking is unsafe for hardware (feet self-collision)
ROTATION_LINEAR_VEL_THRESHOLD = 0.3
# motion primitives of the multi-gait policy, in the order of VAIMP-Nav-MultiGait-Distill-v0
MOTION_PRIM_NAMES = ["walkslow_loop", "run_loop", "turn_left_medium_sym", "turn_right_medium_sym"]
WALK_PRIM_ID = 0
RUN_PRIM_ID = 1
TURN_LEFT_PRIM_ID = 2
TURN_RIGHT_PRIM_ID = 3
MOVING_PRIM_ID = {"walk": WALK_PRIM_ID, "run": RUN_PRIM_ID}[args_cli.gait]
# locomotion observation: base angular velocity (3), projected gravity (3), joint positions (23),
# joint velocities (23), velocity commands (3), then the gait block (motion primitive one-hot + motionless flag)
GAIT_BLOCK_START = 3 + 3 + 23 + 23 + 3

def select_gait(commands_nav):
    """(vx, vy, wz) navigation commands -> locomotion commands and motion primitive (gait) ids."""
    use_turn = commands_nav[:, 0] < ROTATION_LINEAR_VEL_THRESHOLD
    commands_loco = commands_nav.clone()
    commands_loco[use_turn, 0] = 0.0
    turn_prim_ids = torch.where(commands_loco[:, 2] < 0.0, TURN_RIGHT_PRIM_ID, TURN_LEFT_PRIM_ID)
    prim_ids = torch.where(use_turn, turn_prim_ids, MOVING_PRIM_ID)
    return commands_loco, prim_ids

def set_commands(commands, velocity_commands, prim_ids, num_motion_prims):
    """Same as AIMPEnv.set_commands: velocity commands, one-hot gait and motionless flag."""
    commands[:, :3] = velocity_commands
    commands[:, 3:-1] = torch.nn.functional.one_hot(prim_ids.long(), num_classes=num_motion_prims).float()
    motionless = torch.logical_and(torch.norm(commands[:, :2], dim=1) < 1e-6, torch.abs(commands[:, 2]) < 1e-1)
    commands[motionless, -num_motion_prims - 1:] = 0.0
    commands[:, -1] = torch.where(motionless, 1.0, 0.0)
    commands[motionless, 2] = 0.0


def design_scene(obs_dict_nav, human_num, static_obstacle_num):
    """Designs the scene."""
    # Lights
    cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
    cfg.func("/World/Light", cfg)

    terrain_cfg = TerrainImporterCfg(
        num_envs=512,
        env_spacing=2.5,
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=ROUGH_TERRAINS_CFG,  
        max_init_terrain_level=5,
        collision_group=-1,
        debug_vis=False,
    )
    terrain_cfg.terrain_generator.curriculum = False

    # Create terrain importer
    terrain_importer = TerrainImporter(terrain_cfg)
    sim_utils.create_prim("/World/OriginG1", "Xform", translation=terrain_importer.env_origins[ORIGIN_INDEX])

    humanoid_H1_pose = (10.0, 0.0, 1.54)
    humanoid_H2_pose = (-10.0, 0.0, 1.54)
    humanoid_H3_pose = (10.0, -10.0, 1.54)
    humanoid_H4_pose = (10.0, 10.0, 1.54)
    humanoid_H5_pose = (15.0, 0.0, 1.54)
    humanoid_H6_pose = (-15.0, 0.0, 1.54)
    humanoid_H7_pose = (15.0, -15.0, 1.54)
    humanoid_H8_pose = (15.0, 15.0, 1.54)

    object_S1_pose = (20.0, 0.0, 0.8)
    object_S2_pose = (-20.0, 0.0, 0.8)
    object_S3_pose = (20.0, -20.0, 0.8)
    object_goal_pose = (20.0, 20.0, 0.4)

    radii_object = 0.3 * np.ones(3, dtype=np.float64)
    obstacles = obs_dict_nav['obstacles']
  
    for i in range(human_num, human_num + static_obstacle_num):
        radii_object[i - human_num] = obstacles[i, 2]

    object_S1_cfg = RigidObjectCfg(
        prim_path="/World/OriginG1/object_S1",
        collision_group=-1,
        spawn=sim_utils.CylinderCfg(
            radius=radii_object[0],
            height=1.0,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.0, 0.0), metallic=0.2),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                solver_position_iteration_count=4, solver_velocity_iteration_count=0, disable_gravity=True
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=1.0),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=object_S1_pose),
    )
    object_S2_cfg = RigidObjectCfg(
        prim_path="/World/OriginG1/object_S2",
        collision_group=-1,
        spawn=sim_utils.CylinderCfg(
            radius=radii_object[1],
            height=1.0,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.0, 0.0), metallic=0.2),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                solver_position_iteration_count=4, solver_velocity_iteration_count=0, disable_gravity=True
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=1.0),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=object_S2_pose),
    )
    object_S3_cfg = RigidObjectCfg(
        prim_path="/World/OriginG1/object_S3",
        collision_group=-1,
        spawn=sim_utils.CylinderCfg(
            radius=radii_object[2],
            height=1.0,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.0, 0.0), metallic=0.2),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                solver_position_iteration_count=4, solver_velocity_iteration_count=0, disable_gravity=True
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=1.0),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=object_S3_pose),
    )
    object_goal_cfg = RigidObjectCfg(
        prim_path="/World/OriginG1/object_goal",
        collision_group=-1,
        spawn=sim_utils.CylinderCfg(
            radius=0.3,
            height=0.3,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 1.0, 0.0), metallic=0.2),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                solver_position_iteration_count=4, solver_velocity_iteration_count=0, disable_gravity=True
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=1.0),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=object_goal_pose),
    )

    object_S1 = RigidObject(object_S1_cfg)
    object_S2 = RigidObject(object_S2_cfg)
    object_S3 = RigidObject(object_S3_cfg)
    object_goal = RigidObject(object_goal_cfg)

    # -- Robot
    unitree_g1 = Articulation(UNITREE_G1_23DOF_CFG.replace(prim_path="/World/OriginG1/Robot"))
    humanoid_actuators={
        "body": ImplicitActuatorCfg(
            joint_names_expr=[".*"],
            stiffness={
                ".*_waist.*": 20.0,
                ".*_upper_arm.*": 10.0,
                "pelvis": 10.0,
                ".*_lower_arm": 2.0,
                ".*_thigh:0": 10.0,
                ".*_thigh:1": 20.0,
                ".*_thigh:2": 10.0,
                ".*_shin": 5.0,
                ".*_foot.*": 2.0,
            },
            damping={
                ".*_waist.*": 5.0,
                ".*_upper_arm.*": 5.0,
                "pelvis": 5.0,
                ".*_lower_arm": 1.0,
                ".*_thigh:0": 5.0,
                ".*_thigh:1": 5.0,
                ".*_thigh:2": 5.0,
                ".*_shin": 0.1,
                ".*_foot.*": 1.0,
            },
            velocity_limit_sim={".*": 100.0},
        ),
    }
    # joint_pos = {
    #     'lower_waist:0': 0.0, 'lower_waist:1': 0.0, 'right_upper_arm:0': 0.0, 'right_upper_arm:2': 0.0, 
    #     'left_upper_arm:0': 0.0, 'left_upper_arm:2': 0.0, 'pelvis': 0.0, 'right_lower_arm': 0.0, 'left_lower_arm': 0.0, 
    #     'right_thigh:0': 0.0, 'right_thigh:1': 0.0, 'right_thigh:2': 0.0, 
    #     'left_thigh:0': 0.0, 'left_thigh:1': 0.0, 'left_thigh:2': 0.0, 
    #     'right_shin': 0.0, 'left_shin': 0.0, 'right_foot:0': 0.0, 'right_foot:1': 0.0, 'left_foot:0': 0.0, 'left_foot:1': 0.0
    # }
    humanoid_H1_cfg: ArticulationCfg = ArticulationCfg(
        prim_path="/World/OriginG1/humanoid_H1",
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"{ISAAC_NUCLEUS_DIR}/Robots/IsaacSim/Humanoid/humanoid_instanceable.usd",
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=True,
                max_depenetration_velocity=10.0,
                enable_gyroscopic_forces=True,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=True,
                solver_position_iteration_count=4,
                solver_velocity_iteration_count=0,
                sleep_threshold=0.005,
                stabilization_threshold=0.001,
            ),
            copy_from_source=False,
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=humanoid_H1_pose,
            joint_pos={".*": 0.0},
        ),
        actuators=humanoid_actuators,
    )
    humanoid_H2_cfg: ArticulationCfg = ArticulationCfg(
        prim_path="/World/OriginG1/humanoid_H2",
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"{ISAAC_NUCLEUS_DIR}/Robots/IsaacSim/Humanoid/humanoid_instanceable.usd",
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=True,
                max_depenetration_velocity=10.0,
                enable_gyroscopic_forces=True,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=True,
                solver_position_iteration_count=4,
                solver_velocity_iteration_count=0,
                sleep_threshold=0.005,
                stabilization_threshold=0.001,
            ),
            copy_from_source=False,
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=humanoid_H2_pose,
            joint_pos={".*": 0.0},
        ),
        actuators=humanoid_actuators,
    )
    humanoid_H3_cfg: ArticulationCfg = ArticulationCfg(
        prim_path="/World/OriginG1/humanoid_H3",
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"{ISAAC_NUCLEUS_DIR}/Robots/IsaacSim/Humanoid/humanoid_instanceable.usd",
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=True,
                max_depenetration_velocity=10.0,
                enable_gyroscopic_forces=True,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=True,
                solver_position_iteration_count=4,
                solver_velocity_iteration_count=0,
                sleep_threshold=0.005,
                stabilization_threshold=0.001,
            ),
            copy_from_source=False,
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=humanoid_H3_pose,
            joint_pos={".*": 0.0},
        ),
        actuators=humanoid_actuators,
    )
    humanoid_H4_cfg: ArticulationCfg = ArticulationCfg(
        prim_path="/World/OriginG1/humanoid_H4",
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"{ISAAC_NUCLEUS_DIR}/Robots/IsaacSim/Humanoid/humanoid_instanceable.usd",
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=True,
                max_depenetration_velocity=10.0,
                enable_gyroscopic_forces=True,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=True,
                solver_position_iteration_count=4,
                solver_velocity_iteration_count=0,
                sleep_threshold=0.005,
                stabilization_threshold=0.001,
            ),
            copy_from_source=False,
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=humanoid_H4_pose,
            joint_pos={".*": 0.0},
        ),
        actuators=humanoid_actuators,
    )
    humanoid_H5_cfg: ArticulationCfg = ArticulationCfg(
        prim_path="/World/OriginG1/humanoid_H5",
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"{ISAAC_NUCLEUS_DIR}/Robots/IsaacSim/Humanoid/humanoid_instanceable.usd",
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=True,
                max_depenetration_velocity=10.0,
                enable_gyroscopic_forces=True,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=True,
                solver_position_iteration_count=4,
                solver_velocity_iteration_count=0,
                sleep_threshold=0.005,
                stabilization_threshold=0.001,
            ),
            copy_from_source=False,
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=humanoid_H5_pose,
            joint_pos={".*": 0.0},
        ),
        actuators=humanoid_actuators,
    )
    humanoid_H6_cfg: ArticulationCfg = ArticulationCfg(
        prim_path="/World/OriginG1/humanoid_H6",
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"{ISAAC_NUCLEUS_DIR}/Robots/IsaacSim/Humanoid/humanoid_instanceable.usd",
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=True,
                max_depenetration_velocity=10.0,
                enable_gyroscopic_forces=True,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=True,
                solver_position_iteration_count=4,
                solver_velocity_iteration_count=0,
                sleep_threshold=0.005,
                stabilization_threshold=0.001,
            ),
            copy_from_source=False,
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=humanoid_H6_pose,
            joint_pos={".*": 0.0},
        ),
        actuators=humanoid_actuators,
    )
    humanoid_H7_cfg: ArticulationCfg = ArticulationCfg(
        prim_path="/World/OriginG1/humanoid_H7",
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"{ISAAC_NUCLEUS_DIR}/Robots/IsaacSim/Humanoid/humanoid_instanceable.usd",
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=True,
                max_depenetration_velocity=10.0,
                enable_gyroscopic_forces=True,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=True,
                solver_position_iteration_count=4,
                solver_velocity_iteration_count=0,
                sleep_threshold=0.005,
                stabilization_threshold=0.001,
            ),
            copy_from_source=False,
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=humanoid_H7_pose,
            joint_pos={".*": 0.0},
        ),
        actuators=humanoid_actuators,
    )
    humanoid_H8_cfg: ArticulationCfg = ArticulationCfg(
        prim_path="/World/OriginG1/humanoid_H8",
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"{ISAAC_NUCLEUS_DIR}/Robots/IsaacSim/Humanoid/humanoid_instanceable.usd",
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=True,
                max_depenetration_velocity=10.0,
                enable_gyroscopic_forces=True,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=True,
                solver_position_iteration_count=4,
                solver_velocity_iteration_count=0,
                sleep_threshold=0.005,
                stabilization_threshold=0.001,
            ),
            copy_from_source=False,
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=humanoid_H8_pose,
            joint_pos={".*": 0.0},
        ),
        actuators=humanoid_actuators,
    )
    humanoid_H1: Articulation = Articulation(humanoid_H1_cfg)
    humanoid_H2: Articulation = Articulation(humanoid_H2_cfg)
    humanoid_H3: Articulation = Articulation(humanoid_H3_cfg)
    humanoid_H4: Articulation = Articulation(humanoid_H4_cfg)
    humanoid_H5: Articulation = Articulation(humanoid_H5_cfg)
    humanoid_H6: Articulation = Articulation(humanoid_H6_cfg)
    humanoid_H7: Articulation = Articulation(humanoid_H7_cfg)
    humanoid_H8: Articulation = Articulation(humanoid_H8_cfg)

    contact_sensor_cfg: ContactSensorCfg = ContactSensorCfg(
        prim_path="/World/OriginG1/Robot/.*", history_length=3, track_air_time=True
    )
    contact_sensor: ContactSensor = ContactSensor(contact_sensor_cfg)
    # return the scene information
    scene_entities = {
        "unitree_g1": unitree_g1,
        # "object_collection": object_collection,
        "humanoid_H1": humanoid_H1, 
        "humanoid_H2": humanoid_H2, 
        "humanoid_H3": humanoid_H3, 
        "humanoid_H4": humanoid_H4, 
        "humanoid_H5": humanoid_H5, 
        "humanoid_H6": humanoid_H6, 
        "humanoid_H7": humanoid_H7, 
        "humanoid_H8": humanoid_H8, 
        "object_S1": object_S1, 
        "object_S2": object_S2, 
        "object_S3": object_S3, 
        "object_goal": object_goal
    }
    return scene_entities, contact_sensor, terrain_importer.env_origins

def object_local_2_w(object_local_pose, init_humanoid_pose_w):
    c_theta = torch.cos(init_humanoid_pose_w[:, 2])
    s_theta = torch.sin(init_humanoid_pose_w[:, 2])
    x = object_local_pose[:, 0] * c_theta - object_local_pose[:, 1] * s_theta + init_humanoid_pose_w[:, 0]
    y = object_local_pose[:, 0] * s_theta + object_local_pose[:, 1] * c_theta + init_humanoid_pose_w[:, 1]
    theta = object_local_pose[:, 2] + init_humanoid_pose_w[:, 2]
    theta[theta < -math.pi] += (math.pi * 2.0)
    theta[theta > math.pi] -= (math.pi * 2.0)
    return torch.stack([x, y, theta], dim=1)

def humanoid_w_2_init(robot_global_pose_isaac, init_humanoid_pose_w):
    dx = robot_global_pose_isaac[:, 0] - init_humanoid_pose_w[:, 0]
    dy = robot_global_pose_isaac[:, 1] - init_humanoid_pose_w[:, 1]
    c_theta = torch.cos(init_humanoid_pose_w[:, 2])
    s_theta = torch.sin(init_humanoid_pose_w[:, 2])
    x = dy * s_theta + dx * c_theta
    y = dy * c_theta - dx * s_theta
    theta = robot_global_pose_isaac[:, 2] - init_humanoid_pose_w[:, 2]
    theta[theta < -math.pi] += (math.pi * 2.0)
    theta[theta > math.pi] -= (math.pi * 2.0)
    return torch.stack([x, y, theta], dim=1)

def compute_init_humanoid_pose_w(robot_global_pose_isaac):
    init_x = robot_global_pose_isaac[:, 0] + OFFSET_X * torch.cos(robot_global_pose_isaac[:, 2])
    init_y = robot_global_pose_isaac[:, 1] + OFFSET_X * torch.sin(robot_global_pose_isaac[:, 2])
    return torch.stack([init_x, init_y, robot_global_pose_isaac[:, 2]], dim=1)

def scale_action(raw_action):
    v_max = 0.5
    omega_max = 1.0
    # split
    raw_v     = raw_action[..., 0]
    raw_omega = raw_action[..., 1]

    # squash + scale
    v = v_max * torch.sigmoid(raw_v)
    omega = omega_max * torch.tanh(raw_omega)
    scaled_action = torch.stack([v, omega], dim=-1)
    return scaled_action

def reset_robot(robot: Articulation, origin: torch.Tensor, device: torch.device):
    ############ reset robot ###############
    # poses
    root_state = robot.data.default_root_state.clone()
    pose_range = {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-3.14, 3.14)}
    range_list = [pose_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z", "roll", "pitch", "yaw"]]
    ranges = torch.tensor(range_list, device=device)
    rand_samples = math_utils.sample_uniform(ranges[:, 0], ranges[:, 1], (1, 6), device=device)
    positions = root_state[:, 0:3] + origin + rand_samples[:, 0:3]
    orientations_delta = math_utils.quat_from_euler_xyz(rand_samples[:, 3], rand_samples[:, 4], rand_samples[:, 5])
    orientations = math_utils.quat_mul(root_state[:, 3:7], orientations_delta)
    robot.write_root_pose_to_sim(torch.cat([positions, orientations], dim=-1))
    robot.write_root_velocity_to_sim(root_state[:, 7:])
    # joint state
    joint_pos, joint_vel = robot.data.default_joint_pos.clone(), robot.data.default_joint_vel.clone()
    robot.write_joint_state_to_sim(joint_pos, joint_vel)
    # reset the internal state
    robot.reset()
    ############ reset robot ###############

def set_obstacles(scene_entities, obs_dict_nav, human_num, static_obstacle_num, init_humanoid_pose_w, device):
    obstacles = obs_dict_nav['obstacles']
    
    for i in range(human_num):
        humanoid_id = 'humanoid_H' + str(i + 1)
        object_state = scene_entities[humanoid_id].data.default_root_state.clone()
        joint_pos = scene_entities[humanoid_id].data.default_joint_pos.clone()
        joint_vel = scene_entities[humanoid_id].data.default_joint_vel.clone()
        if obstacles[i, 3] == 0 and obstacles[i, 4] == 0:  # both vx and vy are zero
            theta_local = 0.0
        else:
            theta_local = np.arctan2(obstacles[i, 4], obstacles[i, 3])
        pose_local = torch.tensor([obstacles[i, 0], obstacles[i, 1], theta_local], dtype=torch.float32, device=device)
        pose_local = pose_local.unsqueeze(0)
        pose_global_isaac = object_local_2_w(pose_local, init_humanoid_pose_w)
        roll = torch.zeros_like(pose_global_isaac[:, 2], dtype=torch.float32, device=device)
        pitch = torch.zeros_like(pose_global_isaac[:, 2], dtype=torch.float32, device=device)
        quat = math_utils.quat_from_euler_xyz(roll, pitch, pose_global_isaac[:, 2])
        object_state[:, :2] = pose_global_isaac[:, :2]
        object_state[:, 3:7] = quat
        joint_pos[:, 10] = -0.3
        joint_pos[:, 13] = 0.3

        scene_entities[humanoid_id].write_root_link_pose_to_sim(object_state[:, :7])
        scene_entities[humanoid_id].write_root_link_velocity_to_sim(object_state[:, 7:])
        scene_entities[humanoid_id].write_joint_state_to_sim(joint_pos, joint_vel)
      
    for j in range(static_obstacle_num):
        object_id = 'object_S' + str(j + 1)
        object_state = scene_entities[object_id].data.default_root_state.clone()
      
        pose_local = torch.tensor([obstacles[human_num + j, 0], obstacles[human_num + j, 1], 0.0], dtype=torch.float32, device=device)
        pose_local = pose_local.unsqueeze(0)
        pose_global_isaac = object_local_2_w(pose_local, init_humanoid_pose_w)
        object_state[:, :2] = pose_global_isaac[:, :2]

        scene_entities[object_id].write_root_link_pose_to_sim(object_state[:, :7])
        scene_entities[object_id].write_root_link_velocity_to_sim(object_state[:, 7:])

    object_state = scene_entities["object_goal"].data.default_root_state.clone()
    pose_local = torch.tensor([4.0, 0.0, 0.0], dtype=torch.float32, device=device)  # local goal position is fixed
    pose_local = pose_local.unsqueeze(0)
    pose_global_isaac = object_local_2_w(pose_local, init_humanoid_pose_w)
    object_state[:, :2] = pose_global_isaac[:, :2]
    scene_entities["object_goal"].write_root_link_pose_to_sim(object_state[:, :7])
    scene_entities["object_goal"].write_root_link_velocity_to_sim(object_state[:, 7:])

def get_robot_observation_pose(robot: Articulation, commands: torch.Tensor, actions: torch.Tensor, motion_prim: MotionPrim, 
                               actuated_joint_ids: list[int]):
    # switch gaits as in AIMPEnv._get_observations (blending, foot-aware phase matching, waiting for touchdown)
    motion_prim.update_state_from_commands(torch.argmax(commands[:, 3:-1], dim=1), commands[:, -1] != 0.0)

    sensory_obs = {
        "base_ang_vel": robot.data.root_ang_vel_b.clone(),
        "base_projected_gravity": robot.data.projected_gravity_b.clone(),
        "joint_pos": robot.data.joint_pos[:, actuated_joint_ids] - robot.data.default_joint_pos[:, actuated_joint_ids],
        "joint_vel": robot.data.joint_vel[:, actuated_joint_ids] - robot.data.default_joint_vel[:, actuated_joint_ids],
    }
    # normalize_sensory_observations
    sensory_obs["base_ang_vel"] *= 0.2
    sensory_obs["joint_vel"] *= 0.05
    obs = torch.cat([tensor for tensor in sensory_obs.values() if tensor is not None] + [commands, actions], dim=-1)

    # motion primitive deviations (num_joints), sine and cosine of phase (2), frequency (1)
    motion_prim_deviations = robot.data.joint_pos[:, actuated_joint_ids] - motion_prim.get_current_motion_prims()
    phase_angle = 2.0 * math.pi * motion_prim.motion_prim_phase
    motion_prim_phases = torch.stack([torch.sin(phase_angle), torch.cos(phase_angle)], dim=-1)
    motion_prim_freqs = motion_prim.motion_prim_frequency.clone().unsqueeze(-1)
    motion_prim_freqs = 2.0 * (motion_prim_freqs - motion_prim.cfg.frequency_idx_range[0]) / \
        (motion_prim.cfg.frequency_idx_range[1] - motion_prim.cfg.frequency_idx_range[0]) - 1.0
    transition_progress = motion_prim.transition_progress().unsqueeze(-1)
    obs = torch.cat([obs, motion_prim_deviations, motion_prim_phases, motion_prim_freqs, transition_progress], dim=-1)
    
    xy_w = robot.data.root_pos_w[:, :2]  # (num_envs, 2)
    w, x, y, z = robot.data.root_quat_w.unbind(-1)
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw_w = torch.atan2(siny_cosp, cosy_cosp)
    yaw_w_2d = yaw_w.unsqueeze(-1)  # (num_envs, 1)
    robot_pose = torch.cat((xy_w, yaw_w_2d), dim=1)

    return obs, robot_pose

def run_simulator(sim: sim_utils.SimulationContext, robot: Articulation, scene_entities, 
                  contact_sensor: ContactSensor, origin: torch.Tensor, 
                  motion_prim: MotionPrim, actuated_joint_ids: list[int],
                  env_nav: CrowdSim, obs_dict_nav, info_nav, 
                  encoder_humanoid, encoder_lidar, actor, loco, device):
    """Runs the simulation loop."""
    # Define simulation stepping
    sim_dt = sim.get_physics_dt()
    sim_interval = 4
    total_steps = 250
    termination_base_height_threshold = 0.2
    termination_orientation_threshold = 0.8
    env_ids = [0]

    reset_robot(robot, origin, device)
    
    base_id, _ = contact_sensor.find_bodies("torso_link")
    
    motion_prim.reset(env_ids)
    #  x and y-axis linear velocity, yaw angular velocity commands, one-hot motion primitive choice, motionless flag
    commands_loco = torch.zeros(1, 3 + motion_prim.num_motion_prims + 1, device=device)
    # zero commands at reset: turn-in-place gait, standing still
    set_commands(commands_loco, torch.zeros(1, 3, device=device),
                 torch.full((1,), TURN_LEFT_PRIM_ID, dtype=torch.long, device=device), motion_prim.num_motion_prims)
    actions_loco = torch.zeros(1, 23 + 1, device=device)  # one is gait frequency
    obs_loco, robot_global_pose_isaac = get_robot_observation_pose(robot, commands_loco, actions_loco, motion_prim, actuated_joint_ids)

    init_humanoid_pose_w = compute_init_humanoid_pose_w(robot_global_pose_isaac)
    global_humanoid_pose_nav = humanoid_w_2_init(robot_global_pose_isaac, init_humanoid_pose_w)

    set_obstacles(scene_entities, obs_dict_nav, env_nav.human_num, env_nav.static_obstacle_num, init_humanoid_pose_w, device)
    
    # num_layers, current_batch_size, hidden_size,
    humanoid_hidden_states = torch.zeros(1, 1, HIDDEN_SIZE, device=device)
    humanoid_cell_states = torch.zeros(1, 1, HIDDEN_SIZE, device=device)
    hidden = (humanoid_hidden_states, humanoid_cell_states)
    # the navigation policy sees the locomotion observation without the gait block
    humanoid_obs_indices = gait_view_indices(obs_loco.shape[-1], GAIT_BLOCK_START, motion_prim.num_motion_prims, None).to(device)
    humanoid = torch.cat((obs_loco[:, humanoid_obs_indices], humanoid_hidden_states.detach().clone().squeeze(0)), dim=-1)

    lidar = obs_dict_nav['lidar']
    goal_action = obs_dict_nav['goal_action']
    lidar = torch.from_numpy(lidar).to(device).float().unsqueeze(0)
    goal_action = torch.from_numpy(goal_action).to(device).float().unsqueeze(0)

    # Simulate physics
    for i in range(total_steps):
        enc_humanoid = encoder_humanoid(humanoid)
        enc_lidar = encoder_lidar(lidar)
        state = torch.cat((enc_humanoid, enc_lidar, goal_action), dim=-1)
        actions_mean = actor(state)
        scaled_action = scale_action(actions_mean)
        zeros = torch.zeros(scaled_action.shape[0], 1, device=device)
        commands_nav = torch.cat((scaled_action[:, :1], zeros, scaled_action[:, 1:]), dim=1)
        # low linear velocity: turn in place with zero linear velocity, otherwise walk or run
        commands_for_loco, prim_ids = select_gait(commands_nav)
        set_commands(commands_loco, commands_for_loco, prim_ids, motion_prim.num_motion_prims)
        obs_loco, robot_global_pose_isaac = get_robot_observation_pose(robot, commands_loco, actions_loco, motion_prim, actuated_joint_ids)
        died = torch.zeros(1, dtype=torch.bool, device=device)
        for j in range(N_LOCO):
            actions_loco, hidden = loco(obs_loco, hidden)
            humanoid_hidden_states = hidden[0]
            actions_loco_clone = actions_loco.clone()
            motion_prim.advance_states(actions_loco_clone[:, 0])
            processed_actions = motion_prim.motion_prims + actions_loco_clone[:, 1:] * 0.5
            robot.set_joint_position_target(processed_actions, joint_ids=actuated_joint_ids)
            robot.write_data_to_sim()
            for k in range(sim_interval):
                # perform step
                sim.step()
                # update sim-time
                # update buffers
                robot.update(sim_dt)
            obs_loco, robot_global_pose_isaac = get_robot_observation_pose(robot, commands_loco, actions_loco, motion_prim, actuated_joint_ids)  
            net_contact_forces = contact_sensor.data.net_forces_w_history
            died = torch.any(torch.max(torch.norm(net_contact_forces[:, :, base_id], dim=-1), dim=1)[0] > 1.0, dim=1)
            died = torch.logical_or(died, robot.data.root_pos_w[:, 2] < termination_base_height_threshold)
            died = torch.logical_or(died, torch.acos(-robot.data.projected_gravity_b[:, 2]).abs() > termination_orientation_threshold)
            indices_dones_humanoid = torch.where(died)[0].tolist()
            if len(indices_dones_humanoid):
                break
        
        global_humanoid_pose_nav_new = humanoid_w_2_init(robot_global_pose_isaac, init_humanoid_pose_w)
        nav_dx = global_humanoid_pose_nav_new[:, 0] - global_humanoid_pose_nav[:, 0]
        nav_dy = global_humanoid_pose_nav_new[:, 1] - global_humanoid_pose_nav[:, 1]
        nav_dtheta = global_humanoid_pose_nav_new[:, 2] - global_humanoid_pose_nav[:, 2]
        nav_dtheta[nav_dtheta < -math.pi] += (math.pi * 2.0)
        nav_dtheta[nav_dtheta > math.pi] -= (math.pi * 2.0)
        # linear_v, angular_v, x, y, yaw, terminate_humanoid, truncate_humanoid
        actions_nav_tensor_update = torch.zeros(1, 7, dtype=torch.float32, device=device)
        actions_nav_tensor_update[:, 0] = torch.sqrt(nav_dx ** 2 + nav_dy ** 2) / NAV_TIME_STEP  # linear v
        actions_nav_tensor_update[:, 1] = nav_dtheta / NAV_TIME_STEP    # angular v
        actions_nav_tensor_update[:, 2:5] = global_humanoid_pose_nav_new.clone()
        actions_nav_tensor_update[:, 5] = died.float()
        global_humanoid_pose_nav = global_humanoid_pose_nav_new.clone()
        actions_nav_update = actions_nav_tensor_update.detach().cpu().numpy().flatten()

        obs_dict_nav, _, terminated_nav, truncated_nav, info_nav = env_nav.step(actions_nav_update)

        set_obstacles(scene_entities, obs_dict_nav, env_nav.human_num, env_nav.static_obstacle_num, init_humanoid_pose_w, device)

        lidar = obs_dict_nav['lidar']
        goal_action = obs_dict_nav['goal_action']
        humanoid = torch.cat((obs_loco[:, humanoid_obs_indices], humanoid_hidden_states.detach().clone().squeeze(0)), dim=-1)
        lidar = torch.from_numpy(lidar).to(device).float().unsqueeze(0)
        goal_action = torch.from_numpy(goal_action).to(device).float().unsqueeze(0)
        if terminated_nav or truncated_nav:
            print('terminated_nav or truncated_nav', terminated_nav, truncated_nav)
            break
    np.savez_compressed('visualize_episode.npz', **info_nav['log_env'])
    env_nav.close()


def main():
    """Main function."""

    # Set python, numpy, and torch seeds for uniform environment behaviors
    random.seed(GLOBAL_SEED)
    np.random.seed(GLOBAL_SEED)
    torch.manual_seed(GLOBAL_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(GLOBAL_SEED)

    # walk-only policies used before the multi-gait policy
    # path_nav = './logs/nav/asymmetric_rl/2026-06-15_18-48-30/exported'
    # path_loco = './logs/rsl_rl/vaimp_distill/2026-05-02_10-50-02/exported'
    # TODO: navigation policy trained by train_lidar.py with the multi-gait policy, exported by play_lidar.py
    path_nav = ''
    # TODO: multi-gait student (VAIMP-MultiGait-Distill-v0) exported by scripts_loco/rsl_rl/play.py
    path_loco = ''
    filename_encoder_humanoid = 'encoder_humanoid.pt'
    filename_encoder_lidar = 'encoder_lidar.pt'
    filename_actor = 'actor.pt'
    filename_loco = 'policy.pt'

    load_path_encoder_humanoid = os.path.join(path_nav, filename_encoder_humanoid)
    load_path_encoder_lidar = os.path.join(path_nav, filename_encoder_lidar)
    load_path_actor = os.path.join(path_nav, filename_actor)
    load_path_loco = os.path.join(path_loco, filename_loco)

    # Map to the correct device (e.g., 'cpu' or 'cuda:0')
    device = torch.device('cuda:0')

    # Load the models
    loaded_encoder_humanoid = torch.jit.load(load_path_encoder_humanoid, map_location=device)
    loaded_encoder_lidar = torch.jit.load(load_path_encoder_lidar, map_location=device)
    loaded_actor = torch.jit.load(load_path_actor, map_location=device)
    loaded_loco = torch.jit.load(load_path_loco, map_location=device)

    # Set them to evaluation mode for inference
    loaded_encoder_humanoid.eval()
    loaded_encoder_lidar.eval()
    loaded_actor.eval()
    loaded_loco.eval()

    env_nav = CrowdSim()
    obs_dict_nav, info_nav = env_nav.reset()
    print('human num: ', env_nav.human_num)
    print('object num: ', env_nav.static_obstacle_num)

    # Initialize the simulation context
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=0.005))
    # Set main camera
    sim.set_camera_view(eye=[2.5, 2.5, 2.5], target=[0.0, 0.0, 0.0])
    # design scene
    scene_entities, contact_sensor, scene_origins = design_scene(obs_dict_nav, env_nav.human_num, env_nav.static_obstacle_num)
    scene_origins = torch.tensor(scene_origins.detach().clone(), device=sim.device)
    
    print("[INFO]: Setup complete...")

    robot: Articulation = scene_entities["unitree_g1"]

    origin: torch.tensor = scene_origins[ORIGIN_INDEX].unsqueeze(0)

    # Play the simulator
    sim.reset()
    # Now we are ready!

    actuated_joint_names = [
        ".*_hip_yaw_joint",
        ".*_hip_roll_joint",
        ".*_hip_pitch_joint",
        ".*_knee_joint",
        "waist_yaw_joint",
        ".*_ankle_pitch_joint", 
        ".*_ankle_roll_joint",
        ".*_shoulder_pitch_joint",
        ".*_shoulder_roll_joint",
        ".*_shoulder_yaw_joint",
        ".*_elbow_joint",
        ".*_wrist_roll_joint",
    ]
    actuated_joint_ids, _ = robot.find_joints(actuated_joint_names)

    # same motion primitives and gait transitions as VAIMP-Nav-MultiGait-Distill-v0
    motion_prim_cfg: MotionPrimCfg = MotionPrimCfg()
    motion_prim_cfg.motion_data_filenames = {name: GAIT_MOTION_PRIMS[name][0] for name in MOTION_PRIM_NAMES}
    motion_prim_cfg.motion_data_vel = {name: GAIT_MOTION_PRIMS[name][1] for name in MOTION_PRIM_NAMES}
    motion_prim_cfg.foot_aware_transitions = True
    motion_prim_cfg.defer_transitions_to_touchdown = True
    motion_prim = MotionPrim(
            motionless_pose=robot.data.default_joint_pos[0, actuated_joint_ids],
            device=device,
            num_envs=1,
            num_joints=23,
            cfg=motion_prim_cfg,
        )
    
    # joint_names = scene_entities["humanoid_H1"].joint_names
    # print("Joint Names:", joint_names)
    # Joint Names: ['lower_waist:0', 'lower_waist:1', 'right_upper_arm:0', 'right_upper_arm:2', 
    # 'left_upper_arm:0', 'left_upper_arm:2', 'pelvis', 'right_lower_arm', 'left_lower_arm', 
    # 'right_thigh:0', 'right_thigh:1', 'right_thigh:2', 'left_thigh:0', 'left_thigh:1', 'left_thigh:2', 
    # 'right_shin', 'left_shin', 'right_foot:0', 'right_foot:1', 'left_foot:0', 'left_foot:1']

    # Run the simulator
    run_simulator(sim, robot, scene_entities,
                  contact_sensor, origin, 
                  motion_prim, actuated_joint_ids, env_nav, obs_dict_nav, info_nav,
                  loaded_encoder_humanoid, loaded_encoder_lidar, loaded_actor, loaded_loco, device)


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
