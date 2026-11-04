# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import math

import isaaclab.envs.mdp as mdp
import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg
from isaaclab.envs import DirectRLEnvCfg, ViewerCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, patterns
from isaaclab.sim import SimulationCfg, PhysxCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import UniformNoiseCfg
import isaaclab.terrains as terrain_gen
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR, ISAACLAB_NUCLEUS_DIR

from isaaclab.markers import VisualizationMarkersCfg
from isaaclab.markers.config import BLUE_ARROW_X_MARKER_CFG, GREEN_ARROW_X_MARKER_CFG

from isaaclab_assets.robots.unitree import G1_MINIMAL_CFG, G1_CFG
from humanoid.robots.unitree import UNITREE_G1_23DOF_CFG
from .terrains import ROUGH_TERRAINS_CFG, ROUGH_TERRAINS_NAV_CFG

from .events import resample_velocity_commands
from .events import randomize_rigid_body_com


@configclass
class EventCfg:
    """Configuration for randomization."""

    # on startup
    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.8, 0.8),
            "dynamic_friction_range": (0.6, 0.6),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
        },
    )

    add_base_mass = None
    randomize_foot_frictions = None
    randomize_base_com_position = None
    randomize_actuator_gains = None

    # on reset
    base_external_force_torque = EventTerm(
        func=mdp.apply_external_force_torque,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),
            "force_range": (0.0, 0.0),
            "torque_range": (0.0, 0.0),
        },
    )

    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-3.14, 3.14)},
            "velocity_range": {
                "x": (0.0, 0.0),
                "y": (0.0, 0.0),
                "z": (0.0, 0.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (0.0, 0.0),
            },
        },
    )

    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={
            "position_range": (1.0, 1.0),
            "velocity_range": (0.0, 0.0),
        },
    )

    # interval
    resample_commands = EventTerm(
        func=resample_velocity_commands,
        mode="interval",
        interval_range_s=(10, 10),
        params={},
    )

    push_robot = None


@configclass
class CommandsCfg:
    # command velocity ranges
    lin_vel_x_ranges = (0.0, 1.0)
    lin_vel_y_ranges = (0.0, 0.0)
    ang_vel_z_ranges = (-1.0, 1.0)

    # randomly sample envs to be given stand still commands
    sample_standing_still_envs = True
    standing_still_envs_prob = 0.02

    # probability of a zero forward velocity command (turning in place with the sampled yaw command)
    turn_in_place_envs_prob = 0.0

    # randomly sample envs to be given heading tracking commands instead of constant angular velocity
    sample_heading_tracking_envs = True
    heading_tracking_envs_prob = 1.0
    heading_target_ranges = (-math.pi, math.pi)
    heading_tracking_kp = 0.5


@configclass
class ObservationNoisesCfg:
    enable = True
    noises = {
        "base_lin_vel": UniformNoiseCfg(n_min=-0.1, n_max=0.1),
        "base_ang_vel": UniformNoiseCfg(n_min=-0.2, n_max=0.2),
        "base_projected_gravity": UniformNoiseCfg(n_min=-0.05, n_max=0.05),
        "joint_pos": UniformNoiseCfg(n_min=-0.01, n_max=0.01),
        "joint_vel": UniformNoiseCfg(n_min=-1.5, n_max=1.5),
        "height_scan": UniformNoiseCfg(n_min=-0.1, n_max=0.1),
    }


@configclass
class G1FlatEnvCfg(DirectRLEnvCfg):
    # env
    episode_length_s = 20.0
    decimation = 4
    action_scale = 0.5
    action_space = 23
    observation_space = 81
    state_space = 0
    # sim-to-real action latency randomization: each episode, every env draws d ~ U{lo..hi} and holds the previous
    # joint target for the first d physics substeps of each policy step (decimation 4 -> 5 ms per substep; (0, 4)
    # spans 0-20 ms, d = decimation being a constant one-policy-step delay). None disables. Added 2026-10-30 after
    # the walk student chattered at 25 Hz on the G1 (a latency-driven limit cycle absent in sim).
    action_delay_substeps = None

    # sim-to-real actuator latency randomization: each episode, every env draws tau ~ U(lo, hi) seconds and the
    # applied joint target follows the commanded one through a first-order lag (per-substep EMA with
    # alpha = dt / (tau + dt)). Unlike the transport delay above, gait-frequency content passes nearly intact
    # (tau = 20 ms: ~10 deg phase lag at 1.5 Hz) while ~25 Hz chatter is attenuated to ~30% with ~72 deg lag,
    # so training stays easy but crisp high-frequency corrections stop paying off. None disables.
    actuator_lag_tau_s = None

    # whether to normalize sensory observations
    normalize_sensory_observations = False

    # joint names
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
    
    torso_joint_names = ["torso_joint"]
    ankle_joint_names = [".*_ankle_pitch_joint", ".*_ankle_roll_joint"]
    hip_joint_names = [".*_hip_yaw_joint", ".*_hip_roll_joint"]
    arm_joint_names = [
        ".*_shoulder_pitch_joint",
        ".*_shoulder_roll_joint",
        ".*_shoulder_yaw_joint",
        ".*_elbow_pitch_joint",
        ".*_elbow_roll_joint",
    ]

    # penalize these joints
    acc_penalized_joint_names = [".*_hip_.*", ".*_knee_joint"]
    torque_penalized_joint_names = [".*_hip_.*", ".*_knee_joint"]

    # commands
    commands: CommandsCfg = CommandsCfg()
    sample_commands = True

    # curriculum - irrelevant for flat env
    enable_curriculum = False

    # observation noises
    observation_noises: ObservationNoisesCfg = ObservationNoisesCfg()

    # simulation
    sim: SimulationCfg = SimulationCfg(
        dt=1 / 200,
        render_interval=decimation,
        physx=PhysxCfg(gpu_max_rigid_patch_count=10 * 2**15),
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
    )
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
        visual_material=sim_utils.MdlFileCfg(
            mdl_path=f"{ISAACLAB_NUCLEUS_DIR}/Materials/TilesMarbleSpiderWhiteBrickBondHoned/TilesMarbleSpiderWhiteBrickBondHoned.mdl",
            project_uvw=True,
            texture_scale=(0.25, 0.25),
        ),
        debug_vis=False,
    )

    # scene
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=4096, env_spacing=4.0, replicate_physics=True)

    # events
    events: EventCfg = EventCfg()

    # robot
    robot: ArticulationCfg = G1_MINIMAL_CFG.replace(prim_path="/World/envs/env_.*/Robot")
    contact_sensor: ContactSensorCfg = ContactSensorCfg(
        prim_path="/World/envs/env_.*/Robot/.*", history_length=3, track_air_time=True
    )

    # lights
    light = sim_utils.DomeLightCfg(
        intensity=750.0,
        texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
    )

    # termination thresholds
    terminate_by_base_height = True
    termination_base_height_threshold = 0.32
    terminate_by_orientation = False
    termination_orientation_threshold = 0.8

    # reward scales
    lin_vel_reward_scale = 1.0
    yaw_rate_reward_scale = 1.0
    feet_air_time_reward_scale = 0.75

    # penalty scales
    z_vel_reward_scale = -0.2
    ang_vel_reward_scale = -0.05
    joint_torque_reward_scale = -2.0e-6
    joint_accel_reward_scale = -1.0e-7
    action_rate_reward_scale = -0.005
    flat_orientation_reward_scale = -1.0

    termination_reward_scale = -200.0
    feet_slide_reward_scale = -0.1
    joint_pos_limit_reward_scale = -1.0
    joint_deviation_hip_reward_scale = -0.1
    joint_deviation_arm_reward_scale = -0.1
    joint_deviation_torso_reward_scale = -0.1

    # Visualization
    debug_vis = True

    goal_vel_visualizer_cfg: VisualizationMarkersCfg = GREEN_ARROW_X_MARKER_CFG.replace(
        prim_path="/Visuals/Command/velocity_goal"
    )
    current_vel_visualizer_cfg: VisualizationMarkersCfg = BLUE_ARROW_X_MARKER_CFG.replace(
        prim_path="/Visuals/Command/velocity_current"
    )
    goal_vel_visualizer_cfg.markers["arrow"].scale = (0.5, 0.5, 0.5)
    current_vel_visualizer_cfg.markers["arrow"].scale = (0.5, 0.5, 0.5)

    # whether to distill terrain info for teacher-student framework
    distill = False

    # whether to add global pose into critic observation
    add_global_pose = False

    nav_mode = False

    def __post_init__(self):
        pass


class G1FlatEnvCfg_PLAY(G1FlatEnvCfg):
    # Viewer
    viewer = ViewerCfg(eye=(2.5, 2.5, 2.5), lookat=(0.0, 0.0, 0.0), origin_type="asset_body", env_index=0, asset_name="robot", body_name="torso_link")

    def __post_init__(self) -> None:
        # post init of parent
        super().__post_init__()

        # make a smaller scene for play
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5

        # disable randomization for play
        self.observation_noises.enable = False

        # remove random pushing
        self.events.base_external_force_torque = None
        self.events.push_robot = None

        # remove command resampling
        self.events.resample_commands = None

        # remove feet friction randomization
        self.events.randomize_foot_frictions = None

        # Commands
        self.commands.lin_vel_x_ranges = (1.0, 1.0)
        self.commands.lin_vel_y_ranges = (0.0, 0.0)
        self.commands.ang_vel_z_ranges = (0.0, 0.0)


@configclass
class G1RoughEnvCfg(G1FlatEnvCfg):
    # Use G1 robot model from Unitree instead of Isaac Lab's
    robot: ArticulationCfg = UNITREE_G1_23DOF_CFG.replace(prim_path="/World/envs/env_.*/Robot")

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

    torso_joint_names = ["waist_yaw_joint"]
    ankle_joint_names = [".*_ankle_pitch_joint", ".*_ankle_roll_joint"]
    hip_joint_names = [".*_hip_yaw_joint", ".*_hip_roll_joint", ".*_hip_pitch_joint"]
    arm_joint_names = [
        ".*_shoulder_pitch_joint",
        ".*_shoulder_roll_joint",
        ".*_shoulder_yaw_joint",
        ".*_elbow_joint",
        ".*_wrist_roll_joint",
    ]

    # Height scanner for perceptive locomotion
    # Height scanner for perceptive locomotion
    height_scanner = RayCasterCfg(
        prim_path="/World/envs/env_.*/Robot/torso_link",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[1.6, 1.0]),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
    )

    # Underfoot height scanner for feet at edge penalty
    right_foot_height_scanner = RayCasterCfg(
        prim_path="/World/envs/env_.*/Robot/right_ankle_roll_link",
        offset=RayCasterCfg.OffsetCfg(pos=(0.05, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.05, size=[0.15, 0.05]),
        debug_vis=True,
        mesh_prim_paths=["/World/ground"],
    )

    left_foot_height_scanner = RayCasterCfg(
        prim_path="/World/envs/env_.*/Robot/left_ankle_roll_link",
        offset=RayCasterCfg.OffsetCfg(pos=(0.05, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.05, size=[0.15, 0.05]),
        debug_vis=True,
        mesh_prim_paths=["/World/ground"],
    )

    # whether to normalize sensory observations
    normalize_sensory_observations = True

    observation_space = 81 + 187

    distill = False

    # Terrain and curriculum
    enable_curriculum = True

    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=ROUGH_TERRAINS_CFG,  # ROUGH_TERRAINS_CFG for loco, ROUGH_TERRAINS_NAV_CFG for nav
        # terrain_generator=UNEVEN_TERRAINS_CFG,
        max_init_terrain_level=5,
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        visual_material=sim_utils.MdlFileCfg(
            mdl_path=f"{ISAACLAB_NUCLEUS_DIR}/Materials/TilesMarbleSpiderWhiteBrickBondHoned/TilesMarbleSpiderWhiteBrickBondHoned.mdl",
            project_uvw=True,
            texture_scale=(0.25, 0.25),
        ),
        debug_vis=False,
    )
    terrain.terrain_generator.curriculum = enable_curriculum

    # reward-related
    acc_penalized_joint_names = [".*_hip_.*", ".*_knee_joint"]
    torque_penalized_joint_names = [".*_hip_.*", ".*_knee_joint", ".*_ankle_.*"]

    # termination thresholds
    terminate_by_base_height = True
    termination_base_height_threshold = 0.2
    terminate_by_orientation = True
    termination_orientation_threshold = 0.8

    # Reward-related parameters
    # target base height to track
    target_base_height = 0.75

    # link names to penalize contact on
    undesired_contact_link_names = [
        'pelvis',
        '.*_hip_pitch_link',
        '.*_hip_roll_link',
        '.*_hip_yaw_link',
        '.*_knee_link',
        '.*_shoulder_pitch_link',
        '.*_shoulder_roll_link',
        '.*_shoulder_yaw_link',
        '.*_elbow_link',
        '.*_wrist_roll_rubber_hand',
    ]

    # terrain types to penalize feet at edge on
    edge_terrains = [
        terrain_gen.MeshPyramidStairsTerrainCfg,
        terrain_gen.MeshInvertedPyramidStairsTerrainCfg,
        terrain_gen.MeshGapTerrainCfg,
        terrain_gen.MeshPitTerrainCfg,
        terrain_gen.MeshBoxTerrainCfg,
        terrain_gen.MeshRandomGridTerrainCfg,
        terrain_gen.HfPyramidStairsTerrainCfg,
        terrain_gen.HfInvertedPyramidStairsTerrainCfg,
        terrain_gen.HfSteppingStonesTerrainCfg,
    ]
    
    # reward scales
    termination_reward_scale = 0.0  # -200.0

    yaw_rate_reward_scale = 5.0
    lin_vel_reward_scale = 5.0
    feet_air_time_reward_scale = 25.0
    base_height_reward_scale = 0.0

    z_vel_reward_scale = -0.0
    joint_torque_reward_scale = -1.0e-5
    joint_accel_reward_scale = -5.0e-8
    action_rate_reward_scale = -0.1
    flat_orientation_reward_scale = -2.0

    # Extra regularization rewards
    ang_vel_reward_scale = -0.1
    feet_contact_force_reward_scale = -1.0e-4  # -5.0e-4
    feet_slide_reward_scale = -0.25
    undesired_contact_reward_scale = -3.0  # -1.0  # Only applicable when using the G1 model with full collisions
    joint_pos_limit_reward_scale = -0.0

    # For sim-to-real
    stationary_turn_reward_scale = -0.0
    feet_distance_reward_scale = -0.25

    # Visual AI-MP-specific rewards
    feet_stumble_reward_scale = -1.0  # -3.0
    feet_at_edge_reward_scale = -15.0
    cheat_reward_scale = -2.0
    airborne_reward_scale = -1.0

    # Visualization
    debug_vis = True

    def __post_init__(self):
        super().__post_init__()

        self.sim.physx.gpu_max_rigid_patch_count = 10 * 2**15

        # 200 Hz physics, 50 Hz policy
        self.sim.dt = 1 / 200.0

        # Match sensor update periods
        self.height_scanner.update_period = self.decimation * self.sim.dt
        self.contact_sensor.update_period = self.sim.dt

        # Commands
        self.commands.lin_vel_x_ranges = (0.0, 1.0)
        self.commands.lin_vel_y_ranges = (0.0, 0.0)
        self.commands.ang_vel_z_ranges = (-1.0, 1.0)

        # self.commands.heading_tracking_envs_prob = 0.7
        # self.commands.standing_still_envs_prob = 0.1

        # Events
        self.events.add_base_mass = EventTerm(
            func=mdp.randomize_rigid_body_mass,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),
                # "mass_distribution_params": (-3.0, 3.0),
                "mass_distribution_params": (-1.0, 5.0),
                "operation": "add",
            },
        )

        self.events.randomize_foot_frictions = EventTerm(
            func=mdp.randomize_rigid_body_material,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=".*_ankle_roll_link"),
                # "static_friction_range": (0.5, 1.25),
                # "dynamic_friction_range": (0.5, 1.25),
                "static_friction_range": (0.2, 2.0),
                "dynamic_friction_range": (0.2, 2.0),
                "restitution_range": (0.0, 0.0),
                "num_buckets": 256,
                "make_consistent": True,
            },
        )

        self.events.randomize_base_com_position = EventTerm(
            func=randomize_rigid_body_com,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),
                "com_range": {"x": (-0.03, 0.03), "y": (-0.03, 0.03), "z": (-0.03, 0.03)},
            },
        )

        self.events.randomize_actuator_gains = EventTerm(
            func=mdp.randomize_actuator_gains,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
                "stiffness_distribution_params": (0.8, 1.2),
                "damping_distribution_params": (0.8, 1.2),
                "operation": "scale",
            }
        )

        # resample
        self.events.resample_commands.interval_range_s = (0.4, 5)

        self.events.push_robot = EventTerm(
            func=mdp.push_by_setting_velocity,
            mode="interval",
            interval_range_s=(8, 12),
            params={"velocity_range": {"x": (-0.707, 0.707), "y": (-0.707, 0.707)}},
        )



@configclass
class G1RoughEnvCfg_PLAY(G1RoughEnvCfg):
    # Viewer
    # viewer = ViewerCfg(eye=(2.5, 2.5, 2.5), lookat=(0.0, 0.0, 0.0), origin_type="asset_body", env_index=0, asset_name="robot", body_name="torso_link")

    def __post_init__(self):
        # post init of parent
        super().__post_init__()

        # make a smaller scene for play
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5

        # spawn the robot randomly in the grid (instead of their terrain levels)
        self.terrain.max_init_terrain_level = None
        # reduce the number of terrains to save memory
        if self.terrain.terrain_generator is not None:
            self.terrain.terrain_generator.curriculum = False

        # disable randomization for play
        self.observation_noises.enable = False

        # remove random pushing
        self.events.base_external_force_torque = None
        self.events.push_robot = None

        # remove command resampling
        self.events.resample_commands = None

        # remove feet friction randomization
        self.events.randomize_foot_frictions = None

        # fix initial pose
        self.events.reset_base = None

        # remove physical parameter randomization
        self.events.add_base_mass = None
        self.events.randomize_base_com_position = None
        self.events.randomize_actuator_gains = None

@configclass
class G1RoughDistillEnvCfg(G1RoughEnvCfg):
    observation_space = 81 - 3
    distill = True

@configclass
class G1RoughDistillEnvCfg_PLAY(G1RoughEnvCfg_PLAY):
    observation_space = 81 - 3
    distill = True


