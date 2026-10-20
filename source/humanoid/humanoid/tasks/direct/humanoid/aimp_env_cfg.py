from isaaclab.assets import ArticulationCfg
from isaaclab.envs import ViewerCfg
import isaaclab.envs.mdp as mdp
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
import isaaclab.sim as sim_utils
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR

from modules.motion_prim import MotionPrimCfg

from .g1_env_cfg import G1FlatEnvCfg

from humanoid.robots.unitree import UNITREE_G1_23DOF_CFG
from .terrains import GRAVEL_TERRAINS_CFG
from .events import randomize_rigid_body_com


@configclass
class AIMPEnvCfg(G1FlatEnvCfg):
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

    acc_penalized_joint_names = [".*_hip_.*", ".*_knee_joint"]
    torque_penalized_joint_names = [".*_hip_.*", ".*_knee_joint"]

    # Action space is frequency (1) and joint position offsets (num_joints)
    num_joints = 23
    action_space = 1 + num_joints
    frequency_action_scale = 1.0
    offset_action_scale = 0.5

    # Observation space is added with the extra actions and commands
    # base angular velocity, projected gravity vector, joint position, joint velocity, previous actions, velocity commands
    observation_space = 3 + 3 + num_joints + num_joints + action_space + 3

    # whether to use base linear velocity observations
    use_base_lin_vel_obs = False
    if use_base_lin_vel_obs:
        observation_space += 3

    # whether to normalize sensory observations
    normalize_sensory_observations = True

    # Motion primitive manager config
    motion_prim_cfg: MotionPrimCfg = MotionPrimCfg()

    # Visualization
    debug_vis = True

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

    # Use gravel terrains
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=GRAVEL_TERRAINS_CFG,
        max_init_terrain_level=GRAVEL_TERRAINS_CFG.num_rows - 1,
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

    # termination thresholds
    terminate_by_base_height = True
    termination_base_height_threshold = 0.2
    terminate_by_orientation = True
    termination_orientation_threshold = 0.8

    # Reward scales
    imitation_reward_scale = 8.0
    yaw_rate_reward_scale = 6.0
    lin_vel_reward_scale = 6.0
    feet_air_time_reward_scale = 20.0
    base_height_reward_scale = 0.0

    z_vel_reward_scale = -0.5
    joint_torque_reward_scale = -1.0e-4
    joint_accel_reward_scale = -5.0e-7
    action_rate_reward_scale = -0.1
    frequency_action_reward_scale = -2.5
    flat_orientation_reward_scale = -3.0

    # Extra regularization rewards
    ang_vel_reward_scale = -0.15
    feet_contact_force_reward_scale = -1.0e-3
    feet_slide_reward_scale = -0.25
    undesired_contact_reward_scale = -1.0  # Only applicable when using the G1 model with full collisions

    # For sim-to-real
    feet_alignment_reward_scale = 0.0

    # Stance foot yaw slip: penalizes |yaw rate| of feet in contact (pivoting on a planted foot), 0 disables
    foot_yaw_slip_reward_scale = 0.0

    # Keep the feet apart: penalty on the horizontal ankle distance below feet_min_distance (m)
    feet_min_distance = 0.2
    feet_min_distance_reward_scale = 0.0
    # Terrain curriculum by yaw tracking and survival instead of walked distance (for turning in place)
    curriculum_by_yaw_tracking = False
    # Walked-distance curriculum with the thresholds scaled by the share of the episode with a nonzero linear velocity
    # command (at least curriculum_min_walking_fraction), for command mixes with turning in place
    curriculum_by_walking_time = False
    curriculum_min_walking_fraction = 0.5
    # Spawn anywhere within +-spawn_xy_range (m) of each terrain tile's center instead of on its central
    # platform, e.g. on slopes and box edges, at the highest terrain point within spawn_footprint_radius (m)
    spawn_across_terrain = False
    spawn_xy_range = 3.0
    spawn_footprint_radius = 0.2
    spawn_clearance = 0.02
    spawn_points_per_tile = 200
    # Turning-aware imitation: straight-line references (walk, run) leave turning to the yaw rate reward, and
    # turning needs some joints to leave the reference. Their imitation error is scaled by
    # 1 - relax * min(|wz command| / imitation_turn_relax_full_wz, 1). {joint name regex: relax in [0, 1]};
    # empty: plain imitation of all joints
    imitation_turn_relax: dict = {}
    imitation_turn_relax_full_wz = 0.5  # rad/s

    # Choose motion primitive 0 for yaw commands >= 0 and 1 otherwise instead of at random
    # (turning in place: primitive 0 turns left, 1 turns right)
    motion_prim_by_yaw_sign = False

    # x-axis linear velocity command limits (m/s)
    scaled_lin_vel_x_command_limits = [0.0, 1.0]

    # whether to include motion primitive phase and joint angles in observations
    use_motion_prims_in_obs = True

    # whether to distill terrain info for teacher-student framework
    distill = False

    # whether to sample commands
    # keep it always True
    sample_commands = True

    # whether to add global pose into critic observation
    add_global_pose = False

    def __post_init__(self):
        super().__post_init__()

        # Simulation config
        self.sim.dt = 1.0 / 200.0

        # Match sensor update periods
        self.contact_sensor.update_period = self.sim.dt

        # Commands
        self.commands.lin_vel_x_ranges = (0.0, 1.0)
        self.commands.lin_vel_y_ranges = (0.0, 0.0)
        self.commands.ang_vel_z_ranges = (-1.0, 1.0)

        self.commands.heading_tracking_envs_prob = 0.7
        self.commands.standing_still_envs_prob = 0.1

        # Limit motion primitive choice
        self.motion_prim_cfg.motion_data_filenames = {
            "walkslow_loop": "resampled_walkslow_loop_reduce.npz",
        }

        self.motion_prim_cfg.motion_data_vel = {
            "walkslow_loop": 1.0,
        }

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

        self.events.resample_commands.interval_range_s = (5, 5)

        self.events.push_robot = EventTerm(
            func=mdp.push_by_setting_velocity,
            mode="interval",
            interval_range_s=(8, 12),
            params={"velocity_range": {"x": (-0.707, 0.707), "y": (-0.707, 0.707)}},
        )

        # Add one-hot encoded gait style to the commands included in the observation space
        self.observation_space += len(self.motion_prim_cfg.motion_data_filenames) + 1

        if self.use_motion_prims_in_obs:
            # motion primitive deviations (num_joints), sine and cosine of phase (2), frequency (1)
            self.observation_space += self.num_joints + 2 + 1

        self.state_space = self.observation_space
        if not self.use_base_lin_vel_obs:
            self.state_space += 3


@configclass
class AIMPEnvCfg_PLAY(AIMPEnvCfg):
    # Viewer
    # viewer = ViewerCfg(eye=(2.5, 2.5, 2.5), lookat=(0.0, 0.0, 0.0), origin_type="asset_body", env_index=0, asset_name="robot", body_name="torso_link")

    def __post_init__(self):
        super().__post_init__()

        self.terrain.terrain_type = "plane"

        # make a smaller scene for play
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5

        # disable randomization for play
        self.observation_noises.enable = False

        # remove random pushing
        self.events.base_external_force_torque = None
        self.events.push_robot = None

        # fix initial pose
        self.events.reset_base = None

        # remove physical parameter randomization
        self.events.add_base_mass = None
        self.events.randomize_foot_frictions = None
        self.events.randomize_base_com_position = None
        self.events.randomize_actuator_gains = None

        # Fix the motion primitive manager initialization
        self.motion_prim_cfg.use_fixed_initialization = True

        # Fix commands
        self.commands.lin_vel_x_ranges = (0.0, 1.0)
        self.commands.lin_vel_y_ranges = (0.0, 0.0)
        self.commands.ang_vel_z_ranges = (1.0, 1.0)

        self.commands.sample_heading_tracking_envs = False
        self.commands.heading_tracking_envs_prob = 1.0
        self.commands.heading_target_ranges = (0.0, 0.0)

        self.commands.sample_standing_still_envs = True
        self.commands.standing_still_envs_prob = 0.2
