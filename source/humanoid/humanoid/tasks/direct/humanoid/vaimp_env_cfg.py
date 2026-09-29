from isaaclab.assets import ArticulationCfg
from isaaclab.envs import ViewerCfg
import isaaclab.envs.mdp as mdp
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
import isaaclab.sim as sim_utils
from isaaclab.sensors import RayCasterCfg, patterns
import isaaclab.terrains as terrain_gen
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR

from .aimp_env_cfg import AIMPEnvCfg
from .g1_env_cfg import EventCfg

from .terrains import ROUGH_TERRAINS_CFG, ROUGH_TERRAINS_NAV_CFG

# For baseline comparison
from isaaclab_assets.robots.unitree import G1_CFG

@configclass
class VAIMPEventCfg(EventCfg):

    startup_pd_gains = EventTerm(
        func=mdp.randomize_actuator_gains,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "stiffness_distribution_params": (0.8, 1.2),
            "damping_distribution_params": (0.8, 1.2),
            "operation": "scale",
        },
    )

    add_base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),
            "mass_distribution_params": (-3.0, 3.0),
            "operation": "add",
        },
    )

    scale_link_masses = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "mass_distribution_params": (0.8, 1.2),
            "operation": "scale",
        },
    )


@configclass
class VAIMPEnvCfg(AIMPEnvCfg):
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
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
    )

    left_foot_height_scanner = RayCasterCfg(
        prim_path="/World/envs/env_.*/Robot/left_ankle_roll_link",
        offset=RayCasterCfg.OffsetCfg(pos=(0.05, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.05, size=[0.15, 0.05]),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
    )

    # whether to use base linear velocity observations
    use_base_lin_vel_obs = True   # please always keep it True for teacher-student policy
    # use_base_lin_vel_obs = False   # otherwise, set it as False

    # whether to normalize sensory observations
    normalize_sensory_observations = True

    # Visualization
    debug_vis = True

    # Terrain and curriculum
    enable_curriculum = True

    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=ROUGH_TERRAINS_CFG,  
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

    # termination thresholds
    terminate_by_base_height = True
    termination_base_height_threshold = 0.2
    terminate_by_orientation = True
    termination_orientation_threshold = 0.8

    # Reward-related parameters
    # target base height to track
    target_base_height = 0.75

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

    # Reward scales
    imitation_reward_scale = 6.0
    yaw_rate_reward_scale = 5.0
    lin_vel_reward_scale = 5.0
    feet_air_time_reward_scale = 25.0
    base_height_reward_scale = 0.0

    z_vel_reward_scale = -0.0
    joint_torque_reward_scale = -1.0e-5
    joint_accel_reward_scale = -5.0e-8
    action_rate_reward_scale = -0.1
    frequency_action_reward_scale = -2.5
    flat_orientation_reward_scale = -2.0

    # Extra regularization rewards
    ang_vel_reward_scale = -0.1
    feet_contact_force_reward_scale = -1.0e-3   # -1.0e-4, original 
    feet_slide_reward_scale = -0.25
    undesired_contact_reward_scale = -3.0  # -1.0  # Only applicable when using the G1 model with full collisions

    # For sim-to-real, 2026-04-29_17-06-04, -0.1
    feet_alignment_reward_scale = -0.1

    # Visual AI-MP-specific rewards
    feet_stumble_reward_scale = -1.0  # -3.0
    feet_at_edge_reward_scale = -15.0
    cheat_reward_scale = -2.0
    airborne_reward_scale = -1.0

    # x-axis linear velocity command limits (m/s)
    scaled_lin_vel_x_command_limits = [0.0, 1.5]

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

        # 200 Hz physics, 50 Hz policy
        self.sim.dt = 1 / 200.0

        # Match sensor update periods
        self.height_scanner.update_period = self.decimation * self.sim.dt
        self.contact_sensor.update_period = self.sim.dt

        # Commands
        self.commands.heading_tracking_envs_prob = 0.7
        self.commands.lin_vel_x_ranges = (0.0, 1.0)   # original
        self.commands.lin_vel_y_ranges = (0.0, 0.0)
        self.commands.ang_vel_z_ranges = (-1.0, 1.0)

        # resample
        self.events.resample_commands.interval_range_s = (0.2, 4)
        # self.events.resample_commands.interval_range_s = (5, 5)

        # Limit motion primitive choice
        self.motion_prim_cfg.motion_data_filenames = {
            "walkslow_loop": "resampled_walkslow_loop_reduce.npz",
            # "run_loop": "modified_run-hug.npz",
        }

        self.motion_prim_cfg.motion_data_vel = {
            "walkslow_loop": 1.0,
            "run_loop": 1.0,
        }

        # Recalculate observation space
        self.observation_space = 3 + 3 + self.num_joints + self.num_joints + self.action_space + 3
        if self.use_base_lin_vel_obs:
            self.observation_space += 3
        self.observation_space += len(self.motion_prim_cfg.motion_data_filenames) + 1

        # motion primitive deviations (num_joints), sine and cosine of phase (2), frequency (1)
        if self.use_motion_prims_in_obs:
            self.observation_space += self.num_joints + 2 + 1

        self.state_space = self.observation_space + 187
        if not self.use_base_lin_vel_obs:
            self.state_space += 3

        self.observation_space += 187


@configclass
class VAIMPDistillEnvCfg(VAIMPEnvCfg):

    # whether to use base linear velocity observations
    use_base_lin_vel_obs = False   # please always keep it True for teacher-student policy

    # whether to distill terrain info for teacher-student framework
    distill = True

    def __post_init__(self):
        super().__post_init__()

        # Recalculate observation space
        # 3 angular velocity, 3 gravity, 3 user command
        self.observation_space = 3 + 3 + self.num_joints + self.num_joints + self.action_space + 3
        self.observation_space += len(self.motion_prim_cfg.motion_data_filenames) + 1

        # motion primitive deviations (num_joints), sine and cosine of phase (2), frequency (1)
        if self.use_motion_prims_in_obs:
            self.observation_space += self.num_joints + 2 + 1

        self.state_space = self.observation_space + 3 + 187  # with 3 body linear velocities  

@configclass
class VAIMPNavEnvCfg(VAIMPEnvCfg):

    # whether to sample commands
    # keep it always False because the commands are from navigation policy
    sample_commands = False

    # whether to add global pose into critic observation
    add_global_pose = True

    # enable terrain curriculum
    enable_curriculum = False

    nav_mode = True

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 50  # same as navigation time limit
        # remove command resampling
        self.events.resample_commands = None
        # spawn the robot randomly in the grid (instead of their terrain levels)
        self.terrain.max_init_terrain_level = None
        if self.terrain.terrain_generator is not None:
            self.terrain.terrain_generator.curriculum = False

        ############# no disturbance or no noise
        # disable randomization for play
        self.observation_noises.enable = False

        # remove random pushing
        self.events.base_external_force_torque = None
        self.events.push_robot = None

        # remove feet friction randomization
        self.events.randomize_foot_frictions = None

        # remove VAIMP-specific domain randomizations
        if isinstance(self.events, VAIMPEventCfg):

            self.events.startup_pd_gains = None
            self.events.add_base_mass = None
            self.events.scale_link_masses = None

@configclass
class VAIMPNavDistillEnvCfg(VAIMPEnvCfg):

    # whether to sample commands
    # keep it always False because the commands are from navigation policy
    sample_commands = False

    # whether to add global pose into critic observation
    add_global_pose = True

    # enable terrain curriculum
    enable_curriculum = False

    # whether to use base linear velocity observations
    use_base_lin_vel_obs = False   # please always keep it True for teacher-student policy

    # whether to distill terrain info for teacher-student framework
    distill = True

    nav_mode = True

    def __post_init__(self):
        super().__post_init__()

        self.episode_length_s = 50  # same as navigation time limit
        # remove command resampling
        self.events.resample_commands = None
        # spawn the robot randomly in the grid (instead of their terrain levels)
        self.terrain.max_init_terrain_level = None
        if self.terrain.terrain_generator is not None:
            self.terrain.terrain_generator.curriculum = False

        ############# no disturbance or no noise
        # disable randomization for play
        self.observation_noises.enable = False

        # remove random pushing
        self.events.base_external_force_torque = None
        self.events.push_robot = None

        # remove feet friction randomization
        self.events.randomize_foot_frictions = None

        # remove VAIMP-specific domain randomizations
        if isinstance(self.events, VAIMPEventCfg):

            self.events.startup_pd_gains = None
            self.events.add_base_mass = None
            self.events.scale_link_masses = None

        # Recalculate observation space
        self.observation_space = 3 + 3 + self.num_joints + self.num_joints + self.action_space + 3
        self.observation_space += len(self.motion_prim_cfg.motion_data_filenames) + 1

        # motion primitive deviations (num_joints), sine and cosine of phase (2), frequency (1)
        if self.use_motion_prims_in_obs:
            self.observation_space += self.num_joints + 2 + 1

        self.state_space = self.observation_space + 3 + 187  # with 3 body linear velocities  

@configclass
class VAIMPEnvCfg_PLAY(VAIMPEnvCfg):
    # Viewer
    # viewer = ViewerCfg(eye=(2.5, 2.5, 2.5), lookat=(0.0, 0.0, 0.0), origin_type="asset_body", env_index=0, asset_name="robot", body_name="torso_link")

    def __post_init__(self):
        super().__post_init__()

        # match the render interval to policy frequency (during training, this is set to lower)
        self.sim.render_interval = self.decimation

        # make a smaller scene for play
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5

        # spawn the robot randomly in the grid (instead of their terrain levels)
        self.terrain.max_init_terrain_level = None
        # reduce the number of terrains to save memory
        if self.terrain.terrain_generator is not None:
            self.terrain.terrain_generator.num_rows = 5
            self.terrain.terrain_generator.num_cols = 5
            self.terrain.terrain_generator.curriculum = False

        # disable randomization for play
        self.observation_noises.enable = False

        # remove random pushing
        self.events.base_external_force_torque = None
        self.events.push_robot = None

        # remove command resampling
        # self.events.resample_commands = None

        # remove feet friction randomization
        self.events.randomize_foot_frictions = None

        # remove VAIMP-specific domain randomizations
        if isinstance(self.events, VAIMPEventCfg):

            self.events.startup_pd_gains = None
            self.events.add_base_mass = None
            self.events.scale_link_masses = None

        # Fix the motion primitive manager initialization
        self.motion_prim_cfg.use_fixed_initialization = True

        self.commands.lin_vel_x_ranges = (0.0, 0.0)  
        self.commands.lin_vel_y_ranges = (0.0, 0.0)
        self.commands.ang_vel_z_ranges = (-0.7, 0.7)

@configclass
class VAIMPDistillEnvCfg_PLAY(VAIMPDistillEnvCfg):
    # Viewer
    # viewer = ViewerCfg(eye=(2.5, 2.5, 2.5), lookat=(0.0, 0.0, 0.0), origin_type="asset_body", env_index=0, asset_name="robot", body_name="torso_link")

    def __post_init__(self):
        super().__post_init__()

        # match the render interval to policy frequency (during training, this is set to lower)
        self.sim.render_interval = self.decimation

        # make a smaller scene for play
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5

        # spawn the robot randomly in the grid (instead of their terrain levels)
        self.terrain.max_init_terrain_level = None
        # reduce the number of terrains to save memory
        if self.terrain.terrain_generator is not None:
            self.terrain.terrain_generator.num_rows = 5
            self.terrain.terrain_generator.num_cols = 5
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

        # remove VAIMP-specific domain randomizations
        if isinstance(self.events, VAIMPEventCfg):

            self.events.startup_pd_gains = None
            self.events.add_base_mass = None
            self.events.scale_link_masses = None

        # Fix the motion primitive manager initialization
        self.motion_prim_cfg.use_fixed_initialization = True

        self.commands.lin_vel_x_ranges = (0.0, 0.0) 
        self.commands.lin_vel_y_ranges = (0.0, 0.0)
        self.commands.ang_vel_z_ranges = (-0.7, 0.7) 



# Motion primitive files and nominal velocity factors of the gaits
GAIT_MOTION_PRIMS = {
    "walkslow_loop": ("resampled_walkslow_loop_reduce.npz", 1.0),
    # one gait cycle of modified_run-hug.npz, see scripts_loco/trim_reference_cycle.py
    "run_loop": ("modified_run-hug_cycle.npz", 1.0),
    # Symmetric in-place turning pair from humanoid_loconavi (kimodo_turning_v3), nominal 0.6 rad/s
    "turn_left_medium_sym": ("kimodo_turning_v3/resampled_kimodo_turn_left_medium_sym.npz", 0.0),
    "turn_right_medium_sym": ("kimodo_turning_v3/resampled_kimodo_turn_right_medium_sym.npz", 0.0),
}


def set_motion_prims(cfg, prim_names):
    """Load the given motion primitives, correcting the observation/state spaces computed in the
    parent __post_init__ for the size of the one-hot motion primitive choice."""
    num_prims_before = len(cfg.motion_prim_cfg.motion_data_filenames)
    cfg.motion_prim_cfg.motion_data_filenames = {name: GAIT_MOTION_PRIMS[name][0] for name in prim_names}
    cfg.motion_prim_cfg.motion_data_vel = {name: GAIT_MOTION_PRIMS[name][1] for name in prim_names}
    num_prims_delta = len(prim_names) - num_prims_before
    cfg.observation_space += num_prims_delta
    cfg.state_space += num_prims_delta


def configure_gaits(cfg, gait_sampling_probs):
    """Gait-conditioned locomotion: sample walk / run / turn-in-place per command resampling.

    Walk and run track (vx in gait_moving_lin_vel_x_range, wz); turn has vx = 0 and uses the
    turn left/right reference by the sign of wz, |wz| < 0.1 is standing.
    """
    prim_names = [cfg.gait_prims[g] for g in ("walk", "run") if g in gait_sampling_probs]
    if "turn" in gait_sampling_probs:
        prim_names += [cfg.gait_prims["turn_left"], cfg.gait_prims["turn_right"]]
    set_motion_prims(cfg, prim_names)
    cfg.gait_sampling_probs = gait_sampling_probs

    if "turn" in gait_sampling_probs:
        # Follow the turn reference's alternating swing feet and do not pivot on a planted foot
        cfg.gait_contact_match_reward_scale = 3.0
        cfg.foot_yaw_slip_reward_scale = -1.0


def configure_gait_transitions(cfg):
    """Smooth gait switching: foot-aware phase matching, switching at touchdown, periodic phase
    encoding and a transition progress observation. Must match between training and deployment."""
    cfg.motion_prim_cfg.foot_aware_transitions = True
    cfg.motion_prim_cfg.defer_transitions_to_touchdown = True
    cfg.phase_encoding_2pi = True
    if not cfg.use_gait_transition_obs:
        cfg.use_gait_transition_obs = True
        cfg.observation_space += 1
        cfg.state_space += 1


def configure_multi_gait(cfg):
    """One policy for walk, run, turn left and turn right; the gait is part of the command."""
    configure_gaits(cfg, {"walk": 0.35, "run": 0.35, "turn": 0.3})
    cfg.gait_moving_lin_vel_x_range = (0.3, 1.0)  # below 0.3 m/s the turn-in-place gait is used
    configure_gait_transitions(cfg)


@configclass
class VAIMPMultiGaitEnvCfg(VAIMPEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        configure_multi_gait(self)


@configclass
class VAIMPMultiGaitDistillEnvCfg(VAIMPDistillEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        configure_multi_gait(self)


@configclass
class VAIMPMultiGaitEnvCfg_PLAY(VAIMPEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        configure_multi_gait(self)
        self.commands.ang_vel_z_ranges = (-0.7, 0.7)


@configclass
class VAIMPMultiGaitDistillEnvCfg_PLAY(VAIMPDistillEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        configure_multi_gait(self)
        self.commands.ang_vel_z_ranges = (-0.7, 0.7)


@configclass
class VAIMPNavMultiGaitDistillEnvCfg(VAIMPNavDistillEnvCfg):
    """Navigation env for the frozen multi-gait student (walk, run, turn left, turn right).

    Commands and gaits come from the navigation loop through AIMPEnv.set_commands.
    """

    def __post_init__(self):
        super().__post_init__()
        set_motion_prims(self, ["walkslow_loop", "run_loop", "turn_left_medium_sym", "turn_right_medium_sym"])
        configure_gait_transitions(self)
