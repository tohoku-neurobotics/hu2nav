import copy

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
    # latency randomization (transport delay / first-order actuator lag, see g1_env_cfg.py) stays DISABLED: a 0-20 ms
    # transport delay was too harsh (the run teacher cannot bootstrap under it and the walk converges well below the
    # no-delay baseline), and earlier no-latency policies did not chatter on the G1, so the 25 Hz arm-led target
    # chatter (2026-10-30) is fixed at its source instead: the arm-fixed walk reference (*_armfix.npz, arms constant
    # like the run-hug reference) plus the arm action-rate penalty below (user decision 2026-10-31).
    action_delay_substeps = None
    actuator_lag_tau_s = None

    # the hardware chatter sits in the arm targets: penalize arm action jitter specifically
    arm_action_rate_reward_scale = -0.5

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
    # the walk/run references go straight: free the turning joints from imitation while turning
    imitation_turn_relax = {
        ".*_hip_yaw_joint": 1.0,
        ".*_hip_roll_joint": 0.5,
        "waist_yaw_joint": 0.5,
    }
    yaw_rate_reward_scale = 5.0
    lin_vel_reward_scale = 5.0
    feet_air_time_reward_scale = 25.0
    # also reward/penalize air time when turning in place (|wz| command > 0.1): without it, short double-hops are free
    # exactly where the swing reference asks for clearance
    feet_air_time_on_turn = False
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
    # Swing foot height: squared shortfall of the sole below feet_swing_height_target (m) above the terrain under the
    # foot, weighted by tanh(2 |foot horizontal speed|) so that planted feet are not penalized; 0 disables
    feet_swing_height_reward_scale = 0.0
    feet_swing_height_target = 0.08
    # heel and toe contact spheres of the ankle roll link (G1 MJCF): centres in the link frame and radius; flat on the
    # ground the link origin is 0.05 m above the sole
    feet_sole_points = [[-0.05, 0.025, -0.03], [-0.05, -0.025, -0.03], [0.12, 0.03, -0.03], [0.12, -0.03, -0.03]]
    feet_sole_radius = 0.02
    # Swing foot reference: squared shortfall of the sole below the reference foot clearance at the current phase
    # (references annotated by scripts_loco/add_reference_feet_clearance.py); 0 disables
    feet_swing_reference_reward_scale = 0.0
    # Feet flat: squared sine of the tilt of each foot in contact (sin^2 15 deg = 0.067); 0 disables
    feet_flat_reward_scale = 0.0

    # Training schedule by PPO iteration (VAIMPEnv._apply_schedule), None disables. From schedule_nav_iteration the
    # commands are narrowed to schedule_nav_commands (lin_vel_x_ranges, ang_vel_z_ranges) and the curriculum distance
    # to schedule_nav_curriculum_distance_scale; schedule_ramp_targets (reward scale name -> value) are interpolated
    # linearly from their configured values over schedule_ramp_iterations (start, end)
    schedule_nav_iteration = None
    schedule_nav_commands = None
    schedule_nav_curriculum_distance_scale = None
    schedule_ramp_iterations = None
    schedule_ramp_targets = None
    # environment steps per PPO iteration (num_steps_per_env); train.py sets it with the resumed iteration
    schedule_steps_per_iteration = 48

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

        # the teacher handles every terrain level: spread the students evenly over all levels instead of a
        # curriculum
        self.enable_curriculum = False
        self.terrain.max_init_terrain_level = None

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
        self.action_delay_substeps = None
        self.actuator_lag_tau_s = None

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
        self.action_delay_substeps = None
        self.actuator_lag_tau_s = None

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
        self.action_delay_substeps = None
        self.actuator_lag_tau_s = None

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

        self.commands.lin_vel_x_ranges = (0.0, 1.0)
        self.commands.lin_vel_y_ranges = (0.0, 0.0)
        self.commands.ang_vel_z_ranges = (-1.0, 1.0)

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
        self.action_delay_substeps = None
        self.actuator_lag_tau_s = None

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

        self.commands.lin_vel_x_ranges = (0.0, 1.0)
        self.commands.lin_vel_y_ranges = (0.0, 0.0)
        self.commands.ang_vel_z_ranges = (-1.0, 1.0)



@configclass
class VAIMPNavRunDistillEnvCfg(VAIMPNavDistillEnvCfg):
    """Navigation env for the frozen run student (it also turns in place).

    Motion primitive: 0 run_loop. The navigation loop sets commands through AIMPEnv.set_commands.
    """

    def __post_init__(self):
        super().__post_init__()

        # same number of primitives as the walk reference, so the observation sizes are unchanged
        # ("modified_run-hug_blend.npz": slow bins blend toward jogging in place at the native cadence instead of
        # stretching the cycle, speeds 0-3.2 m/s; see scripts_loco/make_speed_blend_reference.py)
        self.motion_prim_cfg.motion_data_filenames = {
            "run_loop": "modified_run-hug.npz",
        }
        self.motion_prim_cfg.motion_data_vel = {
            "run_loop": 1.0,
        }


@configclass
class VAIMPNavRunBlendDistillEnvCfg(VAIMPNavDistillEnvCfg):
    """Navigation env for the frozen run-blend student (VAIMP-RunBlend-Distill-v0): the speed-blend run reference
    whose slow bins jog in place at the native cadence, so slow commands and turning in place step with both feet.

    Motion primitive: 0 run_loop. The navigation loop sets commands through AIMPEnv.set_commands.
    """

    def __post_init__(self):
        super().__post_init__()
        self.motion_prim_cfg.motion_data_filenames = {
            "run_loop": "modified_run-hug_blend.npz",
        }
        self.motion_prim_cfg.motion_data_vel = {
            "run_loop": 1.0,
        }


def configure_walk_wide(cfg, speed_blend=False):
    """Single walking gait that also turns in place, like the run student.

    The reference is the walkslow_loop made left/right symmetric with a wider stance (hip roll +-6 deg compensated at
    the ankle roll, toe-out +-3 deg): lateral feet gap 0.32-0.36 m instead of 0.10-0.20 m, as in the run reference.
    Feet closer than feet_min_distance are penalized, and a share of the commands are turns in place (zero forward
    velocity); the terrain curriculum discounts the time spent turning in place.

    speed_blend uses the reference whose slow frequency bins blend toward stepping in place at the native cadence
    (scripts_loco/make_speed_blend_reference.py) instead of stretching the cycle: the speed axis reaches 0 m/s with
    the air time capped at the native swing time, and the slowest bins step in place (for turning in place).
    """
    cfg.motion_prim_cfg.motion_data_filenames = {
        "walk_wide": "resampled_walkslow_loop_wide_blend.npz" if speed_blend else "resampled_walkslow_loop_wide.npz",
    }
    cfg.motion_prim_cfg.motion_data_vel = {
        "walk_wide": 1.0,
    }
    cfg.feet_min_distance = 0.25
    cfg.feet_min_distance_reward_scale = -50.0
    cfg.commands.turn_in_place_envs_prob = 0.2
    # time turning in place would otherwise count against the walked-distance curriculum
    cfg.curriculum_by_walking_time = True


def configure_walk_wide_nav(cfg):
    """The wide walk restricted to the navigation commands (up to 0.5 m/s forward, 0.7 rad/s yaw) with a small margin.

    The walked distance for moving up a terrain level shrinks with the top speed.
    """
    configure_walk_wide(cfg)
    cfg.commands.lin_vel_x_ranges = (0.0, 0.6)
    cfg.commands.ang_vel_z_ranges = (-0.8, 0.8)
    cfg.curriculum_distance_scale = 0.6


@configclass
class VAIMPWalkWideEnvCfg(VAIMPEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        configure_walk_wide(self)


@configclass
class VAIMPWalkWideDistillEnvCfg(VAIMPDistillEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        configure_walk_wide(self)


@configclass
class VAIMPWalkWideEnvCfg_PLAY(VAIMPEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        configure_walk_wide(self)


@configclass
class VAIMPWalkWideDistillEnvCfg_PLAY(VAIMPDistillEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        configure_walk_wide(self)


def configure_walk_wide_nav_lift(cfg):
    """configure_walk_wide_nav against two hardware problems of the first navigation student (model_11040): the foot on
    the turning side pivots instead of stepping when turning in place (lift < 2 cm, the other foot 4-7 cm), and the body
    leans back 5-8 deg when walking.
    - feet_swing_reference: each foot has to rise as high as the reference foot at the current phase. The reference keeps
      stepping when turning in place, but no other term asks for it there (the air time reward needs a forward command).
    - flat_orientation -2 -> -100: a 6 deg lean cost 0.02 per second, now about 1.1 (imitation gives up to 6).
    - feet_flat -20: the first teacher with the swing reward (2026-10-23_08-41-55, model_24996) stood on its toes,
      heels 12-18 deg up for 70-95% of the stance, as the swing reward then measured the foot height at the ankle,
      which a raised heel lifts; it now takes the lowest toe or heel point. A 15 deg tilt costs about 1.3 per second
      per foot, the reference's stance tilt of about 5 deg 0.15.
    - feet_swing_reference -1000 -> -300 with the corrected sole height: at -1000 the fine-tune from model_24996
      (2026-10-23_13-16-54, stopped at 25920) marched, lifting the feet 11-20 cm (reference 7.8 cm) with 0.4-0.6 s
      swings, walking 0.3-0.4 m/s at a 0.5 command and turning ~1.0 rad/s at 0.7.
    """
    configure_walk_wide_nav(cfg)
    cfg.feet_swing_reference_reward_scale = -300.0
    cfg.flat_orientation_reward_scale = -100.0
    cfg.feet_flat_reward_scale = -20.0


@configclass
class VAIMPNavWalkWideDistillEnvCfg(VAIMPNavDistillEnvCfg):
    """Navigation env for the frozen wide-walk student (VAIMP-WalkWideNavLift-Distill-v0), commanded up to 0.5 m/s
    forward and 0.7 rad/s yaw by the navigation policy.

    Motion primitive: 0 walk_wide. The navigation loop sets commands through AIMPEnv.set_commands.
    """

    def __post_init__(self):
        super().__post_init__()
        configure_walk_wide_nav_lift(self)


@configclass
class VAIMPNavWalkBlendDistillEnvCfg(VAIMPNavDistillEnvCfg):
    """Navigation env for the frozen walk-blend taper student (VAIMP-WalkBlend-Distill-v0): the tapered speed-blend
    wide-walk reference whose slow bins step in place at a 0.80 s cycle, so turning in place steps naturally with
    both feet. Plain VAIMPNavDistillEnvCfg + reference swap, as the student's own training recipe.

    Motion primitive: 0 walkslow_loop. The navigation loop sets commands through AIMPEnv.set_commands.
    """

    def __post_init__(self):
        super().__post_init__()
        self.motion_prim_cfg.motion_data_filenames = {
            "walkslow_loop": "resampled_walkslow_loop_wide_blend_taper_armfix.npz",
        }
        self.motion_prim_cfg.motion_data_vel = {
            "walkslow_loop": 1.0,
        }


def configure_walk_wide_nav_schedule(cfg, speed_blend=False):
    """The staged training of the navigation teacher (2026-10-23_14-35-09_walk_wide_nav_flat_teacher, model_26995) in a
    single run from scratch, 22000 iterations, keeping the yaw rate commands at +-1.0 rad/s throughout (the navigation
    policy turns up to 1.0 rad/s):
    - 0-15000: configure_walk_wide, commands 0-1.0 m/s and +-1.0 rad/s, upright -2, no swing reference or flat-foot
      penalty (stages 1-2: walk_wide_teacher_curriculum, 15000 iterations there and 10000 here, and walk_wide_teacher_sym;
      symmetry is on from the start here)
    - 15000: forward commands narrowed to 0-0.6 m/s (yaw rate still +-1.0 rad/s), curriculum distance 0.6 (stage 3,
      configure_walk_wide_nav narrowed the yaw rate to +-0.8 rad/s as well)
    - 17000-19000: swing reference 0 -> -300, upright -2 -> -100, feet flat 0 -> -20 linearly (stages 4-5,
      configure_walk_wide_nav_lift), held until the end
    Trained from scratch with all of these from the first iteration (2026-10-23_21-34-57_walk_wide_nav_flat_scratch_teacher,
    15000 iterations) the teacher brought the feet within 4-7 cm when walking and turning at 0.7 rad/s, drifted forward
    0.11-0.16 m/s when turning in place and walked 0.32-0.36 m/s at a 0.5 command.

    speed_blend: see configure_walk_wide (reference whose slow bins step in place at the native cadence).
    """
    configure_walk_wide(cfg, speed_blend)
    cfg.commands.lin_vel_x_ranges = (0.0, 1.0)
    cfg.commands.ang_vel_z_ranges = (-1.0, 1.0)
    cfg.curriculum_distance_scale = 1.0
    cfg.feet_swing_reference_reward_scale = 0.0
    cfg.flat_orientation_reward_scale = -2.0
    cfg.feet_flat_reward_scale = 0.0
    cfg.schedule_nav_iteration = 15000
    cfg.schedule_nav_commands = {"lin_vel_x_ranges": (0.0, 0.6), "ang_vel_z_ranges": (-1.0, 1.0)}
    cfg.schedule_nav_curriculum_distance_scale = 0.6
    cfg.schedule_ramp_iterations = (17000, 19000)
    cfg.schedule_ramp_targets = {
        "feet_swing_reference_reward_scale": -300.0,
        "flat_orientation_reward_scale": -100.0,
        "feet_flat_reward_scale": -20.0,
    }


@configclass
class VAIMPWalkWideNavScheduleEnvCfg(VAIMPEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        configure_walk_wide_nav_schedule(self)


@configclass
class VAIMPWalkWideBlendEnvCfg(VAIMPEnvCfg):
    """The wide walk teacher on the speed-blend reference (resampled_walkslow_loop_wide_blend.npz): the slow frequency
    bins step in place at the native cadence instead of stretching the cycle, so the speed axis reaches 0 m/s with
    bounded air time and turning in place has a stepping reference. Plain configure_walk_wide otherwise (no training
    stages: the staged penalties addressed problems of the time-stretched slow bins)."""

    def __post_init__(self):
        super().__post_init__()
        configure_walk_wide(self, speed_blend=True)


@configclass
class VAIMPWalkWideBlendEnvCfg_PLAY(VAIMPEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        configure_walk_wide(self, speed_blend=True)


@configclass
class VAIMPWalkWideBlendLiftEnvCfg(VAIMPEnvCfg):
    """The wide walk teacher on the speed-blend reference, from scratch, with BOTH feet stepping symmetrically when
    turning in place (no pivot foot, as the run gait turns). Three ingredients on top of configure_walk_wide, learned
    from the resumed-fine-tune trials (deleted):
    - the blend reference's feet_clearance_phase from the step-in-place anchor (--clearance_from_anchor, peak 9.6 cm,
      above 2 cm 77% of the loop): the min-over-blend target (6.1 cm/43%) let the inner foot stay planted;
    - feet_air_time_on_turn: the air-time term also acts at turn-in-place commands, else double-hops are free there.
      NOT from the start: both from-scratch attempts with it on from iteration 0 collapsed (episode length stuck at
      ~20-40 by iteration 600-2000, airborne penalty 10x the healthy runs - an early hop-for-air-time attractor),
      with the symmetry runner (2026-10-27_11-17-08) and with the plain runner alike. It is scheduled below as a
      0 -> 1 ramp target, so it turns on (truthy) just past the ramp start, with the mature policy it was designed for;
    - the configure_walk_wide_nav_lift penalties ramped in late (as the schedule teacher) and held:
      feet_swing_reference 0 -> -300, flat_orientation -2 -> -100, feet_flat 0 -> -20 over iterations 11400-13400.
    Commands stay configure_walk_wide's (no nav narrowing)."""

    def __post_init__(self):
        super().__post_init__()
        configure_walk_wide(self, speed_blend=True)
        # 0.0/1.0 instead of bool: the schedule interpolates it, and the env reads it by truthiness (aimp_env.py)
        self.feet_air_time_on_turn = 0.0
        self.schedule_ramp_iterations = (11400, 13400)
        self.schedule_ramp_targets = {
            "feet_air_time_on_turn": 1.0,  # single swings, not double-hops, when turning in place
            "feet_swing_reference_reward_scale": -300.0,
            "flat_orientation_reward_scale": -100.0,
            "feet_flat_reward_scale": -20.0,
        }


@configclass
class VAIMPRunBlendEnvCfg(VAIMPEnvCfg):
    """The run teacher on the speed-blend run reference (modified_run-hug_blend.npz, speeds 0-3.2 m/s): the slow
    frequency bins jog in place at the native cadence instead of stretching the cycle
    (scripts_loco/make_speed_blend_reference.py)."""

    def __post_init__(self):
        super().__post_init__()
        # one primitive, as many as the walk reference: the observation sizes computed above stay valid
        self.motion_prim_cfg.motion_data_filenames = {
            "run_loop": "modified_run-hug_blend.npz",
        }
        self.motion_prim_cfg.motion_data_vel = {
            "run_loop": 1.0,
        }
        # 3x the base contact-force penalty: the 2026-10-30 arm fine-tune landed ~5-11% harder than the
        # 2026-10-26 teacher (louder foot strikes on hardware, 2026-11-02); kept moderate to not hurt tracking
        self.feet_contact_force_reward_scale = -3.0e-3
        # the default clip saturates at 700 N while run landings peak at ~2000 N (6 BW) — the first contact
        # fine-tune (model_18258) changed nothing because the peaks sat in the zero-gradient region; raise the
        # ceiling so the penalty is linear through the whole observed range (max seen 8.9 BW ~ 3050 N)
        self.feet_contact_force_clip = 2800.0


@configclass
class VAIMPRunBlendDistillEnvCfg(VAIMPDistillEnvCfg):
    """Student distillation of the run-blend teacher (modified_run-hug_blend.npz, speeds 0-3.2 m/s)."""

    def __post_init__(self):
        super().__post_init__()
        self.motion_prim_cfg.motion_data_filenames = {
            "run_loop": "modified_run-hug_blend.npz",
        }
        self.motion_prim_cfg.motion_data_vel = {
            "run_loop": 1.0,
        }


@configclass
class VAIMPRunBlendEnvCfg_PLAY(VAIMPEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        self.motion_prim_cfg.motion_data_filenames = {
            "run_loop": "modified_run-hug_blend.npz",
        }
        self.motion_prim_cfg.motion_data_vel = {
            "run_loop": 1.0,
        }


@configclass
class VAIMPRunBlendDistillEnvCfg_PLAY(VAIMPDistillEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        self.motion_prim_cfg.motion_data_filenames = {
            "run_loop": "modified_run-hug_blend.npz",
        }
        self.motion_prim_cfg.motion_data_vel = {
            "run_loop": 1.0,
        }


@configclass
class VAIMPWalkBlendEnvCfg(VAIMPEnvCfg):
    """The walk teacher on the tapered speed-blend wide-walk reference
    (resampled_walkslow_loop_wide_blend_taper_armfix.npz, speeds 0-1.89 m/s): the slow frequency bins step in place and their
    cadence quickens linearly to a 0.80 s cycle / 0.36 s swings at zero speed (make_speed_blend_reference.py
    --inplace_len 40), the in-place stepping rate the run-blend teacher proved natural on this robot. Deliberately the
    exact run-blend teacher recipe otherwise (plain VAIMPEnvCfg, VAIMPPPORunnerCfg, 12000 iterations): no
    feet_min_distance, no scheduled swing/orientation/flat ramps, no feet_air_time_on_turn, no mirror loss. The
    2026-10-27 BlendLift teacher showed that shaping rewards cannot fix an in-place cadence that is too slow to
    balance (1.52 s cycle): the policy minces double-taps against it; the reference's cadence decides the stepping."""

    def __post_init__(self):
        super().__post_init__()
        # one primitive, as many as the base cfg: the observation sizes computed above stay valid
        self.motion_prim_cfg.motion_data_filenames = {
            "walkslow_loop": "resampled_walkslow_loop_wide_blend_taper_armfix.npz",
        }
        self.motion_prim_cfg.motion_data_vel = {
            "walkslow_loop": 1.0,
        }


@configclass
class VAIMPWalkBlendEnvCfg_PLAY(VAIMPEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        self.motion_prim_cfg.motion_data_filenames = {
            "walkslow_loop": "resampled_walkslow_loop_wide_blend_taper_armfix.npz",
        }
        self.motion_prim_cfg.motion_data_vel = {
            "walkslow_loop": 1.0,
        }


@configclass
class VAIMPWalkBlendDistillEnvCfg(VAIMPDistillEnvCfg):
    """Student distillation of the walk-blend taper teacher (resampled_walkslow_loop_wide_blend_taper_armfix.npz).
    Teacher: 2026-10-28_10-32-40_walk_blend_taper_teacher/model_8000.pt — the later checkpoints walk a narrower
    stance (feet-lateral min 8.0 cm at 11999 vs 11.6 cm at 8000 at vx 0.6 + wz 0.5; nothing penalizes narrowing
    without feet_min_distance), while the gait is equally natural at 8000."""

    def __post_init__(self):
        super().__post_init__()
        self.motion_prim_cfg.motion_data_filenames = {
            "walkslow_loop": "resampled_walkslow_loop_wide_blend_taper_armfix.npz",
        }
        self.motion_prim_cfg.motion_data_vel = {
            "walkslow_loop": 1.0,
        }


@configclass
class VAIMPWalkBlendDistillEnvCfg_PLAY(VAIMPDistillEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        self.motion_prim_cfg.motion_data_filenames = {
            "walkslow_loop": "resampled_walkslow_loop_wide_blend_taper_armfix.npz",
        }
        self.motion_prim_cfg.motion_data_vel = {
            "walkslow_loop": 1.0,
        }


@configclass
class VAIMPWalkWideNavLiftEnvCfg(VAIMPEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        configure_walk_wide_nav_lift(self)


@configclass
class VAIMPWalkWideNavLiftDistillEnvCfg(VAIMPDistillEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        configure_walk_wide_nav_lift(self)


@configclass
class VAIMPWalkWideNavEnvCfg(VAIMPEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        configure_walk_wide_nav(self)


@configclass
class VAIMPWalkWideNavDistillEnvCfg(VAIMPDistillEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        configure_walk_wide_nav(self)


def configure_mummy(cfg):
    """Mummy walk (slow wide-stance steps) with the settings of the wide walk, commands up to 0.5 m/s (about the
    fastest the reference walks, at its highest frequency) and 1.0 rad/s.

    Reference resampled_mummy_walk_sym.npz: the mean gait cycle of modified_mummy_walk.npz, left/right symmetric
    (scripts_loco/make_symmetric_reference.py), 0.35 m/s at the middle frequency bin, feet 0.37-0.40 m apart.
    """
    configure_walk_wide(cfg)
    cfg.commands.lin_vel_x_ranges = (0.0, 0.5)
    cfg.commands.ang_vel_z_ranges = (-1.0, 1.0)
    cfg.curriculum_distance_scale = 0.5
    cfg.motion_prim_cfg.motion_data_filenames = {
        "mummy": "resampled_mummy_walk_sym.npz",
    }
    cfg.motion_prim_cfg.motion_data_vel = {
        "mummy": 1.0,
    }


@configclass
class VAIMPMummyEnvCfg(VAIMPEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        configure_mummy(self)


@configclass
class VAIMPMummyDistillEnvCfg(VAIMPDistillEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        configure_mummy(self)


@configclass
class VAIMPMummyEnvCfg_PLAY(VAIMPEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        configure_mummy(self)


@configclass
class VAIMPMummyDistillEnvCfg_PLAY(VAIMPDistillEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        configure_mummy(self)


def configure_mummy_original(cfg):
    """Baseline for configure_mummy: the original reference modified_mummy_walk.npz as is (a loop of 5 gait cycles,
    not left/right symmetric, feet 0.30-0.44 m apart)."""
    configure_mummy(cfg)
    cfg.motion_prim_cfg.motion_data_filenames = {
        "mummy": "modified_mummy_walk.npz",
    }


@configclass
class VAIMPMummyOriginalEnvCfg(VAIMPEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        configure_mummy_original(self)


@configclass
class VAIMPMummyOriginalEnvCfg_PLAY(VAIMPEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        configure_mummy_original(self)


def configure_mummy_high(cfg):
    """configure_mummy with the swing foot raised in the reference: resampled_mummy_walk_sym_high.npz
    (scripts_loco/make_raised_swing_reference.py), swing foot peak 8 cm above the stance foot instead of 4 cm; the
    teachers on the plain mummy reference drag their feet."""
    configure_mummy(cfg)
    cfg.motion_prim_cfg.motion_data_filenames = {
        "mummy": "resampled_mummy_walk_sym_high.npz",
    }


@configclass
class VAIMPMummyHighEnvCfg(VAIMPEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        configure_mummy_high(self)


@configclass
class VAIMPMummyHighEnvCfg_PLAY(VAIMPEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        configure_mummy_high(self)


def configure_mummy_fast(cfg):
    """configure_mummy_high with commands up to 1.0 m/s and 1.0 rad/s. The reference walks 0.23-0.71 m/s over its
    frequency bins, so above about 0.7 m/s the policy has to take longer steps than the reference."""
    configure_mummy_high(cfg)
    cfg.commands.lin_vel_x_ranges = (0.0, 1.0)
    cfg.commands.ang_vel_z_ranges = (-1.0, 1.0)
    cfg.curriculum_distance_scale = 1.0


@configclass
class VAIMPMummyFastEnvCfg(VAIMPEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        configure_mummy_fast(self)


@configclass
class VAIMPMummyFastEnvCfg_PLAY(VAIMPEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        configure_mummy_fast(self)


def configure_mummy_swing(cfg):
    """configure_mummy (reference unchanged) with the swing foot height penalty: a foot moving below 8 cm costs
    feet_swing_height_reward_scale * shortfall^2 * tanh(2 speed), about -2.4 per second for a foot dragged at 0.5 m/s."""
    configure_mummy(cfg)
    cfg.feet_swing_height_reward_scale = -500.0
    cfg.feet_swing_height_target = 0.08


@configclass
class VAIMPMummySwingEnvCfg(VAIMPEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        configure_mummy_swing(self)


@configclass
class VAIMPMummySwingEnvCfg_PLAY(VAIMPEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        configure_mummy_swing(self)
