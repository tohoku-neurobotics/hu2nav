import os

import numpy as np
import torch


class MotionPrimCfg:
    # Motion data files
    motion_data_dir = "/home/wei/humanoid_social_navigation/hierarchical_G1/source/humanoid/humanoid/references"
    motion_data_filenames = {
        "walk": "resampled_hero_stride_reduce.npz",
        "jog": "resampled_jog_reduce.npz",
        "move-run": "resampled_move-run_reduce.npz",
        "run-hug": "resampled_kid-run-hug_reduce.npz",
        "skip-walk": "resampled_skip-walk_reduce.npz",
        "drunk-walk": "resampled_26-drunk-walk_reduce.npz",
        "egocentric-strut-walk": "resampled_egocentric-strut-walk_reduce.npz",
        "walk-angry": "resampled_walk-angry_reduce.npz",
        "walkslow_loop": "resampled_walkslow_loop_reduce.npz",
        "mummy-walk": "resampled_mummy-walk_reduce.npz",
        "limping-walk": "resampled_limping-walk_reduce.npz",
        "swagger-walk": "resampled_swagger-walk_reduce.npz",
        "frankenstein-walk": "resampled_frankenstein-walk_reduce.npz",
    }
    motion_data_vel = {
        "walk": 1.0,
        "jog": 1.8,
        "move-run": 2.0,
        "run-hug": 1.6,
        "skip-walk": 1.1781,
        "drunk-walk": 0.6148,
        "egocentric-strut-walk": 0.7429,
        "walk-angry": 1.2133,
        "walkslow_loop": 0.9429,
        "mummy-walk": 0.6475,
        "limping-walk": 0.6305,
        "swagger-walk": 0.7359,
        "frankenstein-walk": 0.8112,
    }

    # Resampling configs
    frequency_bins_range = [0, 500]
    max_motion_frames = 2100

    # Whether to fix params during initialization
    use_fixed_initialization = False

    # Frequency input from the policy
    frequency_idx_range = [-5.0, 5.0]

    # Gait transition
    use_seamless_transitions = True
    transition_duration_frames = 25  # 0.5 s * 50.0 Hz policy
    transition_table_phase_bins = 200

    # 23-DoF kinematic description used to derive reference foot swing schedules
    robot_description = os.path.join(motion_data_dir, "robot_23dof.json")
    swing_lift_threshold = 0.015  # m above the lower foot's sole

    # Foot-aware gait transitions (use the FK swing schedules of all primitives):
    # phase matching keeps the swing-foot order and compares leg joints only
    foot_aware_transitions = False
    # switch gaits (and stop) only in double support or at a touchdown, at most this many frames late
    defer_transitions_to_touchdown = False
    max_transition_defer_frames = 20

class MotionPrim:
    """
    Motion primitive manager class.
    
    Loads motion primitives from files and samples them according to input frequency.
    """

    def __init__(
        self, motionless_pose: torch.Tensor, device="cpu", num_envs: int = 1, num_joints: int = 23, cfg: MotionPrimCfg = MotionPrimCfg()
    ):
        self.device = device
        self.num_envs = num_envs
        self.num_joints = num_joints
        self.cfg = cfg

        self.num_motion_prims = len(self.cfg.motion_data_filenames)
        self.num_frequency_bins = self.cfg.frequency_bins_range[1] - self.cfg.frequency_bins_range[0]

        self.motion_prim_resampled_lens = torch.zeros(self.num_motion_prims, self.num_frequency_bins, dtype=torch.int, device=self.device)
        self.motion_prim_joint_angles = torch.zeros(self.num_motion_prims, self.num_frequency_bins, self.cfg.max_motion_frames, self.num_joints, dtype=torch.float, device=self.device)
        self.motion_prim_vel_factors = torch.zeros(self.num_motion_prims, dtype=torch.float, device=self.device, requires_grad=False)

        # Load motion prims
        for i, (key, filename) in enumerate(self.cfg.motion_data_filenames.items()):
            path = os.path.join(self.cfg.motion_data_dir, filename)
            motion_prim_npy = np.load(path)

            num_frames = motion_prim_npy['joint_angles_resampled'].shape[1]
            self.motion_prim_resampled_lens[i] = torch.tensor(
                motion_prim_npy['length_resampled'][self.cfg.frequency_bins_range[0]:self.cfg.frequency_bins_range[1]], dtype=torch.int, device=self.device
            )
            self.motion_prim_joint_angles[i, :, :num_frames, :] = torch.tensor(
                motion_prim_npy['joint_angles_resampled'][self.cfg.frequency_bins_range[0]:self.cfg.frequency_bins_range[1]], dtype=torch.float, device=self.device
            )

            self.motion_prim_vel_factors[i] = self.cfg.motion_data_vel[key]

        # Working variables
        self.motion_prims = torch.zeros(self.num_envs, self.num_joints, dtype=torch.float, device=self.device)
        self.motion_prim_phase = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)

        self.motion_prim_frequency = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)  # Policy action
        self.motion_prim_choices = torch.zeros(self.num_envs, dtype=torch.int, device=self.device)  # Policy command

        # Motionless primitive
        self.motionless_pose = motionless_pose.clone()
        self.motionless_envs = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        # Motion data uses joint order for Unitree RL Gym's G1
        self.joint_order_map = [
            0, 6, 12, 1, 7, 13, 
            18, 2, 8, 14, 19, 3, 
            9, 
            15, 20, 4, 10, 16, 
            21, 5, 11, 17, 22]

        # For seamless transitions
        self.is_transitioning = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.transition_frame_counts = torch.zeros(self.num_envs, dtype=torch.int, device=self.device)

        self.prev_motion_prim_choices = torch.zeros(self.num_envs, dtype=torch.int, device=self.device)
        self.prev_motionless_envs = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.prev_motion_prim_phase = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)

        # Optional reference foot swing schedule, see initialize_swing_schedule
        self.swing_table = None
        self.swing_state_table = None
        # swing state of the current reference (0 double support, 1 left swing, 2 right swing)
        self.swing_state = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.touchdown_events = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        # gait changes waiting for double support or a touchdown
        self.transition_pending = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.transition_defer_counts = torch.zeros(self.num_envs, dtype=torch.int, device=self.device)
        if self.cfg.foot_aware_transitions or self.cfg.defer_transitions_to_touchdown:
            self.initialize_swing_schedule(self.cfg.swing_lift_threshold, self.cfg.transition_table_phase_bins)

        # For phase-matching between gaits
        self.transition_table = torch.zeros(self.num_motion_prims, self.num_motion_prims, self.cfg.transition_table_phase_bins, dtype=torch.float, device=self.device)
        self.initialize_transition_table()

    def initialize_swing_schedule(self, lift_threshold=0.015, phase_bins=200):
        """Kinematic swing/stance of each reference from FK at the nominal frequency bin.

        swing_table [num_prims, phase_bins, 2] (left, right) flags for the gait contact reward;
        swing_state_table / last_swing_table [num_prims, max frames] per reference frame:
        0 double support, 1 left swing, 2 right swing, and the foot of the current or most recent swing.
        """
        from modules.reference_gait import ReferenceRobot, build_schedule_table, frame_swing_states
        robot = ReferenceRobot(self.cfg.robot_description)
        self.swing_table = build_schedule_table(robot, self, lift_threshold, phase_bins)

        nominal = (self.num_frequency_bins - 1) // 2
        self.nominal_lens = self.motion_prim_resampled_lens[:, nominal].long()
        max_len = int(self.nominal_lens.max())
        self.swing_state_table = torch.zeros(self.num_motion_prims, max_len, dtype=torch.long, device=self.device)
        self.last_swing_table = torch.zeros_like(self.swing_state_table)
        for i in range(self.num_motion_prims):
            length = int(self.nominal_lens[i])
            q = self.motion_prim_joint_angles[i, nominal, :length].cpu().numpy()
            state = frame_swing_states(robot, q, lift_threshold)
            last = state.copy()
            for _ in range(length):  # propagate the last swing foot cyclically through double support
                rolled = np.where(last == 0, np.roll(last, 1), last)
                if np.array_equal(rolled, last):
                    break
                last = rolled
            self.swing_state_table[i, :length] = torch.as_tensor(state, device=self.device)
            self.last_swing_table[i, :length] = torch.as_tensor(last, device=self.device)

    def nominal_frames(self, motion_prim_choices, motion_prim_phase):
        """Frame index at the nominal frequency bin that plays at the given phase."""
        lens = self.nominal_lens[motion_prim_choices.long()]
        return torch.minimum((motion_prim_phase * lens).long(), lens - 1)

    def reference_swing(self):
        """[num_envs, 2] bool: which foot the current reference lifts now; motionless envs lift none."""
        if self.swing_table is None:
            raise RuntimeError("Call initialize_swing_schedule before reference_swing")
        bins = self.swing_table.shape[1]
        phase_idx = (self.motion_prim_phase * bins).long().clamp(0, bins - 1)
        swing = self.swing_table[self.motion_prim_choices.long(), phase_idx]
        return swing & ~self.motionless_envs.unsqueeze(-1)

    def initialize_transition_table(self):
        if not self.cfg.use_seamless_transitions:
            return

        ref_frequency_idx = (self.num_frequency_bins - 1) // 2
        if self.cfg.foot_aware_transitions:
            assert int(self.motion_prim_resampled_lens[:, ref_frequency_idx].max()) <= self.cfg.transition_table_phase_bins, \
                "transition_table_phase_bins must cover the nominal frames of every motion primitive"

        for src_id in range(self.num_motion_prims):
            for dst_id in range(self.num_motion_prims):
                src_len = self.motion_prim_resampled_lens[src_id, ref_frequency_idx]
                if self.cfg.foot_aware_transitions:
                    # indexed by the source frame playing at the nominal frequency bin, see nominal_frames
                    src_indices = torch.arange(int(src_len), device=self.device)
                else:
                    src_indices = torch.linspace(0, src_len - 1, self.cfg.transition_table_phase_bins).int()
                src_poses = self.motion_prim_joint_angles[src_id, ref_frequency_idx, src_indices, :][:, self.joint_order_map]

                dst_len = self.motion_prim_resampled_lens[dst_id, ref_frequency_idx]
                dst_poses = self.motion_prim_joint_angles[dst_id, ref_frequency_idx, :dst_len, :][:, self.joint_order_map]

                if self.cfg.foot_aware_transitions:
                    distances = self.foot_aware_distances(src_id, dst_id, src_indices, src_len, dst_len)
                else:
                    distances = torch.norm(src_poses.unsqueeze(1) - dst_poses.unsqueeze(0), dim=2)
                nearest_dst_frames = torch.argmin(distances, dim=1)

                self.transition_table[src_id, dst_id, :len(src_indices)] = nearest_dst_frames.float() / dst_len.float()

    def foot_aware_distances(self, src_id, dst_id, src_indices, src_len, dst_len):
        """[src phase bins, dst frames] leg-joint distances, infinite where the swing-foot order breaks.

        A source phase in swing maps to destination frames swinging the same foot; a source phase in
        double support maps to double support after the same foot's swing, so the next step is taken
        by the other foot. Source phases without swing information are unconstrained.
        """
        ref_frequency_idx = (self.num_frequency_bins - 1) // 2
        # leg joints are the first 12 in the motion data (file) order
        src_legs = self.motion_prim_joint_angles[src_id, ref_frequency_idx, src_indices, :12]
        dst_legs = self.motion_prim_joint_angles[dst_id, ref_frequency_idx, :dst_len, :12]
        distances = torch.norm(src_legs.unsqueeze(1) - dst_legs.unsqueeze(0), dim=2)

        src_swinging = self.swing_state_table[src_id, src_indices.long()] > 0
        src_last = self.last_swing_table[src_id, src_indices.long()]
        dst_swinging = self.swing_state_table[dst_id, :dst_len] > 0
        dst_last = self.last_swing_table[dst_id, :dst_len]

        allowed = (src_swinging.unsqueeze(1) == dst_swinging.unsqueeze(0)) & (src_last.unsqueeze(1) == dst_last.unsqueeze(0))
        # fall back to all frames where no destination frame keeps the order (or there is no order)
        allowed |= ~allowed.any(dim=1, keepdim=True) | (src_last == 0).unsqueeze(1)
        return torch.where(allowed, distances, torch.full_like(distances, float("inf")))

    def transition_progress(self):
        """[num_envs] 0 while a gait change waits for touchdown, 0 -> 1 while blending, 1 otherwise."""
        progress = torch.clamp(self.transition_frame_counts / self.cfg.transition_duration_frames, min=0.0, max=1.0)
        progress = torch.where(self.is_transitioning, progress, torch.ones_like(progress))
        return torch.where(self.transition_pending, torch.zeros_like(progress), progress)

    def reset(self, env_ids):
        if self.swing_state_table is not None:
            for name in ("swing_state", "touchdown_events", "transition_pending", "transition_defer_counts"):
                value = getattr(self, name).clone()
                value[env_ids] = 0
                setattr(self, name, value)

        if self.cfg.use_seamless_transitions:
            self.is_transitioning[env_ids] = False
            # self.motionless_envs[env_ids] = True
            temp_envs = self.motionless_envs.clone()
            temp_envs[env_ids] = True
            self.motionless_envs = temp_envs

        if self.cfg.use_fixed_initialization:
            self.motion_prim_phase[env_ids] = 0.0
            self.motion_prim_frequency[env_ids] = 0.0
        else:
            rand = torch.zeros(len(env_ids), dtype=torch.float, device=self.device)
            # self.motion_prim_phase[env_ids] = rand.uniform_()
            temp_phase = self.motion_prim_phase.clone()
            temp_phase[env_ids] = rand.uniform_()
            self.motion_prim_phase = temp_phase
            # self.motion_prim_frequency[env_ids] = rand.uniform_(*self.cfg.frequency_idx_range)
            temp_freq = self.motion_prim_frequency.clone()
            temp_freq[env_ids] = rand.uniform_(*self.cfg.frequency_idx_range)
            self.motion_prim_frequency = temp_freq

        self.motion_prims = self.get_current_motion_prims()

    def update_state_from_commands(self, motion_prim_choices, motionless_envs):
        if not self.cfg.use_seamless_transitions:
            self.motion_prim_choices = motion_prim_choices.clone().int()
            self.motionless_envs = motionless_envs.clone()
            return

        if self.cfg.defer_transitions_to_touchdown:
            # Hold gait changes and stops of moving envs until double support or a touchdown
            moving = ~self.motionless_envs
            requested = moving & ((motion_prim_choices.int() != self.motion_prim_choices) | motionless_envs)
            gate_open = (
                (self.swing_state == 0)
                | self.touchdown_events
                | (self.transition_defer_counts >= self.cfg.max_transition_defer_frames)
            )
            self.transition_pending = requested & ~gate_open
            motion_prim_choices = torch.where(self.transition_pending, self.motion_prim_choices, motion_prim_choices.int())
            motionless_envs = torch.where(self.transition_pending, self.motionless_envs, motionless_envs)

        gait_transition_mask = motion_prim_choices.int() != self.motion_prim_choices
        motionless_transition_mask = motionless_envs != self.motionless_envs
        any_transition_mask = gait_transition_mask | motionless_transition_mask

        if torch.any(any_transition_mask):
            self.is_transitioning[any_transition_mask] = True
            self.transition_frame_counts[any_transition_mask] = 0

            self.prev_motion_prim_choices[any_transition_mask] = self.motion_prim_choices[any_transition_mask]
            self.prev_motionless_envs[any_transition_mask] = self.motionless_envs[any_transition_mask]
            self.prev_motion_prim_phase[any_transition_mask] = self.motion_prim_phase[any_transition_mask]

            # Phase alignment for envs changing between gaits
            align_mask = gait_transition_mask & (~self.motionless_envs) & ~motionless_envs
            if torch.any(align_mask):
                # Lookup the phase of the most similar frame in the new gait
                if self.cfg.foot_aware_transitions:
                    current_phase_idx = self.nominal_frames(self.prev_motion_prim_choices[align_mask], self.motion_prim_phase[align_mask])
                else:
                    current_phase_idx = self.motion_prim_phase[align_mask] * (self.cfg.transition_table_phase_bins - 1)
                self.motion_prim_phase[align_mask] = self.transition_table[self.prev_motion_prim_choices[align_mask], motion_prim_choices[align_mask], current_phase_idx.int()]

            # Reset phase and frequency of envs transitioning out of motionless
            wake_up_mask = ~motionless_envs & self.motionless_envs
            if torch.any(wake_up_mask):
                self.motion_prim_phase[wake_up_mask] = 0.0
                self.motion_prim_frequency[wake_up_mask] = 0.0

        self.motion_prim_choices = motion_prim_choices.clone().int()
        self.motionless_envs = motionless_envs.clone()

    def get_current_motion_prims(self):
        motion_prims = self.peek_motion_prims(self.motion_prim_choices, self.motion_prim_phase, self.motionless_envs)

        if self.cfg.use_seamless_transitions and torch.any(self.is_transitioning):
            prev_motion_prims = self.peek_motion_prims(self.prev_motion_prim_choices, self.prev_motion_prim_phase, self.prev_motionless_envs)
            transition_progress = torch.clamp(self.transition_frame_counts / self.cfg.transition_duration_frames, min=0.0, max=1.0).unsqueeze(-1)

            interpolated_prims = (1 - transition_progress) * prev_motion_prims +  motion_prims * transition_progress
            motion_prims[self.is_transitioning] = interpolated_prims[self.is_transitioning]

        return motion_prims

    def advance_states(self, frequency_idx):
        # Update frequency
        self.motion_prim_frequency = torch.clamp(self.motion_prim_frequency + frequency_idx.detach(), *self.cfg.frequency_idx_range)

        # Update internal states
        motion_prim_frequency_idx = (self.motion_prim_frequency - self.cfg.frequency_idx_range[0]) / (self.cfg.frequency_idx_range[1] - self.cfg.frequency_idx_range[0]) * (self.num_frequency_bins - 1)
        motion_prim_frequency_idx = torch.clamp(torch.round(motion_prim_frequency_idx), 0, self.num_frequency_bins - 1).int()
        self.motion_prim_phase = self.motion_prim_phase + 1.0 / self.motion_prim_resampled_lens[self.motion_prim_choices, motion_prim_frequency_idx]
        self.motion_prim_phase = torch.remainder(self.motion_prim_phase, 1.0)

        if self.cfg.use_seamless_transitions:
            # Advance previous motion primitive phase
            self.prev_motion_prim_phase = self.prev_motion_prim_phase + 1.0 / self.motion_prim_resampled_lens[self.prev_motion_prim_choices, motion_prim_frequency_idx]
            self.prev_motion_prim_phase = torch.remainder(self.prev_motion_prim_phase, 1.0)

            # Advance transition progress
            self.transition_frame_counts = torch.where(self.is_transitioning, self.transition_frame_counts + 1, self.transition_frame_counts)
            done_mask = self.transition_frame_counts >= self.cfg.transition_duration_frames
            if torch.any(done_mask):
                self.is_transitioning[done_mask] = False

        # Swing state of the current reference and touchdowns (a swing ending) for deferred gait changes
        if self.swing_state_table is not None:
            frames = self.nominal_frames(self.motion_prim_choices, self.motion_prim_phase)
            swing_state = self.swing_state_table[self.motion_prim_choices.long(), frames]
            swing_state = torch.where(self.motionless_envs, torch.zeros_like(swing_state), swing_state)
            self.touchdown_events = (self.swing_state > 0) & (swing_state != self.swing_state)
            self.swing_state = swing_state
            self.transition_defer_counts = torch.where(
                self.transition_pending, self.transition_defer_counts + 1, torch.zeros_like(self.transition_defer_counts)
            )

        # Reset phase and frequency of motionless envs
        if not self.cfg.use_seamless_transitions:
            self.motion_prim_frequency[self.motionless_envs] = 0.0
            self.motion_prim_phase[self.motionless_envs] = 0.0

        # Update motion prims
        self.motion_prims = self.get_current_motion_prims()

    def peek_motion_prims(self, motion_prim_choices, motion_prim_phase, motionless_envs):
        # Convert to nearest frequency bin
        motion_prim_frequency_idx = (self.motion_prim_frequency - self.cfg.frequency_idx_range[0]) / (self.cfg.frequency_idx_range[1] - self.cfg.frequency_idx_range[0]) * (self.num_frequency_bins - 1)
        motion_prim_frequency_idx = torch.clamp(torch.round(motion_prim_frequency_idx), 0, self.num_frequency_bins - 1).int()

        # Get frame corresponding to the phase, in that frequency bin
        resampled_lens = self.motion_prim_resampled_lens[motion_prim_choices.int(), motion_prim_frequency_idx]
        motion_prim_frame_idx = torch.clamp(motion_prim_phase * resampled_lens, torch.zeros_like(resampled_lens), resampled_lens - 1).int()

        # Get joint angles
        motion_prims = self.motion_prim_joint_angles[motion_prim_choices.int(), motion_prim_frequency_idx, motion_prim_frame_idx, :]
        motion_prims = motion_prims[:, self.joint_order_map]

        # Handle motionless envs
        if torch.any(motionless_envs):
            motion_prims[motionless_envs] = self.motionless_pose

        return motion_prims
