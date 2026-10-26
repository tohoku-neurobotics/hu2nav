import os

import numpy as np
import torch


class MotionPrimCfg:
    # Motion data files
    motion_data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "source", "humanoid", "humanoid", "references")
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
        # optional sole clearance of the left / right foot over the loop (references annotated by
        # scripts_loco/add_reference_feet_clearance.py), None unless every reference has it
        feet_clearance = []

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
            if 'feet_clearance_phase' in motion_prim_npy:
                feet_clearance.append(torch.tensor(motion_prim_npy['feet_clearance_phase'], dtype=torch.float, device=self.device))
        self.feet_clearance = torch.stack(feet_clearance) if len(feet_clearance) == self.num_motion_prims else None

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

        # For phase-matching between gaits
        self.transition_table = torch.zeros(self.num_motion_prims, self.num_motion_prims, self.cfg.transition_table_phase_bins, dtype=torch.float, device=self.device)
        self.initialize_transition_table()

    def initialize_transition_table(self):
        if not self.cfg.use_seamless_transitions:
            return

        ref_frequency_idx = (self.num_frequency_bins - 1) // 2

        for src_id in range(self.num_motion_prims):
            for dst_id in range(self.num_motion_prims):
                src_len = self.motion_prim_resampled_lens[src_id, ref_frequency_idx]
                src_indices = torch.linspace(0, src_len - 1, self.cfg.transition_table_phase_bins).int()
                src_poses = self.motion_prim_joint_angles[src_id, ref_frequency_idx, src_indices, :][:, self.joint_order_map]

                dst_len = self.motion_prim_resampled_lens[dst_id, ref_frequency_idx]
                dst_poses = self.motion_prim_joint_angles[dst_id, ref_frequency_idx, :dst_len, :][:, self.joint_order_map]

                distances = torch.norm(src_poses.unsqueeze(1) - dst_poses.unsqueeze(0), dim=2)
                nearest_dst_frames = torch.argmin(distances, dim=1)

                self.transition_table[src_id, dst_id, :] = nearest_dst_frames.float() / dst_len.float()

    def reset(self, env_ids):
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

        # Reset phase and frequency of motionless envs
        if not self.cfg.use_seamless_transitions:
            self.motion_prim_frequency[self.motionless_envs] = 0.0
            self.motion_prim_phase[self.motionless_envs] = 0.0

        # Update motion prims
        self.motion_prims = self.get_current_motion_prims()

    def reference_feet_clearance(self):
        """[num_envs, 2] reference sole clearance of the left and right foot at the current phase (zero for motionless
        envs), or None if the references are not annotated."""
        if self.feet_clearance is None:
            return None
        samples = self.feet_clearance.shape[1]
        idx = torch.clamp((self.motion_prim_phase * samples).long(), 0, samples - 1)
        clearance = self.feet_clearance[self.motion_prim_choices.long(), idx]
        return torch.where(self.motionless_envs.unsqueeze(-1), torch.zeros_like(clearance), clearance)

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
