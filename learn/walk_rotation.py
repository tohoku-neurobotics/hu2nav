"""Walk + rotation locomotion for navigation: two frozen students sharing one VAIMP-Nav-Rotation-Distill-v0 env.

Below ROTATION_LINEAR_VEL_THRESHOLD the rotation (turn-in-place) student is in charge with zero linear velocity,
because rotating in place with the walk student causes feet self-collision on hardware; otherwise the walk student.
Without a rotation student (e.g. the run student in VAIMP-Nav-Run-Distill-v0, which turns in place safely),
the single student handles all commands.
"""
import os

import torch

from learn.env_wrapper import GaitView, gait_view_indices
from learn.runners import DistillationRunnerLoco

ROTATION_LINEAR_VEL_THRESHOLD = 0.1
# motion primitive ids in VAIMP-Nav-Rotation-Distill-v0
WALK_PRIM_ID = 0
TURN_LEFT_PRIM_ID = 1
TURN_RIGHT_PRIM_ID = 2
HIDDEN_SIZE = 256


def select_gait(commands_nav):
    """(vx, vy, wz) navigation commands -> locomotion commands, rotation-policy mask, motion primitive ids."""
    use_rotation = commands_nav[:, 0] < ROTATION_LINEAR_VEL_THRESHOLD
    commands_loco = commands_nav.clone()
    commands_loco[use_rotation, 0] = 0.0
    rotation_prim_ids = torch.where(commands_loco[:, 2] < 0.0, TURN_RIGHT_PRIM_ID, TURN_LEFT_PRIM_ID)
    prim_ids = torch.where(use_rotation, rotation_prim_ids, WALK_PRIM_ID)
    return commands_loco, use_rotation, prim_ids


class WalkRotationLocomotion:
    """Loads the frozen walk and rotation students and switches between them on navigation commands.

    Each student sees the gait block (motion primitive one-hot + motionless flag) of its own primitives;
    the navigation policy sees the locomotion observation without the gait block (same size for both).
    """

    def __init__(self, env_loco, env_cfg, agent_cfg, walk_checkpoint: str, rotation_checkpoint: str | None, device):
        """walk_checkpoint: the main student (walk, or run when rotation_checkpoint is None)."""
        self.env = env_loco
        self.with_rotation = rotation_checkpoint is not None
        self.device = device
        self.num_envs = env_loco.num_envs
        num_motion_prims = env_loco.unwrapped.motion_prim.num_motion_prims
        policy_gait_start = 3 + 3 + env_cfg.num_joints + env_cfg.num_joints + 3  # after the 3 velocity commands
        critic_gait_start = policy_gait_start + 3  # critic additionally has base linear velocity
        self.view_walk = GaitView(env_loco, [WALK_PRIM_ID], policy_gait_start, critic_gait_start)
        self.runner_walk = DistillationRunnerLoco(self.view_walk, agent_cfg.to_dict(), device=agent_cfg.device)
        students = [("main", self.runner_walk, walk_checkpoint)]
        if self.with_rotation:
            self.view_rotation = GaitView(env_loco, [TURN_LEFT_PRIM_ID, TURN_RIGHT_PRIM_ID], policy_gait_start, critic_gait_start)
            self.runner_rotation = DistillationRunnerLoco(self.view_rotation, agent_cfg.to_dict(), device=agent_cfg.device)
            students.append(("rotation", self.runner_rotation, rotation_checkpoint))
        for name, runner, path in students:
            if not os.path.isfile(path):
                raise FileNotFoundError(f"{name} teacher-student checkpoint not found: '{path}'")
            print(f"[INFO] Loading pre-trained {name} teacher-student model checkpoint from: {path}")
            runner.load(path)
        self.policy_walk = self.runner_walk.get_inference_policy(device=device)
        self.policy_rotation = self.runner_rotation.get_inference_policy(device=device) if self.with_rotation else None

        # the navigation policy's view of the locomotion observation: no gait block
        self.humanoid_obs_indices = gait_view_indices(env_cfg.observation_space, policy_gait_start, num_motion_prims, None).to(device)
        self.humanoid_obs_dim = len(self.humanoid_obs_indices)

        self.use_rotation = torch.full((self.num_envs,), self.with_rotation, dtype=torch.bool, device=device)
        self.prim_ids = torch.full((self.num_envs,), self.idle_prim_id, dtype=torch.long, device=device)
        self.commands_loco = torch.zeros(self.num_envs, 3, device=device)

    @property
    def idle_prim_id(self):
        """Primitive while standing still: the rotation student's when there is one."""
        return TURN_LEFT_PRIM_ID if self.with_rotation else WALK_PRIM_ID

    def reset_students(self, mask=None):
        self.policy_walk.reset(mask)
        if self.with_rotation:
            self.policy_rotation.reset(mask)

    def reset(self):
        """Standing still with fresh recurrent states; returns the observations."""
        self.reset_students()
        self.use_rotation[:] = self.with_rotation
        self.prim_ids[:] = self.idle_prim_id
        self.commands_loco[:] = 0.0
        self.env.unwrapped.set_commands(self.commands_loco, self.prim_ids)
        return self.env.get_observations().to(self.device)

    def command(self, commands_nav):
        """Apply (vx, vy, wz) navigation commands: pick the student, set the env commands; returns the observations."""
        if not self.with_rotation:
            self.commands_loco = commands_nav.clone()
            self.prim_ids = torch.full_like(self.prim_ids, WALK_PRIM_ID)
            self.env.unwrapped.set_commands(self.commands_loco, self.prim_ids)
            return self.env.get_observations().to(self.device)
        use_rotation_prev = self.use_rotation
        self.commands_loco, self.use_rotation, self.prim_ids = select_gait(commands_nav)
        # a student taking over starts from a fresh recurrent state
        self.policy_walk.reset(use_rotation_prev & ~self.use_rotation)
        self.policy_rotation.reset(~use_rotation_prev & self.use_rotation)
        self.env.unwrapped.set_commands(self.commands_loco, self.prim_ids)
        return self.env.get_observations().to(self.device)

    def act(self, obs):
        actions_walk = self.policy_walk(self.view_walk.view(obs))
        if not self.with_rotation:
            return actions_walk
        actions_rotation = self.policy_rotation(self.view_rotation.view(obs))
        return torch.where(self.use_rotation.unsqueeze(-1), actions_rotation, actions_walk)

    def handle_dones(self, dones_step, dones_since_command, obs):
        """Reset the students of finished episodes and stop them until the next navigation command."""
        if not torch.any(dones_step):
            return obs
        self.reset_students(dones_step)
        self.commands_loco[dones_since_command, :] = 0.0
        self.env.unwrapped.set_commands(self.commands_loco, self.prim_ids)
        return self.env.get_observations().to(self.device)

    def hidden_state(self):
        """[num_envs, HIDDEN_SIZE] recurrent state of the student in charge."""
        def student_hidden(runner):
            hidden = runner.alg.student.get_hidden_state()
            return torch.zeros(self.num_envs, HIDDEN_SIZE, device=self.device) if hidden is None else hidden[0].squeeze(0)
        if not self.with_rotation:
            return student_hidden(self.runner_walk)
        return torch.where(self.use_rotation.unsqueeze(-1), student_hidden(self.runner_rotation), student_hidden(self.runner_walk))

    def humanoid_obs(self, obs):
        """Locomotion observation for the navigation policy (without the gait block)."""
        return obs["policy"][:, self.humanoid_obs_indices]
