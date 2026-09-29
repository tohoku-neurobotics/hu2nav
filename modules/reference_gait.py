"""Foot swing/stance schedules derived from reference joint trajectories.

Forward kinematics on the reference joint angles (file order, pelvis fixed and
upright) gives each foot's lowest sole corner. A foot is *swing* while it is
lifted more than a threshold above its own lowest point in the cycle. The
schedule is a kinematic property of the reference; it says nothing about
dynamic support and is used only to shape which foot the policy lifts.
"""
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation


def _matrix(q):
    return Rotation.from_quat(np.asarray(q)[..., [1, 2, 3, 0]]).as_matrix()


class ReferenceRobot:
    """Minimal FK of the 23-DoF description used to screen the references."""

    def __init__(self, path):
        description = json.loads(Path(path).read_text())
        self.joints = description["joints"]
        self.names = [j["name"] for j in self.joints]
        self.corners = []
        for side in ("left", "right"):
            b = description["foot_bounds"][f"{side}_ankle_roll_link"]
            self.corners.append(np.array(list(itertools.product(*zip(b["min"], b["max"])))))

    def lowest_sole_points(self, q):
        """q: [T, 23] joint angles in description (file) order -> [T, 2] lowest corner z."""
        q = np.asarray(q, dtype=np.float64)
        n = len(q)
        position = {"pelvis": np.zeros((n, 3))}
        rotation = {"pelvis": np.broadcast_to(np.eye(3), (n, 3, 3))}
        pending = list(enumerate(self.joints))
        while pending:
            ready = [(i, j) for i, j in pending if j["parent"] in position]
            if not ready:
                raise ValueError("Joint graph is disconnected")
            for i, j in ready:
                axis = np.eye(3)["XYZ".index(j["axis"])]
                r0, r1 = _matrix(j["rot0"]), _matrix(j["rot1"])
                parent_r = rotation[j["parent"]]
                joint_r = Rotation.from_rotvec(q[:, i, None] * axis).as_matrix()
                child_r = parent_r @ r0 @ joint_r @ r1.T
                child_p = position[j["parent"]] + parent_r @ np.array(j["pos0"])
                child_p -= child_r @ np.array(j["pos1"])
                position[j["child"]], rotation[j["child"]] = child_p, child_r
                pending.remove((i, j))
        lowest = []
        for side, box in zip(("left", "right"), self.corners):
            name = f"{side}_ankle_roll_link"
            corners = np.einsum("tij,kj->tki", rotation[name], box) + position[name][:, None]
            lowest.append(corners[..., 2].min(axis=1))
        return np.stack(lowest, axis=1)


def swing_schedule(robot, joint_angles, lift_threshold=0.015, phase_bins=200):
    """Reference cycle [T, 23] -> bool [phase_bins, 2]; True where the foot is lifted.

    Lift is measured against the lower of the two soles in the same frame, so a
    pelvis-fixed FK still identifies the stance foot; at most one foot swings.
    """
    sole = robot.lowest_sole_points(joint_angles)
    lift = sole - sole.min(axis=1, keepdims=True)
    swing = lift > lift_threshold
    frames = np.minimum((np.arange(phase_bins) / phase_bins * len(swing)).astype(int), len(swing) - 1)
    return swing[frames]


def frame_swing_states(robot, joint_angles, lift_threshold=0.015, min_swing_frames=3):
    """Reference cycle [T, 23] -> int [T]: 0 double support, 1 left swing, 2 right swing.

    Swings shorter than min_swing_frames (FK noise around the threshold) count as double support.
    """
    swing = swing_schedule(robot, joint_angles, lift_threshold, phase_bins=len(joint_angles))
    state = np.where(swing[:, 0], 1, np.where(swing[:, 1], 2, 0))
    # remove short swing runs, treating the cycle as periodic
    n = len(state)
    start = int(np.argmax(state != np.roll(state, 1))) if np.any(state != state[0]) else 0
    rolled = np.roll(state, -start)
    boundaries = np.flatnonzero(np.diff(rolled)) + 1
    for run in np.split(np.arange(n), boundaries):
        if rolled[run[0]] != 0 and len(run) < min_swing_frames:
            rolled[run] = 0
    return np.roll(rolled, start)


def build_schedule_table(robot, motion_prim, lift_threshold=0.015, phase_bins=200):
    """[num_prims, phase_bins, 2] swing flags at the nominal playback bin."""
    nominal = round((motion_prim.num_frequency_bins - 1) / 2)
    table = np.zeros((motion_prim.num_motion_prims, phase_bins, 2), dtype=bool)
    for i in range(motion_prim.num_motion_prims):
        length = int(motion_prim.motion_prim_resampled_lens[i, nominal])
        q = motion_prim.motion_prim_joint_angles[i, nominal, :length].cpu().numpy()
        table[i] = swing_schedule(robot, q, lift_threshold, phase_bins)
    return torch.as_tensor(table, device=motion_prim.device)


def gait_rewards(target_swing, feet_contact, feet_yaw_rate, active, slip_clip=2.0):
    """Per-environment terms.

    contact_match: fraction of feet whose contact state matches the reference
    schedule (swing foot in the air, stance foot in contact); 0 when inactive.
    yaw_slip: summed |yaw rate| (rad/s, clipped at slip_clip) of feet in contact.
    The clip keeps random early-training flailing from dominating the reward.
    """
    match = (target_swing != feet_contact).float().mean(dim=1) * active.float()
    slip = (feet_yaw_rate.abs().clamp(max=slip_clip) * feet_contact.float()).sum(dim=1)
    return match, slip
