"""Kinematic playback of motion references (Unitree RL Gym joint order) on the G1 in MuJoCo, recorded to a video.

Each reference plays one frequency bin (default: the middle one) in a loop. The pelvis follows the reference root x
(accumulated over cycles, y and yaw zero) and is lowered so that the lowest foot touches the floor. One row per
reference, one column per camera view (front, side, three-quarter).

usage: python scripts_loco/visualize_reference_mujoco.py out.mp4 old.npz:"walk (old)" new.npz:"walk wide (new)" [--cycles 6]
"""
import argparse

import imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SCENE = "/home/wei/unitree_mujoco/unitree_robots/g1/scene_23dof.xml"
ORDER = ["left_hip_pitch", "left_hip_roll", "left_hip_yaw", "left_knee", "left_ankle_pitch", "left_ankle_roll",
         "right_hip_pitch", "right_hip_roll", "right_hip_yaw", "right_knee", "right_ankle_pitch", "right_ankle_roll",
         "waist_yaw", "left_shoulder_pitch", "left_shoulder_roll", "left_shoulder_yaw", "left_elbow", "left_wrist_roll",
         "right_shoulder_pitch", "right_shoulder_roll", "right_shoulder_yaw", "right_elbow", "right_wrist_roll"]
VIEWS = {"front": (180.0, -10.0), "side": (90.0, -10.0), "three-quarter": (135.0, -20.0)}  # azimuth, elevation


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("refs", nargs="+", help="path.npz[:label]")
    p.add_argument("--bin", type=int, default=250)
    p.add_argument("--cycles", type=int, default=6)
    p.add_argument("--size", default="480,400")
    a = p.parse_args()
    w, h = (int(v) for v in a.size.split(","))

    m = mujoco.MjModel.from_xml_path(SCENE)
    m.vis.global_.offwidth, m.vis.global_.offheight = max(w, 640), max(h, 480)
    d = mujoco.MjData(m)
    qadr = [m.joint(n + "_joint").qposadr[0] for n in ORDER]
    feet = [g for g in range(m.ngeom) if "ankle_roll" in m.body(m.geom_bodyid[g]).name and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE]
    renderer = mujoco.Renderer(m, h, w)
    font = ImageFont.load_default(size=22) if hasattr(ImageFont, "load_default") else None

    refs = []
    for spec in a.refs:
        path, _, label = spec.partition(":")
        z = np.load(path)
        n = int(z["length_resampled"][a.bin])
        q = z["joint_angles_resampled"][a.bin, :n]
        x = z["root_state_resampled"][a.bin, :n, 0]
        step = x[-1] - x[0] + (x[1] - x[0])  # root advance per cycle
        refs.append((label or path.split("/")[-1], q, x - x[0], step))

    n_frames = max(len(r[1]) for r in refs) * a.cycles
    writer = imageio.get_writer(a.out, fps=50, codec="libx264", quality=8)
    for t in range(n_frames):
        rows = []
        for label, q, x, step in refs:
            n = len(q)
            k, c = t % n, t // n
            d.qpos[:] = 0.0
            d.qpos[3] = 1.0
            d.qpos[0] = x[k] + c * step
            d.qpos[2] = 1.0
            d.qpos[qadr] = q[k]
            mujoco.mj_kinematics(m, d)
            d.qpos[2] -= min(d.geom_xpos[g, 2] - m.geom_size[g, 0] for g in feet)
            mujoco.mj_forward(m, d)
            tiles = []
            for name, (az, el) in VIEWS.items():
                cam = mujoco.MjvCamera()
                cam.lookat[:] = (d.qpos[0], 0.0, 0.55)
                cam.distance, cam.azimuth, cam.elevation = 2.4, az, el
                renderer.update_scene(d, camera=cam)
                img = Image.fromarray(renderer.render())
                ImageDraw.Draw(img).text((10, 8), f"{label} - {name}", fill=(255, 255, 255), font=font)
                tiles.append(np.asarray(img))
            rows.append(np.concatenate(tiles, axis=1))
        writer.append_data(np.concatenate(rows, axis=0))
    writer.close()
    print(f"wrote {a.out}: {n_frames} frames, {len(refs)} references x {len(VIEWS)} views")


if __name__ == "__main__":
    main()
