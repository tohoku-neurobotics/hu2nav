"""
This script demonstrates motion primitives on a Unitree G1.
"""

import argparse

from isaaclab.app import AppLauncher

# add argparse arguments
parser = argparse.ArgumentParser()
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli = parser.parse_args()

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import torch

import isaacsim.core.utils.prims as prim_utils

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation

##
# Pre-defined configs
##
from humanoid.robots.unitree import UNITREE_G1_23DOF_CFG

from modules.motion_prim import MotionPrim


def design_scene() -> Articulation:
    """Designs the scene."""
    # Ground-plane
    cfg = sim_utils.GroundPlaneCfg()
    cfg.func("/World/defaultGroundPlane", cfg)
    # Lights
    cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
    cfg.func("/World/Light", cfg)

    # Origin with G1
    prim_utils.create_prim("/World/Origin", "Xform", translation=torch.zeros(3))

    g1_cfg = UNITREE_G1_23DOF_CFG
    g1_cfg.prim_path = "/World/Origin/Robot"
    g1_cfg.spawn.articulation_props.fix_root_link = True
    g1_cfg.init_state.pos = (0.0, 0.0, 0.94)

    g1 = Articulation(g1_cfg)
    
    return g1


def run_simulator(sim: sim_utils.SimulationContext, entity: Articulation):
    """Runs the simulation loop."""
    # Define simulation stepping
    sim_dt = sim.get_physics_dt()
    sim_time = 0.0
    count = 0
    count_per_reset = 250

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
    actuated_joint_ids, _ = entity.find_joints(actuated_joint_names)

    motion_prim = MotionPrim(motionless_pose=entity.data.default_joint_pos[0], device=sim.device)
    motion_prim.cfg.use_fixed_initialization = True

    # Inputs
    motion_prim_choice = torch.tensor([0], device=sim.device)
    motion_frequency = torch.tensor([-5.0], device=sim.device)
    motionless_envs = torch.tensor([False], device=sim.device)

    # Simulate physics
    while simulation_app.is_running():
        # reset periodically
        if count % count_per_reset == 0:
            # reset counters
            sim_time = 0.0
            count = 0

            # reset robot root state
            root_state = entity.data.default_root_state.clone()
            entity.write_root_pose_to_sim(root_state[:, :7])
            entity.write_root_velocity_to_sim(root_state[:, 7:])

            # reset robot joint state
            joint_pos, joint_vel = entity.data.default_joint_pos.clone(), entity.data.default_joint_vel.clone()
            entity.write_joint_state_to_sim(joint_pos, joint_vel)

            # reset robot internal state
            entity.reset()
            print("[INFO]: Resetting robot state...")

            # Reset state
            motion_prim.reset(torch.tensor([0], device=sim.device))
            print("[INFO]: Resetting motion primitive manager...")

        motion_prim.update_state_from_commands(motion_prim_choice, motionless_envs)
        motion_prim.advance_states(motion_frequency)

        # apply action to the robot
        entity.set_joint_position_target(motion_prim.motion_prims, joint_ids=actuated_joint_ids)
        # write data to sim
        entity.write_data_to_sim()

        # perform step
        sim.step()
        # update sim-time
        sim_time += sim_dt
        count += 1

        # update buffers
        entity.update(sim_dt)


def main():
    # Initialize the simulation context
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=1.0 / 60.0))
    # Set main camera
    sim.set_camera_view(eye=[3.0, 3.0, 3.0], target=[0.0, 0.0, 0.0])

    # Design scene
    entity = design_scene()
    # Play the simulator
    sim.reset()

    # Now we are ready!
    print("[INFO]: Setup complete...")
    # Run the simulator
    run_simulator(sim, entity)


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
