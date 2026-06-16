"""
This script demonstrates an interactive demo for Visual AI-MP, with user commands given via keyboard.

.. code-block:: bash

    # Usage
    ./isaaclab.sh -p scripts/demos/interactive_demo.py --checkpoint <path_to_trained_model.pt>

"""

"""Launch Isaac Sim Simulator first."""

import argparse
import os

from isaaclab.app import AppLauncher

import cli_args as cli_args  # isort: skip

# Add argparse arguments
parser = argparse.ArgumentParser(
    description="This script demonstrates an interactive demo for Visual AI-MP, with user commands given via keyboard."
)
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)

# Parse arguments
args_cli = parser.parse_args()

# Launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import torch
import gymnasium as gym

import carb
import omni
from rsl_rl.runners import OnPolicyRunner

from isaaclab.utils.assets import retrieve_file_path
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper

from humanoid.tasks.direct.humanoid.vaimp_env_cfg import VAIMPEnvCfg_PLAY
import humanoid.tasks  # noqa: F401

from dataclasses import dataclass

# Task metadata
TASK = "VAIMP-v0"
RL_LIBRARY = "rsl_rl"

# Command start index in the policy's observation space
CMD_OBS_OFF = 55

# For interpreted input commands
@dataclass
class InputCmd: 
    v_x: float
    v_yaw: float
    gait_idx: int


class VAIMPDemo:
    """
    This class provides an interactive demo for Visual AI-MP, with user commands given via keyboard.

    - UP: Move forward
    - LEFT: Turn left (or stop turning if currently turning right)
    - RIGHT: Turn right (or stop turning if currently turning left)
    - DOWN: Stop
    - A and D: Scroll through gait types
    """

    def __init__(self):
        # Parse cfg and cli args
        agent_cfg: RslRlOnPolicyRunnerCfg = cli_args.parse_rsl_rl_cfg(TASK, args_cli)

        # Resolve model path
        log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
        log_root_path = os.path.abspath(log_root_path)
        if args_cli.checkpoint:
            resume_path = retrieve_file_path(args_cli.checkpoint)
        else:
            resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

        # Modify config for interactive demo
        env_cfg = VAIMPEnvCfg_PLAY()
        env_cfg.scene.num_envs = 1
        env_cfg.episode_length_s = 1000000

        # wrap around env for rsl-rl
        self.env = gym.make(TASK, cfg=env_cfg, render_mode=None)
        self.env = RslRlVecEnvWrapper(self.env, clip_actions=agent_cfg.clip_actions)

        self.device = self.env.unwrapped.device
        self.num_motion_prims = self.env.unwrapped.motion_prim.num_motion_prims
        self.vel_x_limits = self.env.unwrapped.cfg.command_lin_vel_x_range

        # load previously trained model
        ppo_runner = OnPolicyRunner(self.env, agent_cfg.to_dict(), log_dir=None, device=self.device)
        ppo_runner.load(resume_path)
        # obtain the trained policy for inference
        self.policy = ppo_runner.get_inference_policy(device=self.device)

        # Initialize working variables
        self.env_cmd = torch.zeros(1, 3 + self.num_motion_prims + 1, device=self.device)
        self.input_cmd = InputCmd(0.0, 0.0, 0)

        # Initialize input interface
        self.set_up_keyboard()

    def prepare_commands(self):
        # One hot encode gait type command
        motion_prim_choice = self.input_cmd.gait_idx * torch.ones((1, ), dtype=torch.long, device=self.device)
        self.env_cmd[:, 3:-1] = torch.nn.functional.one_hot(motion_prim_choice, num_classes=self.num_motion_prims).float()

        # Scale forward velocity
        self.env_cmd[:, 0] = self.input_cmd.v_x * self.env.unwrapped.motion_prim.motion_prim_vel_factors[motion_prim_choice]
        self.env_cmd[:, 1] = 0.0
        self.env_cmd[:, 2] = self.input_cmd.v_yaw

        # Clamp scaled x-axis linear velocity commands
        self.env_cmd[:, 0] = torch.clamp(self.env_cmd[:, 0], *self.vel_x_limits)

        # Handle motionless command
        motionless_envs = torch.logical_and(torch.norm(self.env_cmd[:, :2], dim=1) < 1e-6, torch.abs(self.env_cmd[:, 2]) < 1e-1)
        self.env_cmd[:, -1] = torch.where(motionless_envs, 1.0, 0.0)

    def update_env_commands(self, obs):
        obs[:, CMD_OBS_OFF:CMD_OBS_OFF + 3 + self.num_motion_prims + 1] = self.env_cmd
        self.env.unwrapped.commands = self.env_cmd.clone()

        return obs

    def set_up_keyboard(self):
        """Sets up interface for keyboard input and registers the desired keys for control."""
        self._input = carb.input.acquire_input_interface()
        self._keyboard = omni.appwindow.get_default_app_window().get_keyboard()
        self._sub_keyboard = self._input.subscribe_to_keyboard_events(self._keyboard, self.on_keyboard_event)

    def on_keyboard_event(self, event):
        if event.type == carb.input.KeyboardEventType.KEY_PRESS:
            # Arrow keys for movement, A and D to scroll through gait types
            if event.input.name == "UP":
                self.input_cmd.v_x = 1.0
            elif event.input.name == "LEFT":
                self.input_cmd.v_yaw = 0.5 if self.input_cmd.v_yaw != -0.5 else 0
            elif event.input.name == "RIGHT":
                self.input_cmd.v_yaw = -0.5 if self.input_cmd.v_yaw != 0.5 else 0
            elif event.input.name == "DOWN":
                self.input_cmd.v_x = 0.0
            elif event.input.name == "A":
                self.input_cmd.gait_idx -= 1
            elif event.input.name == "D":
                self.input_cmd.gait_idx += 1

            # Wrap around
            if self.input_cmd.gait_idx < 0:
                self.input_cmd.gait_idx = self.num_motion_prims - 1
            elif self.input_cmd.gait_idx >= self.num_motion_prims:
                self.input_cmd.gait_idx = 0

        self.prepare_commands()

    def reset(self):        
        self.input_cmd = InputCmd(0.0, 0.0, 0)
        self.prepare_commands()
        

def main():
    """Main function."""
    demo_vaimp = VAIMPDemo()

    obs, _ = demo_vaimp.env.reset()
    demo_vaimp.reset()
    obs = demo_vaimp.update_env_commands(obs)

    while simulation_app.is_running():
        with torch.inference_mode():
            action = demo_vaimp.policy(obs)
            obs, _, dones, _ = demo_vaimp.env.step(action)

            # overwrite command based on keyboard input
            obs = demo_vaimp.update_env_commands(obs)

        if dones[0]:
            demo_vaimp.reset()


if __name__ == "__main__":
    main()
    simulation_app.close()
