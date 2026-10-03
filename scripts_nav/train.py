# Copyright (c) 2022-2024, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


import argparse
import os
from datetime import datetime 
import torch

# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with graph neural networks.")

parser.add_argument("--num_envs", type=int, default=128, help="Number of environments to simulate.")
parser.add_argument("--seed", type=int, default=1, help="Seed used for the environment")
parser.add_argument("--max_iterations", type=int, default=3000, help="RL Policy training iterations.")
parser.add_argument("--device", type=str, default="cuda:0", help="running device")

args = parser.parse_args()

from policy_nav.on_policy_runner_lidar import OnPolicyRunner
import wandb
from environment.env_wrapper import MultiEnvManager
from environment.env import CrowdSim

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False


def main():
    device = torch.device(args.device)
    experiment_name = 'crowd_navigation_lidar'
    env = MultiEnvManager(seed=args.seed, num_envs=args.num_envs)
    env_eval = CrowdSim(eval=True, seed=args.seed)
    # specify directory for logging experiments
    log_root_path = os.path.join("logs", "run_xxx", experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Logging experiment in directory: {log_root_path}")
    # specify directory for logging runs: {time-stamp}_{run_name}
    log_dir = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_dir = os.path.join(log_root_path, log_dir)

    # log_time = log_dir
    # wandb.tensorboard.patch(root_logdir=log_dir)
    # project_name = 'crowd_navigation'
    # run = wandb.init(
    #     project=project_name,
    #     entity="weizhu996",
    #     name=log_time,
    #     sync_tensorboard=True,
    #     monitor_gym=False,
    #     save_code=False,
    # )

    # create runner
    runner = OnPolicyRunner(env, env_eval, log_dir=log_dir, device=device, seed=args.seed)
    
    # run training
    runner.learn(num_learning_iterations=args.max_iterations)

    # close the simulator
    env.close()
    
    # run.finish()

if __name__ == "__main__":
    # run the main function
    main()




######### ******************** currently, best, ******************** #########
# 2026-02-12_20-43-27
# if reaching_goal:
#     r_main = 20.0
# elif collision:
#     r_main = -20.0
# elif (dmin - self.robot.radius) < 0.5:
#     r_main = 0.2 * np.clip(np.log((dmin - self.robot.radius) / 0.5), -10.0, 0.0)
# else:
#     r_main = 4.0 * (self.goal_distance_last - goal_dist)
# r_spin = -0.05 * action[1] ** 2 
# dv = (action[0] - self.action_last[0]) / self.action_range[1, 0]
# dw = (action[1] - self.action_last[1]) / self.action_range[1, 1]
# r_action_rate = -0.005 * dv * dv - 0.02 * dw * dw
# r_time = -0.025
# reward = r_main + r_spin + r_action_rate + r_time
# add lines for lidar reconstruction
# for j in range(4):
#     line_x_0 = lines[j][0][0]
#     line_y_0 = lines[j][0][1]
#     line_x_1 = lines[j][1][0]
#     line_y_1 = lines[j][1][1]
#     ...
# y-direction margin, 20.0
# seed as 1
# num_envs 128
# peaks at 100%, less detour, less flip
######### ******************** currently, best, ******************** ######### 