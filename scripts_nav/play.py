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
parser.add_argument("--device", type=str, default="cuda:0", help="running device")

args = parser.parse_args()

from policy_nav.on_policy_runner_lidar import OnPolicyRunner
from environment.env_wrapper import MultiEnvManager
# from environment.env import CrowdSim
from environment.env_for_generalization import CrowdSim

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
    run_time = "2026-06-26_11-13-55"
    model_id = 2580  
    checkpoint = "model_" + str(model_id) + '.pt' 
    eval_folder = "eval_" + str(model_id)
    log_dir = os.path.join(log_root_path, run_time, eval_folder)
    resume_path = os.path.join(log_root_path, run_time, checkpoint)

    # export the trained policy to JIT and ONNX formats
    export_model_dir = os.path.join(os.path.dirname(resume_path), "exported")

    # create runner
    runner = OnPolicyRunner(env, env_eval, log_dir=log_dir, device=device, seed=args.seed)
    runner.load(resume_path)
    runner.export_policy_to_onnx(export_model_dir)
    runner.eval_policy(save_all=True, eval_episodes=500, save_txt=False)
    
    # close the simulator
    env.close()
    
    # run.finish()

if __name__ == "__main__":
    # run the main function
    main()
