"""
Evaluate a trained T1000 CA policy.

Usage:
    ~/IsaacLab/isaaclab.sh -p scripts/eval.py --checkpoint checkpoints/best_agent.pt
"""

from __future__ import annotations
import argparse
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Evaluate T1000 CA policy")
AppLauncher.add_app_launcher_args(parser)
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--num_episodes", type=int, default=100)
args = parser.parse_args()
launcher = AppLauncher(args)
simulation_app = launcher.app

import torch
import numpy as np
from skrl.agents.torch.ppo import PPO, PPO_DEFAULT_CONFIG
from skrl.envs.wrappers.torch import IsaacLabWrapper

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from envs.drone_ca_env import DroneCaEnv
from envs import drone_ca_env_cfg as C
from scripts.train import Policy, Value


num_envs = 1
env = IsaacLabWrapper(DroneCaEnv(num_envs=num_envs))
device = "cuda:0"

ppo_cfg = PPO_DEFAULT_CONFIG.copy()
ppo_cfg["device"] = device
models = {
    "policy": Policy(env.observation_space, env.action_space, device),
    "value":  Value(env.observation_space, env.action_space, device),
}
agent = PPO(models=models, cfg=ppo_cfg, env=env)
agent.load(args.checkpoint)
agent.set_running_mode("eval")

successes = 0
for ep in range(args.num_episodes):
    obs, _ = env.reset()
    done = False
    while not done:
        with torch.no_grad():
            action = agent.act(obs, timestep=0, timesteps=0)[0]
        obs, reward, terminated, truncated, info = env.step(action)
        done = bool(terminated.any() or truncated.any())
    if info.get("success"):
        successes += 1

success_rate = successes / args.num_episodes
print(f"Success rate over {args.num_episodes} episodes: {success_rate:.2%}")
simulation_app.close()
