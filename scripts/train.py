"""
Train T1000 CA policy using skrl 2.0 PPO in Isaac Lab.

Usage:
    # headless (training)
    ~/IsaacLab/_isaac_sim/python.sh -u scripts/train.py --headless

    # resume
    ~/IsaacLab/_isaac_sim/python.sh -u scripts/train.py --headless --checkpoint checkpoints/best_agent.pt
"""

from __future__ import annotations
import argparse
import os
import sys

# ── Isaac Lab AppLauncher must come before any omni/torch imports ────────────
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Train T1000 CA — skrl PPO")
AppLauncher.add_app_launcher_args(parser)
parser.add_argument("--checkpoint", type=str, default=None,
                    help="Path to skrl checkpoint to resume from")
parser.add_argument("--num_envs", type=int, default=None,
                    help="Override NUM_ENVS from config")
args = parser.parse_args()
launcher = AppLauncher(args)
simulation_app = launcher.app

# ── safe to import torch / skrl / Isaac Lab now ──────────────────────────────
import torch
from skrl.agents.torch.ppo import PPO
from skrl.agents.torch.ppo.ppo_cfg import PPO_CFG
from skrl.trainers.torch import SequentialTrainer
from skrl.trainers.torch.sequential import SequentialTrainerCfg
from skrl.envs.wrappers.torch import wrap_env
from skrl.models.torch import DeterministicMixin, GaussianMixin, Model
from skrl.memories.torch import RandomMemory

# project root on path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from envs.drone_ca_env import DroneCaEnv, DroneCaEnvCfg
from envs import drone_ca_env_cfg as C


# ── Model definitions ────────────────────────────────────────────────────────

class Policy(GaussianMixin, Model):
    def __init__(self, observation_space, action_space, device,
                 clip_actions=False, clip_log_std=True, min_log_std=-20, max_log_std=2):
        Model.__init__(self, observation_space=observation_space, action_space=action_space, device=device)
        GaussianMixin.__init__(self, clip_actions=clip_actions, clip_log_std=clip_log_std,
                               min_log_std=min_log_std, max_log_std=max_log_std)

        self.net = torch.nn.Sequential(
            torch.nn.Linear(C.OBS_DIM, 512),
            torch.nn.ELU(),
            torch.nn.Linear(512, 256),
            torch.nn.ELU(),
            torch.nn.Linear(256, 128),
            torch.nn.ELU(),
            torch.nn.Linear(128, C.ACT_DIM),
            torch.nn.Tanh(),
        )
        self.log_std = torch.nn.Parameter(torch.zeros(C.ACT_DIM))

    def compute(self, inputs, role):
        return self.net(inputs["observations"]), {"log_std": self.log_std}


class Value(DeterministicMixin, Model):
    def __init__(self, observation_space, action_space, device, clip_actions=False):
        Model.__init__(self, observation_space=observation_space, action_space=action_space, device=device)
        DeterministicMixin.__init__(self, clip_actions=clip_actions)

        self.net = torch.nn.Sequential(
            torch.nn.Linear(C.OBS_DIM, 512),
            torch.nn.ELU(),
            torch.nn.Linear(512, 256),
            torch.nn.ELU(),
            torch.nn.Linear(256, 128),
            torch.nn.ELU(),
            torch.nn.Linear(128, 1),
        )

    def compute(self, inputs, role):
        return self.net(inputs["observations"]), {}



# ── Environment setup ────────────────────────────────────────────────────────

device = "cuda:0"
env_cfg = DroneCaEnvCfg()
if args.num_envs:
    env_cfg.scene.num_envs = args.num_envs
env = wrap_env(DroneCaEnv(cfg=env_cfg))

# ── PPO configuration ─────────────────────────────────────────────────────────
# [PARAM] hyperparameters — adjust based on training results
# rollouts=160: steps per env per update; buffer = 160 × 8192 = 1,310,720 experiences
ppo_cfg = PPO_CFG(
    rollouts=160,             # [PARAM] 40m / 5m/s / 0.05s = 160 steps (was 32)
    learning_epochs=8,        # [PARAM] gradient epochs per rollout
    mini_batches=8,           # [PARAM] minibatches per epoch
    discount_factor=0.99,
    gae_lambda=0.95,          # skrl 2.0: lambda → gae_lambda
    learning_rate=3e-4,
    grad_norm_clip=0.5,
    ratio_clip=0.2,
    value_loss_scale=0.5,
    entropy_loss_scale=0.01,
    experiment={
        "directory": os.path.expanduser("~/Inha_Isaac/drone_ca/logs"),
        "experiment_name": "ppo_t1000_ca",
        "checkpoint_interval": 1_000_000,  # [PARAM] save every 1M timesteps
        "write_interval": 1000,
    },
)

models = {
    "policy": Policy(env.observation_space, env.action_space, device),
    "value":  Value(env.observation_space, env.action_space, device),
}
memory = RandomMemory(memory_size=160, num_envs=env.num_envs, device=device)  # must equal rollouts
agent = PPO(models=models, memory=memory, cfg=ppo_cfg,
            observation_space=env.observation_space,
            action_space=env.action_space,
            device=device)

if args.checkpoint:
    agent.load(args.checkpoint)
    print(f"[train] Resumed from checkpoint: {args.checkpoint}")

# ── Train ────────────────────────────────────────────────────────────────────
trainer_cfg = SequentialTrainerCfg(
    timesteps=10_000_000,   # [PARAM] total training timesteps
    headless=True,
    disable_progressbar=False,
)
trainer = SequentialTrainer(cfg=trainer_cfg, env=env, agents=agent)
trainer.train()
simulation_app.close()
