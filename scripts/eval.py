"""
Evaluate trained T1000 CA policy.

Usage:
    ~/IsaacLab/isaaclab.sh -p drone_ca/scripts/eval.py
"""

from __future__ import annotations
import os
import sys
import math

from isaaclab.app import AppLauncher
import argparse

parser = argparse.ArgumentParser(description="Eval T1000 CA — skrl PPO")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

# Non-headless: watch the drone fly
args_cli.headless = False

launcher = AppLauncher(args_cli)
simulation_app = launcher.app

import torch
from tqdm import tqdm
from skrl.agents.torch.ppo import PPO
from skrl.agents.torch.ppo.ppo_cfg import PPO_CFG
from skrl.envs.wrappers.torch import wrap_env
from skrl.models.torch import DeterministicMixin, GaussianMixin, Model
from skrl.memories.torch import RandomMemory

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from envs.drone_ca_env import DroneCaEnv, DroneCaEnvCfg
from envs import drone_ca_env_cfg as C

# ── Constants ────────────────────────────────────────────────────────────────
NUM_ENVS        = 256
TARGET_EPISODES = 500
CHECKPOINT      = os.path.expanduser(
    "~/Inha_Isaac/drone_ca/logs/ppo_t1000_ca/checkpoints/best_agent.pt"
)
GOAL_POS_LOCAL  = torch.tensor([90.0, 0.0, 2.0])  # env-local goal
SUCCESS_DIST    = 2.0    # m — within this → SUCCESS
CRASH_Z         = 0.2    # m — below this → CRASH
MAX_STEPS       = math.ceil(C.EPISODE_LENGTH_S / (C.DECIMATION * C.SIM_DT))  # 1200
OOB_Y           = 15.0   # m lateral → OUT_OF_BOUNDS

PRINT_INTERVAL  = 50


# ── Model definitions (mirror of train.py) ───────────────────────────────────

class Policy(GaussianMixin, Model):
    def __init__(self, observation_space, action_space, device,
                 clip_actions=False, clip_log_std=True, min_log_std=-20, max_log_std=2):
        Model.__init__(self, observation_space=observation_space,
                       action_space=action_space, device=device)
        GaussianMixin.__init__(self, clip_actions=clip_actions,
                               clip_log_std=clip_log_std,
                               min_log_std=min_log_std, max_log_std=max_log_std)
        self.net = torch.nn.Sequential(
            torch.nn.Linear(C.OBS_DIM, 512), torch.nn.ELU(),
            torch.nn.Linear(512, 256),       torch.nn.ELU(),
            torch.nn.Linear(256, 128),       torch.nn.ELU(),
            torch.nn.Linear(128, C.ACT_DIM), torch.nn.Tanh(),
        )
        self.log_std = torch.nn.Parameter(torch.zeros(C.ACT_DIM))

    def compute(self, inputs, role):
        return self.net(inputs["observations"]), {"log_std": self.log_std}


class Value(DeterministicMixin, Model):
    def __init__(self, observation_space, action_space, device, clip_actions=False):
        Model.__init__(self, observation_space=observation_space,
                       action_space=action_space, device=device)
        DeterministicMixin.__init__(self, clip_actions=clip_actions)
        self.net = torch.nn.Sequential(
            torch.nn.Linear(C.OBS_DIM, 512), torch.nn.ELU(),
            torch.nn.Linear(512, 256),       torch.nn.ELU(),
            torch.nn.Linear(256, 128),       torch.nn.ELU(),
            torch.nn.Linear(128, 1),
        )

    def compute(self, inputs, role):
        return self.net(inputs["observations"]), {}


# ── Environment ───────────────────────────────────────────────────────────────
device = "cuda:0"
env_cfg = DroneCaEnvCfg()
env_cfg.scene.num_envs = NUM_ENVS
env = wrap_env(DroneCaEnv(cfg=env_cfg))

# ── Agent ─────────────────────────────────────────────────────────────────────
ppo_cfg = PPO_CFG(
    rollouts=16,
    experiment={
        "directory": os.path.expanduser("~/Inha_Isaac/drone_ca/logs"),
        "experiment_name": "ppo_t1000_ca_eval",
    },
)
models = {
    "policy": Policy(env.observation_space, env.action_space, device),
    "value":  Value(env.observation_space, env.action_space, device),
}
memory = RandomMemory(memory_size=16, num_envs=env.num_envs, device=device)
agent = PPO(models=models, memory=memory, cfg=ppo_cfg,
            observation_space=env.observation_space,
            action_space=env.action_space,
            device=device)

agent.load(CHECKPOINT)
print(f"[eval] Loaded checkpoint: {CHECKPOINT}")

for m in models.values():
    m.eval()

# ── Metric accumulators ───────────────────────────────────────────────────────
outcomes     = {"success": 0, "crash": 0, "timeout": 0, "oob": 0}
ep_lengths   : list[int]   = []
ep_goal_dists: list[float] = []
ep_min_z     : list[float] = []

# Per-env step / min-Z buffers (reset on episode end)
env_steps = torch.zeros(NUM_ENVS, dtype=torch.long,  device=device)
env_min_z = torch.full((NUM_ENVS,), float("inf"),    device=device)

completed  = 0
last_print = 0

goal_local = GOAL_POS_LOCAL.to(device)  # (3,)


def _print_progress(label: str) -> None:
    tot  = max(completed, 1)
    avg_s = sum(ep_lengths)   / max(len(ep_lengths),    1)
    avg_d = sum(ep_goal_dists)/ max(len(ep_goal_dists), 1)
    bar = "━" * 30
    print(f"\n{bar}")
    print(f"  {label}")
    print(f"  ✅ Success:  {outcomes['success']:4d} ({100*outcomes['success']/tot:5.1f}%)")
    print(f"  💥 Crash:   {outcomes['crash']:4d} ({100*outcomes['crash']/tot:5.1f}%)")
    print(f"  ⏱️  Timeout:  {outcomes['timeout']:4d} ({100*outcomes['timeout']/tot:5.1f}%)")
    print(f"  🚫 OOB:      {outcomes['oob']:4d} ({100*outcomes['oob']/tot:5.1f}%)")
    print(f"  Avg steps: {avg_s:6.1f} | Avg goal dist: {avg_d:5.1f}m")
    print(bar)


# ── Evaluation loop ───────────────────────────────────────────────────────────
obs, _ = env.reset()
env_steps[:] = 0
env_min_z[:] = float("inf")

pbar = tqdm(total=TARGET_EPISODES, desc="Episodes", unit="ep")

with torch.no_grad():
    while completed < TARGET_EPISODES:
        # Deterministic inference: use policy mean (no sampling)
        outputs = agent.policy.act({"observations": obs}, role="policy")
        actions = outputs[0]  # (N, ACT_DIM) — mean action

        obs, _rewards, terminated, truncated, _infos = env.step(actions)

        pos_w    = env.unwrapped.robot.data.root_pos_w   # (N, 3) world
        env_orig = env.unwrapped.scene.env_origins        # (N, 3)
        pos_loc  = pos_w - env_orig                       # env-local (N, 3)

        env_steps += 1
        env_min_z  = torch.minimum(env_min_z, pos_w[:, 2])

        done = terminated | truncated  # (N,) bool

        if done.any():
            done_ids = done.nonzero(as_tuple=True)[0]

            for idx in done_ids:
                if completed >= TARGET_EPISODES:
                    break

                i = idx.item()

                goal_dist = float(
                    torch.norm(goal_local - pos_loc[i]).item()
                )
                steps = int(env_steps[i].item())
                min_z = float(env_min_z[i].item())

                # Classify: order matters — success first, then OOB, crash, timeout
                if goal_dist < SUCCESS_DIST:
                    outcomes["success"] += 1
                elif pos_loc[i, 1].abs().item() > OOB_Y:
                    outcomes["oob"] += 1
                elif pos_w[i, 2].item() < CRASH_Z or bool(terminated[i]):
                    outcomes["crash"] += 1
                else:
                    outcomes["timeout"] += 1

                ep_lengths.append(steps)
                ep_goal_dists.append(goal_dist)
                ep_min_z.append(min_z)

                completed += 1
                pbar.update(1)

                # Reset per-env accumulators
                env_steps[i] = 0
                env_min_z[i] = float("inf")

            # Print progress every PRINT_INTERVAL completed episodes
            if completed - last_print >= PRINT_INTERVAL and completed > 0:
                _print_progress(f"[{completed}/{TARGET_EPISODES} episodes]")
                last_print = completed

pbar.close()

# ── Final summary ─────────────────────────────────────────────────────────────
_print_progress(f"FINAL SUMMARY  [{completed} episodes]")

print("\n[eval] 평가 완료. Enter를 누르면 종료됩니다...")
try:
    while True:
        simulation_app.update()
        if not simulation_app.is_running():
            break
except KeyboardInterrupt:
    pass

input("\n[eval] Isaac Sim 창을 보고 Enter를 눌러 종료하세요...")

env.close()
simulation_app.close()
