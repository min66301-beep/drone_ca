"""
Phase 3 smoke test — Isaac Lab DirectRLEnv + T1000 DroneCaEnv.

Tests:
  1. DroneCaEnvCfg instantiates correctly
  2. Environment resets without error
  3. 100 random-action steps complete with valid obs/reward shapes
  4. LiDAR voxel grid has correct shape (N, 432) and range [0, 1]
  5. Observation has correct shape (N, 444)
  6. Reward is a finite scalar tensor

Usage:
    ~/IsaacLab/isaaclab.sh -p scripts/sim_phase3_test.py --headless --num_envs 4

Checkpoint: "Phase 3 PASSED" → proceed to Phase 4 (tuning + full training run)
"""

from __future__ import annotations
import argparse
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Phase 3 smoke test")
AppLauncher.add_app_launcher_args(parser)
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--steps",    type=int, default=100)
args = parser.parse_args()
launcher = AppLauncher(args)
simulation_app = launcher.app

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from envs.drone_ca_env import DroneCaEnv, DroneCaEnvCfg
from envs import drone_ca_env_cfg as C

errors = []

# ── Build env ──────────────────────────────────────────────────────────────────
print(f"[Phase3] Building DroneCaEnv with {args.num_envs} envs...")
cfg = DroneCaEnvCfg()
cfg.scene.num_envs = args.num_envs
env = DroneCaEnv(cfg=cfg)

# ── Reset ──────────────────────────────────────────────────────────────────────
obs_dict, _ = env.reset()
obs = obs_dict["policy"]
print(f"[Phase3] Reset OK — obs shape: {obs.shape}")

if obs.shape != (args.num_envs, C.OBS_DIM):
    errors.append(f"Obs shape mismatch: expected ({args.num_envs}, {C.OBS_DIM}), got {obs.shape}")

if obs.isnan().any():
    errors.append("NaN in initial observation")

# ── Step loop ──────────────────────────────────────────────────────────────────
print(f"[Phase3] Running {args.steps} random-action steps...")
for step in range(args.steps):
    action = torch.rand(args.num_envs, C.ACT_DIM, device=env.device) * 2 - 1
    obs_dict, reward, terminated, timed_out, info = env.step(action)
    obs = obs_dict["policy"]

    if step == 0:
        lidar_slice = obs[:, :C.LIDAR_H_BINS * C.LIDAR_V_LAYERS]
        print(f"[Phase3] LiDAR voxel range: [{lidar_slice.min():.3f}, {lidar_slice.max():.3f}]")
        if lidar_slice.min() < 0.0 or lidar_slice.max() > 1.0001:
            errors.append(f"LiDAR values out of [0,1]: [{lidar_slice.min():.3f}, {lidar_slice.max():.3f}]")
        print(f"[Phase3] Reward shape: {reward.shape}, sample: {reward[:2].tolist()}")
        if reward.shape != (args.num_envs,):
            errors.append(f"Reward shape mismatch: {reward.shape}")

    if obs.isnan().any():
        errors.append(f"NaN in obs at step {step}")
        break
    if reward.isnan().any():
        errors.append(f"NaN in reward at step {step}")
        break

    if (step + 1) % 25 == 0:
        print(f"[Phase3] Step {step+1}: terminated={terminated.sum().item()}, "
              f"mean_reward={reward.mean():.3f}")

env.close()

# ── Result ─────────────────────────────────────────────────────────────────────
print("\n" + "═" * 55)
if errors:
    print(f"[Phase3] FAILED:")
    for e in errors:
        print(f"  ✗ {e}")
else:
    print("[Phase3] PASSED ✅ — DroneCaEnv (DirectRLEnv) working correctly")
    print("  → Ready for Phase 4: PPO training run + hyperparameter tuning")
print("═" * 55 + "\n")

simulation_app.close()
