"""
Export trained policy to ONNX for AirSim+UE4 validation.

Usage:
    python scripts/export_onnx.py --checkpoint checkpoints/best_agent.pt
"""

from __future__ import annotations
import argparse
import os
import sys
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from envs import drone_ca_env_cfg as C

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--output", type=str,
                    default=os.path.expanduser("~/Inha_Isaac/drone_ca/checkpoints/t1000_ca_policy.onnx"))
args = parser.parse_args()


class PolicyNetOnly(torch.nn.Module):
    """Wraps only the deterministic forward pass (mean action) for ONNX export."""
    def __init__(self, policy_model):
        super().__init__()
        self.net = policy_model.net

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


# Load policy weights from skrl checkpoint
checkpoint = torch.load(args.checkpoint, map_location="cpu")

# skrl saves model state dicts under "policy" key
from scripts.train import Policy
import gymnasium as gym
import numpy as np

obs_space = gym.spaces.Box(-np.inf, np.inf, shape=(C.OBS_DIM,))
act_space = gym.spaces.Box(-1.0, 1.0, shape=(C.ACT_DIM,))

policy = Policy(obs_space, act_space, device="cpu")
policy.load_state_dict(checkpoint["policy"])
policy.eval()

exportable = PolicyNetOnly(policy)

dummy_input = torch.randn(1, C.OBS_DIM)
torch.onnx.export(
    exportable,
    dummy_input,
    args.output,
    input_names=["observation"],
    output_names=["action"],
    opset_version=17,
    dynamic_axes={"observation": {0: "batch"}, "action": {0: "batch"}},
)
print(f"ONNX model exported to: {args.output}")

# quick sanity check
import onnxruntime as ort
sess = ort.InferenceSession(args.output)
out = sess.run(None, {"observation": dummy_input.numpy()})
print(f"ONNX inference test — action shape: {out[0].shape}, values: {out[0]}")
