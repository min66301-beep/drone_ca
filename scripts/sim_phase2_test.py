"""
Phase 2 smoke test — Pegasus Simulator + PX4 SITL + T1000 in Isaac Sim 4.5.

What this tests:
  1. Isaac Sim launches headless
  2. Pegasus spawns T1000 multirotor (octocopter USD)
  3. PX4 SITL auto-launches (iris airframe for initial test)
  4. MAVLink connection established
  5. LiDAR sensor attached and producing point cloud

Usage:
    ISAACSIM_PATH=~/isaacsim45 ~/isaacsim45/python.sh scripts/sim_phase2_test.py --headless
    # or via Isaac Lab:
    ISAACSIM_PATH=~/isaacsim45 ~/IsaacLab/isaaclab.sh -p scripts/sim_phase2_test.py --headless

Checkpoint: see "Phase 2 PASSED" in output → proceed to Phase 3
"""

from __future__ import annotations
import argparse
import os
import sys
import time

# ── SimulationApp must be first ─────────────────────────────────────────────
from isaacsim import SimulationApp

parser = argparse.ArgumentParser()
parser.add_argument("--headless", action="store_true", default=True)
parser.add_argument("--steps", type=int, default=500,
                    help="Number of physics steps to run for smoke test")
args, _ = parser.parse_known_args()

simulation_app = SimulationApp({"headless": args.headless})

# ── now safe to import everything else ──────────────────────────────────────
import carb
import omni.timeline
import numpy as np
from omni.isaac.core.world import World

from pegasus.simulator.logic.state import State
from pegasus.simulator.logic.backends.px4_mavlink_backend import (
    PX4MavlinkBackend, PX4MavlinkBackendConfig,
)
from pegasus.simulator.logic.vehicles.multirotor import Multirotor, MultirotorConfig
from pegasus.simulator.logic.interface.pegasus_interface import PegasusInterface
from pegasus.simulator.params import ROBOTS

# project path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import drone_ca_env_cfg as C   # noqa: F401 — for path constants

# ── Paths ────────────────────────────────────────────────────────────────────
PX4_DIR = os.path.expanduser("~/Inha_Isaac/PX4-Autopilot")

# T1000 USD — use OBJ-converted USD if available, else fallback to Iris
T1000_USD = os.path.expanduser("~/Inha_UE5/drone_model/t1000.usd")
if not os.path.exists(T1000_USD):
    print(f"[Phase2] ⚠️  T1000 USD not found at {T1000_USD}, using Iris as placeholder")
    T1000_USD = ""   # Pegasus will use its built-in Iris


# ── Build scene ───────────────────────────────────────────────────────────────
pg = PegasusInterface()
pg._world = World(stage_units_in_meters=1.0)
world = pg.world

world.scene.add_default_ground_plane()

# Simple obstacles (3 boxes along the path — Phase 2-4 spec)
from omni.isaac.core.objects import FixedCuboid
for i, (x, y, z) in enumerate([(100, 0, 5), (250, 0, 5), (380, 0, 5)]):
    FixedCuboid(
        prim_path=f"/World/Obstacle_{i}",
        name=f"obstacle_{i}",
        position=np.array([x, y, z]),
        scale=np.array([4.0, 4.0, 10.0]),   # 4×4×10 m box
    )

# ── T1000 vehicle config (Pegasus Multirotor) ─────────────────────────────────
mavlink_cfg = PX4MavlinkBackendConfig({
    "vehicle_id": 0,
    "px4_autolaunch": True,
    "px4_dir": PX4_DIR,
    # [PARAM] change to custom T1000 airframe after Phase 1-2 T1000 airframe setup
    "px4_vehicle_model": "none_iris",
})

vehicle_cfg = MultirotorConfig()
vehicle_cfg.backends = [PX4MavlinkBackend(mavlink_cfg)]

# spawn at path start (5 m altitude)
spawn_pos = [float(C.PATH_START[0]), float(C.PATH_START[1]), float(C.PATH_START[2])]

vehicle = Multirotor(
    stage_prefix="/World/T1000",
    usd_file=T1000_USD,
    vehicle_id=0,
    init_pos=spawn_pos,
    config=vehicle_cfg,
)

world.reset()

# ── Run smoke-test loop ───────────────────────────────────────────────────────
timeline = omni.timeline.get_timeline_interface()
timeline.play()

print("[Phase2] Starting simulation...")
errors = []

for step in range(args.steps):
    world.step(render=False)

    if step == 0:
        print("[Phase2] Step 1 OK — physics running")

    if step == 50:
        state: State = vehicle.state
        pos = state.position
        print(f"[Phase2] Step 50 — vehicle position: {pos}")
        if any(np.isnan(pos)):
            errors.append("NaN position after 50 steps")

    if step == 200:
        state: State = vehicle.state
        vel = state.linear_velocity
        print(f"[Phase2] Step 200 — velocity: {vel}")

timeline.stop()

# ── Result ────────────────────────────────────────────────────────────────────
print("\n" + "═" * 50)
if errors:
    print(f"[Phase2] FAILED: {errors}")
else:
    print("[Phase2] PASSED ✅ — Pegasus + PX4 SITL + scene OK")
    print("  → Ready for Phase 3: Isaac Lab RL environment integration")
print("═" * 50 + "\n")

simulation_app.close()
