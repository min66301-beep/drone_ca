"""
DroneCaEnvCfg — environment configuration for T1000 collision-avoidance task.
Uses Isaac Lab ManagerBasedRLEnv pattern.

Action  : (4,) [VX, VY, Yaw, Thrust] normalized [-1, 1]
Obs     : (444,) — see observations.py for layout
Reward  : goal / collision / altitude / CTE / forward / heading
"""

from __future__ import annotations
from dataclasses import dataclass, field


# ── Path definition ─────────────────────────────────────────────────────────
# [PARAM] straight-line path endpoints (Isaac Sim world coordinates, m)
PATH_START = [0.0,  0.0,  2.0]
PATH_GOAL  = [90.0, 0.0,  2.0]

# ── Drone spawn (fixed start) ────────────────────────────────────────────────
SPAWN_POS     = [0.0, 0.0, 2.0]   # fixed start position (env-local frame)
SPAWN_YAW_STD = 0.1               # yaw noise std-dev (rad)

# [PARAM] altitude band for altitude-hold reward / termination
ALT_TARGET = 2.0    # drone flies at 2m above ground
ALT_MIN    = 0.5    # terminate if below 0.5m
ALT_MAX    = 8.0

# [PARAM] episode length
EPISODE_LENGTH_S = 60.0

# [PARAM] action → velocity scaling
VX_MAX    = 5.0   # m/s
VY_MAX    = 3.0   # m/s
YAW_MAX   = 0.5   # rad/s
THRUST_MAX = 1.0  # normalized (0 = hover, 1 = max up)

# ── Observation space ────────────────────────────────────────────────────────
OBS_DIM = 444   # 432 LiDAR + 12 state

# ── Action space ─────────────────────────────────────────────────────────────
ACT_DIM = 4

# ── Sensor: Livox Mid-360 ────────────────────────────────────────────────────
# All values confirmed from CAD analysis (2026-05-06)
LIDAR_TRANSLATE_Z = 0.1713   # m above drone origin (40.3 + 131 mm)
LIDAR_PITCH_DEG   = -7.0     # degrees (downward tilt)
LIDAR_MAX_RANGE   = 40.0     # m (indoor)
LIDAR_MIN_RANGE   = 0.5      # m
LIDAR_H_FOV       = 360.0
LIDAR_V_FOV_LOW   = -7.0
LIDAR_V_FOV_HIGH  = 52.0
LIDAR_H_BINS      = 72
LIDAR_V_LAYERS    = 6

# ── Physics sim ──────────────────────────────────────────────────────────────
SIM_DT          = 0.01    # s (100 Hz physics)
CONTROL_DT      = 0.05    # s (20 Hz control — 5 physics steps per control step)
DECIMATION      = int(CONTROL_DT / SIM_DT)  # = 5

# ── Scene ────────────────────────────────────────────────────────────────────
NUM_ENVS        = 8192     # [PARAM] 최적 병렬 환경 수
ENV_SPACING     = 100.0   # m — spacing between parallel envs (matches 90m path + margins)

# ── Fixed obstacle positions (env-local frame, XY base; Z set to 5.0 at reset) ─
OBSTACLE_POSITIONS = [
    [15.0, -1.5, 0.0],   # pillar 1
    [40.0,  0.0, 0.0],   # pillar 2
    [55.0, -1.0, 0.0],   # pillar 3
    [80.0, -2.0, 0.0],   # pillar 4
    [80.0,  2.0, 0.0],   # pillar 5
]

# ── Reward weights ────────────────────────────────────────────────────────────
R_CTE           = -0.5    # cross-track error penalty
R_FWD           = +0.3    # forward progress
R_GOAL          = +50.0   # [PARAM] goal bonus (was 10.0 → x5)
R_CRASH         = -10.0   # collision / OOB
R_HEADING       = -0.1    # [PARAM] heading alignment penalty
R_ALT_VIOLATION = -5.0    # [PARAM] altitude violation penalty

# ── Safety / Geometry ────────────────────────────────────────────────────────
SAFETY_RADIUS = 0.7    # [PARAM] LiDAR proximity crash threshold (m)
GOAL_RADIUS   = 2.0    # [PARAM] goal detection radius (m)
OOB_LATERAL   = 15.0   # [PARAM] lateral out-of-bounds limit (m)
