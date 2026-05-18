"""
Isaac Lab T1000 training configuration.
Ported from AirSim config.py with Isaac-specific adjustments:
  - num_envs: 1 → 16  (vectorised Isaac envs)
  - PPO device: "cpu" → "cuda" (GPU training)
  - Lagrangian / cost components removed (no cost signal in Isaac env)
  - Zero-weight reward components dropped
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Tuple


# ============================================================
# Environment
# ============================================================

NUM_ENVS: int = 16                   # parallel Isaac Lab environments

ACTION_VX_MAX: float = 3.0           # m/s  forward velocity command range
ACTION_VY_MAX: float = 2.0           # m/s  lateral velocity command range

EPISODE_LENGTH_S: float = 30.0       # seconds per episode
SIM_DT: float = 0.01                 # Isaac sim step [s]
DECIMATION: int = 10                 # policy runs every DECIMATION sim steps
# effective policy dt = SIM_DT * DECIMATION = 0.10 s

# Goal / spawn
GOAL_POS: Tuple[float, float, float] = (15.0, 0.0, 1.5)
GOAL_REACHED_RADIUS_M: float = 5.0
Z_TARGET: float = 1.5               # altitude setpoint [m]


# ============================================================
# Reward weights
# ============================================================

REWARD_GOAL_PROGRESS_WEIGHT: float = 15.0
REWARD_GOAL_BACKWARD_WEIGHT: float = 3.0   # retreat multiplier (>1 = harsher)
REWARD_GOAL_REACHED_BONUS: float   = 300.0
REWARD_SPEED_BONUS: float          = 100.0  # fast-arrival sparse bonus
REWARD_SPEED_BONUS_RADIUS_M: float = 15.0

REWARD_VX_BONUS_WEIGHT: float      = 2.0   # goal-directed velocity reward

REWARD_CROSS_TRACK_WEIGHT: float   = 0.05
CROSS_TRACK_TOLERANCE_M: float     = 3.0

REWARD_COLLISION_PENALTY: float    = -2.0
REWARD_NEAR_OBSTACLE_THRESHOLD_M: float = 0.5
REWARD_NEAR_OBSTACLE_PENALTY: float = -0.5

# Smoothness (action jerk + magnitude)
REWARD_SMOOTH_VX_WEIGHT: float     = 0.05
REWARD_SMOOTH_VY_WEIGHT: float     = 0.05
REWARD_ACTION_MAG_WEIGHT: float    = 0.05

# Zeroed / removed (vz penalty, heading penalty, time penalty):
# REWARD_VZ_PENALTY_WEIGHT        = 0.0  → dropped
# REWARD_HEADING_WEIGHT           = 0.0  → dropped
# REWARD_TIME_PENALTY             = 0.0  → dropped


# ============================================================
# PPO hyperparameters  (SB3 PPO)
# ============================================================

PPO_LEARNING_RATE: float    = 1e-4
PPO_N_STEPS: int            = 2048    # steps per env per rollout
PPO_BATCH_SIZE: int         = 64
PPO_N_EPOCHS: int           = 5
PPO_GAMMA: float            = 0.99
PPO_GAE_LAMBDA: float       = 0.95
PPO_CLIP_RANGE: float       = 0.1
PPO_ENT_COEF: float         = 0.1
PPO_VF_COEF: float          = 0.5
PPO_MAX_GRAD_NORM: float    = 0.5
PPO_TARGET_KL: float        = 0.02

# MlpPolicy network architecture
PPO_POLICY_NET_ARCH: dict   = dict(pi=[128, 128], vf=[256, 256, 128])

PPO_DEVICE: str             = "cuda"   # "cpu" fallback if no GPU


# ============================================================
# Training schedule
# ============================================================

TOTAL_TIMESTEPS: int        = 5_000_000    # total env steps
SAVE_FREQ: int              = 100_000      # checkpoint every N env steps
LOG_INTERVAL: int           = 10           # SB3 log every N rollouts

CHECKPOINT_DIR: str         = "checkpoints"
TENSORBOARD_LOG_DIR: str    = "runs"
VEC_NORMALIZE_PATH: str     = "vec_normalize.pkl"
BEST_MODEL_PATH: str        = "best_model"


# ============================================================
# Curriculum spawn configuration
# ============================================================

CURRICULUM_ENABLED: bool = True

# Phase → max spawn radius [m] from goal
CURRICULUM_RADIUS_MAP: Dict[int, float] = {
    1: 50,
    2: 150,
    3: 300,
    4: 537,
}

# Within a phase, distance distribution weights
NEAR_RANGE_M:   Tuple[float, float] = (5.0,   30.0)
MID_RANGE_M:    Tuple[float, float] = (30.0,  100.0)
FAR_RANGE_M:    Tuple[float, float] = (100.0, 200.0)

NEAR_WEIGHT: float = 0.70
MID_WEIGHT:  float = 0.20
FAR_WEIGHT:  float = 0.10

# Phase advancement: require this fraction of recent episodes to be successes
CURRICULUM_SUCCESS_THRESHOLD: float = 0.70
CURRICULUM_WINDOW: int               = 100   # rolling window size


# ============================================================
# VecNormalize
# ============================================================

VEC_NORM_CLIP_OBS:    float = 10.0
VEC_NORM_OBS:         bool  = True
VEC_NORM_REWARD:      bool  = False   # do not normalise reward (curriculum scaling)


# ============================================================
# Convenience dataclass (optional — use module constants directly)
# ============================================================

@dataclass
class IsaacTrainConfig:
    """Typed snapshot of all training parameters above."""

    # env
    num_envs: int                    = NUM_ENVS
    action_vx_max: float             = ACTION_VX_MAX
    action_vy_max: float             = ACTION_VY_MAX
    episode_length_s: float          = EPISODE_LENGTH_S
    goal_pos: Tuple[float, float, float] = GOAL_POS
    goal_reached_radius: float       = GOAL_REACHED_RADIUS_M

    # reward
    progress_weight: float           = REWARD_GOAL_PROGRESS_WEIGHT
    backward_weight: float           = REWARD_GOAL_BACKWARD_WEIGHT
    goal_bonus: float                = REWARD_GOAL_REACHED_BONUS
    speed_bonus: float               = REWARD_SPEED_BONUS
    speed_bonus_radius: float        = REWARD_SPEED_BONUS_RADIUS_M
    vx_bonus_weight: float           = REWARD_VX_BONUS_WEIGHT
    cross_track_weight: float        = REWARD_CROSS_TRACK_WEIGHT
    cross_track_tolerance: float     = CROSS_TRACK_TOLERANCE_M
    collision_penalty: float         = REWARD_COLLISION_PENALTY
    near_obstacle_threshold: float   = REWARD_NEAR_OBSTACLE_THRESHOLD_M
    near_obstacle_penalty: float     = REWARD_NEAR_OBSTACLE_PENALTY
    smooth_vx_weight: float          = REWARD_SMOOTH_VX_WEIGHT
    smooth_vy_weight: float          = REWARD_SMOOTH_VY_WEIGHT
    action_mag_weight: float         = REWARD_ACTION_MAG_WEIGHT

    # PPO
    learning_rate: float             = PPO_LEARNING_RATE
    n_steps: int                     = PPO_N_STEPS
    batch_size: int                  = PPO_BATCH_SIZE
    n_epochs: int                    = PPO_N_EPOCHS
    gamma: float                     = PPO_GAMMA
    gae_lambda: float                = PPO_GAE_LAMBDA
    clip_range: float                = PPO_CLIP_RANGE
    ent_coef: float                  = PPO_ENT_COEF
    vf_coef: float                   = PPO_VF_COEF
    max_grad_norm: float             = PPO_MAX_GRAD_NORM
    target_kl: float                 = PPO_TARGET_KL
    policy_net_arch: dict            = field(default_factory=lambda: PPO_POLICY_NET_ARCH.copy())
    device: str                      = PPO_DEVICE

    # schedule
    total_timesteps: int             = TOTAL_TIMESTEPS
    save_freq: int                   = SAVE_FREQ
    log_interval: int                = LOG_INTERVAL
    checkpoint_dir: str              = CHECKPOINT_DIR
    tensorboard_log_dir: str         = TENSORBOARD_LOG_DIR
    vec_normalize_path: str          = VEC_NORMALIZE_PATH

    # curriculum
    curriculum_enabled: bool         = CURRICULUM_ENABLED
    curriculum_radius_map: Dict[int, float] = field(
        default_factory=lambda: dict(CURRICULUM_RADIUS_MAP))
    curriculum_success_threshold: float = CURRICULUM_SUCCESS_THRESHOLD
    curriculum_window: int           = CURRICULUM_WINDOW
