"""
Reward functions for DroneCa environment.

R_total = R_goal + R_collision + R_altitude + R_cte + R_forward + R_heading
"""

import math
import numpy as np


# [PARAM] reward scales — tune based on training results
LAMBDA_CTE = 0.5    # CTE penalty strength
ALPHA_FWD = 0.3     # forward velocity reward strength
BETA_HEADING = 0.1  # heading alignment reward strength

# [PARAM] terminal rewards
R_GOAL = 5.0
R_COLLISION = -10.0
R_ALTITUDE_VIOLATION = -5.0


def reward_goal() -> float:
    return R_GOAL


def reward_collision() -> float:
    return R_COLLISION


def reward_altitude_violation() -> float:
    return R_ALTITUDE_VIOLATION


def reward_cte(cte_normalized: float) -> float:
    """Continuous penalty proportional to cross-track error (already normalized)."""
    return -LAMBDA_CTE * cte_normalized


def reward_forward(velocity: np.ndarray, path_dir: np.ndarray) -> float:
    """Reward for moving along the path direction (2-D XY projection)."""
    return float(ALPHA_FWD * np.dot(velocity[:2], path_dir[:2]))


def reward_heading(heading_error: float) -> float:
    """Reward for aligning yaw with path direction."""
    return BETA_HEADING * math.cos(heading_error)


def compute_step_reward(
    cte_norm: float,
    velocity: np.ndarray,
    path_dir: np.ndarray,
    heading_err: float,
) -> float:
    """Per-step reward (non-terminal)."""
    return (
        reward_cte(cte_norm)
        + reward_forward(velocity, path_dir)
        + reward_heading(heading_err)
    )
