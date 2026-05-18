"""
Observation functions for DroneCa environment.
Total observation shape: (444,)
  [0:432]  LiDAR voxel grid  — 72(H) × 6(V), normalized dist [0, 1]
  [432:435] drone_pos        — x, y, z relative to path start
  [435:438] drone_vel        — vx, vy, vz in path frame
  [438]     yaw              — current heading (rad)
  [439:441] goal_vec         — [dist_to_goal_norm, goal_angle]
  [441]     cte              — cross-track error, normalized
  [442]     progress         — path progress [0, 1]
  [443]     heading_err      — yaw - path_yaw (rad)
"""

import math
import numpy as np


# [PARAM] normalization constants
GOAL_DIST_MAX = 600.0   # m — max expected distance to goal
CTE_MAX = 10.0          # m — normalization ceiling for CTE


def compute_path_obs(
    drone_pos: np.ndarray,
    drone_yaw: float,
    p_start: np.ndarray,
    p_goal: np.ndarray,
) -> list:
    """
    Returns [cte_norm, progress, heading_err] for the straight-line path.
    drone_pos / p_start / p_goal: (3,) arrays (only XY used for 2-D path)
    """
    path_vec = p_goal[:2] - p_start[:2]
    path_len = np.linalg.norm(path_vec)
    path_dir = path_vec / (path_len + 1e-8)

    vec = drone_pos[:2] - p_start[:2]
    along = float(np.dot(vec, path_dir))
    foot = p_start[:2] + along * path_dir

    cte = np.linalg.norm(drone_pos[:2] - foot)
    cte_norm = min(cte / CTE_MAX, 1.0)

    progress = float(np.clip(along / (path_len + 1e-8), 0.0, 1.0))

    path_yaw = math.atan2(path_dir[1], path_dir[0])
    heading_err = drone_yaw - path_yaw
    # wrap to [-π, π]
    heading_err = (heading_err + math.pi) % (2 * math.pi) - math.pi

    return [cte_norm, progress, heading_err]


def get_full_observation(
    lidar_grid: np.ndarray,   # (432,)
    drone_pos: np.ndarray,    # (3,)
    drone_vel: np.ndarray,    # (3,)
    drone_yaw: float,
    goal_dist: float,
    goal_angle: float,
    path_obs: list,           # [cte_norm, progress, heading_err]
) -> np.ndarray:
    """Concatenates all observation components into (444,) array."""
    goal_dist_norm = min(goal_dist / GOAL_DIST_MAX, 1.0)
    goal_vec = np.array([goal_dist_norm, goal_angle], dtype=np.float32)

    return np.concatenate([
        lidar_grid.astype(np.float32),          # 432
        drone_pos.astype(np.float32),            # 3
        drone_vel.astype(np.float32),            # 3
        np.array([drone_yaw], dtype=np.float32), # 1
        goal_vec,                                # 2
        np.array(path_obs, dtype=np.float32),   # 3
    ])  # total: 444
