"""
Episode termination conditions.
"""

import numpy as np


# [PARAM] termination thresholds
GOAL_RADIUS = 2.0       # m — success if within this distance of goal
COLLISION_CONTACT = True
ALT_MIN = 1.0           # m — minimum safe altitude
ALT_MAX = 20.0          # m — maximum safe altitude


def is_goal_reached(drone_pos: np.ndarray, p_goal: np.ndarray) -> bool:
    dist = np.linalg.norm(drone_pos - p_goal)
    return bool(dist < GOAL_RADIUS)


def is_collision(contact_detected: bool) -> bool:
    return contact_detected


def is_altitude_out(drone_z: float) -> bool:
    return bool(drone_z < ALT_MIN or drone_z > ALT_MAX)
