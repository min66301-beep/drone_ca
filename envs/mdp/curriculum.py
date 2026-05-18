"""
Curriculum learning for DroneCa.

Phase progression:
  Phase 0 — spawn 50m from goal,  0 obstacles  (learn basic navigation)
  Phase 1 — spawn 150m,           1 obstacle   (learn to avoid single obstacle)
  Phase 2 — spawn 300m,           2 obstacles  (multi-obstacle avoidance)
  Phase 3 — spawn 500m,           3 obstacles  (full task)

Advancement: 70% success rate over last 20 episodes (Phase 0 → 1 = 70%; 1→2,2→3 = 60%)
"""

from __future__ import annotations

import torch
import numpy as np
import random
from dataclasses import dataclass
from typing import List


# ── Phase definitions ─────────────────────────────────────────────────────────

@dataclass
class CurriculumPhase:
    spawn_range: float          # max distance from goal for drone spawn [m]
    obstacle_count: int         # active obstacles per episode
    success_threshold: float    # success rate to advance [0, 1]


CURRICULUM_PHASES: List[CurriculumPhase] = [
    CurriculumPhase(spawn_range=15,  obstacle_count=0, success_threshold=0.70),
    CurriculumPhase(spawn_range=35,  obstacle_count=2, success_threshold=0.60),
    CurriculumPhase(spawn_range=60,  obstacle_count=4, success_threshold=0.60),
    CurriculumPhase(spawn_range=90,  obstacle_count=5, success_threshold=0.60),
]


# ── GPU-integrated curriculum manager ────────────────────────────────────────

class CurriculumManager:
    """
    Tracks per-env episode outcomes and advances curriculum phases.

    Designed to be embedded inside DirectRLEnv.  All tensors live on GPU.
    Call `record_done(env_ids, success_mask)` every time episodes terminate,
    then call `phase` / `current` to read the current phase state.
    """

    def __init__(
        self,
        num_envs: int,
        device: str,
        phases: List[CurriculumPhase] = CURRICULUM_PHASES,
        window: int = 100,          # rolling window for success rate
        min_episodes: int = 20,     # episodes before first evaluation
    ):
        self._phases     = phases
        self._phase_idx  = 0
        self._device     = device
        self._window     = window
        self._min_ep     = min_episodes

        # Ring buffer: [window] bool outcomes (CPU — small enough)
        self._history: list[bool] = []

        # Per-env episode counter (GPU) — for logging
        self.episode_count = torch.zeros(num_envs, dtype=torch.long, device=device)

    # ── Public interface ──────────────────────────────────────────────────────

    @property
    def phase_idx(self) -> int:
        return self._phase_idx

    @property
    def current(self) -> CurriculumPhase:
        return self._phases[self._phase_idx]

    @property
    def spawn_range(self) -> float:
        return self.current.spawn_range

    @property
    def obstacle_count(self) -> int:
        return self.current.obstacle_count

    def record_done(self, env_ids: torch.Tensor, success_mask: torch.Tensor) -> bool:
        """
        Register episode outcomes for terminated envs.

        Args:
            env_ids:      (K,) env indices that terminated this step
            success_mask: (K,) bool — True = goal reached, False = crash/timeout

        Returns:
            True if curriculum just advanced to a new phase.
        """
        self.episode_count[env_ids] += 1

        for ok in success_mask.tolist():
            self._history.append(bool(ok))
            if len(self._history) > self._window:
                self._history.pop(0)

        return self._maybe_advance()

    def success_rate(self) -> float:
        if not self._history:
            return 0.0
        tail = self._history[-self._window:]
        return sum(tail) / len(tail)

    def info(self) -> dict:
        return {
            "curriculum_phase":   self._phase_idx,
            "curriculum_sr":      round(self.success_rate(), 3),
            "curriculum_episodes": int(self.episode_count.sum().item()),
        }

    # ── Internal ──────────────────────────────────────────────────────────────

    def _maybe_advance(self) -> bool:
        if self._phase_idx >= len(self._phases) - 1:
            return False
        if len(self._history) < self._min_ep:
            return False

        threshold = self._phases[self._phase_idx].success_threshold
        if self.success_rate() >= threshold:
            self._phase_idx += 1
            nxt = self._phases[self._phase_idx]
            print(
                f"[Curriculum] ▶ Phase {self._phase_idx}: "
                f"spawn_range={nxt.spawn_range}m  obstacles={nxt.obstacle_count}  "
                f"(threshold={nxt.success_threshold})"
            )
            return True
        return False


# ── Obstacle placement helpers (CPU, used at reset time) ─────────────────────

# [PARAM] obstacle geometry
OBSTACLE_LATERAL_RANGE  = 15.0   # m — ±lateral spread from path centreline
OBSTACLE_ON_PATH_RATIO  = 0.7    # fraction placed directly on the path
OBSTACLE_RADIUS_DEFAULT = 2.0    # m — radius for collision checks


def spawn_obstacles(
    p_start: np.ndarray,
    p_goal: np.ndarray,
    phase: CurriculumPhase,
    rng: random.Random | None = None,
) -> List[dict]:
    """
    CPU helper — returns list of {"pos": np.ndarray(3,), "radius": float}.
    Used only in non-GPU test scripts; the GPU env handles placement via
    batched torch ops in _reset_idx.
    """
    if rng is None:
        rng = random

    path_vec = p_goal[:2] - p_start[:2]
    path_len = float(np.linalg.norm(path_vec))
    path_dir = path_vec / (path_len + 1e-8)
    perp     = np.array([-path_dir[1], path_dir[0]])

    obstacles = []
    for _ in range(phase.obstacle_count):
        along   = rng.uniform(0.2, 0.8) * path_len
        lateral = (rng.uniform(-2.0, 2.0)
                   if rng.random() < OBSTACLE_ON_PATH_RATIO
                   else rng.uniform(-OBSTACLE_LATERAL_RANGE, OBSTACLE_LATERAL_RANGE))
        pos_xy  = p_start[:2] + along * path_dir + lateral * perp
        pos_z   = float(p_start[2]) if len(p_start) > 2 else 5.0
        obstacles.append({"pos": np.array([pos_xy[0], pos_xy[1], pos_z]),
                          "radius": OBSTACLE_RADIUS_DEFAULT})
    return obstacles


def spawn_drone_start(
    p_goal: np.ndarray,
    p_start_full: np.ndarray,
    phase: CurriculumPhase,
    rng: random.Random | None = None,
) -> np.ndarray:
    """CPU helper — returns drone start position for one env."""
    if rng is None:
        rng = random

    path_vec = p_start_full - p_goal
    path_len = float(np.linalg.norm(path_vec))
    path_dir = path_vec / (path_len + 1e-8)

    dist   = rng.uniform(0.0, min(phase.spawn_range, path_len))
    pos_xy = p_goal[:2] + dist * path_dir[:2]
    pos_z  = float(p_goal[2]) if len(p_goal) > 2 else 5.0
    return np.array([pos_xy[0], pos_xy[1], pos_z])
