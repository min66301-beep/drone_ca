"""
DroneCaEnv — T1000 Octocopter Collision Avoidance, Isaac Lab DirectRLEnv.

Phase 3 implementation: full Isaac Sim physics + GPU-vectorized LiDAR.

Action  : (4,) [VX, VY, Yaw, Thrust]  normalized [-1, 1]
Obs     : (444,) = 432 LiDAR voxel + 3 pos + 3 vel + 1 yaw
                   + 1 goal_dist + 1 goal_ang + 1 cte + 1 progress + 1 heading_err

Controller pipeline:
  4-dim action → velocity + yaw-rate commands
               → outer-loop velocity PD → desired roll/pitch
               → inner-loop attitude PD → body moments [Mx, My, Mz]
  collective thrust T = m*(g + vz_des) / cos(φ)cos(θ)
  wrench_b = [0, 0, T, Mx, My, Mz] → rotated to world frame → applied to root body
"""

from __future__ import annotations

import math
from dataclasses import field

import torch

import isaaclab.sim as sim_utils
import isaaclab.utils.math as math_utils
from isaaclab.assets import RigidObject, RigidObjectCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import RayCaster, RayCasterCfg, MultiMeshRayCaster, MultiMeshRayCasterCfg, patterns
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass

# ── T1000 USD path — set to actual file when available ───────────────────────
import os as _os
_ASSET_DIR   = _os.path.join(_os.path.dirname(__file__), "..", "assets")
T1000_USD    = _os.path.join(_ASSET_DIR, "t1000.usd")
_HAS_T1000   = _os.path.isfile(T1000_USD)

from . import drone_ca_env_cfg as C
from .mdp.lidar_processor import H_BINS, V_LAYERS, V_BOUNDARIES, MAX_RANGE, MIN_RANGE
from .mdp.curriculum import CURRICULUM_PHASES, CurriculumManager

# ── Physical constants ────────────────────────────────────────────────────────
_MASS_KG       = 10.5
_GRAVITY       = 9.81
_MAX_THRUST    = 8 * 25.76   # 8 rotors × 25.76 N each
_MAX_OBSTACLES = 3           # obstacle slots per env
_LIDAR_BINS    = H_BINS * V_LAYERS   # 432
_PARK_OFFSET_Y = 2000.0      # m — inactive obstacle parking offset


# ── Scene config ──────────────────────────────────────────────────────────────
@configclass
class DroneCaSceneCfg(InteractiveSceneCfg):
    pass


# ── Asset factory helpers (dataclass field defaults must be callables) ────────
def _drone_cfg() -> RigidObjectCfg:
    if _HAS_T1000:
        # T1000 USD loaded — real octocopter geometry
        spawn = sim_utils.UsdFileCfg(
            usd_path=T1000_USD,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                max_linear_velocity=50.0,
                max_angular_velocity=200.0,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=_MASS_KG),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
        )
    else:
        # Sphere placeholder until T1000.usd is created (run scripts/convert_obj_to_usd.py)
        spawn = sim_utils.SphereCfg(
            radius=0.55,   # ~arm radius so LiDAR clears the body
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                max_linear_velocity=50.0,
                max_angular_velocity=200.0,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=_MASS_KG),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.1, 0.3, 0.9)),
        )

    return RigidObjectCfg(
        prim_path="/World/envs/env_.*/Drone",
        spawn=spawn,
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, C.ALT_TARGET)),
    )


def _obstacle_cfg(idx: int) -> RigidObjectCfg:
    return RigidObjectCfg(
        prim_path=f"/World/envs/env_.*/Obstacle_{idx}",
        spawn=sim_utils.CuboidCfg(
            size=(4.0, 4.0, 10.0),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                kinematic_enabled=True,
                disable_gravity=True,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=1.0),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.85, 0.2, 0.1)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, _PARK_OFFSET_Y, 5.0)),
    )


def _lidar_cfg() -> MultiMeshRayCasterCfg:
    # Livox Mid-360 approximation: 72 H × 6 V = 432 rays, full 360°, -7° to +52°
    return MultiMeshRayCasterCfg(
        prim_path="/World/envs/env_.*/Drone",
        update_period=0.0,
        history_length=0,
        debug_vis=False,
        mesh_prim_paths=[
            "/World/GroundPlane/CollisionMesh",
            "/World/cube/Cube",
            "/World/cube_01/Cube",
            "/World/cube_02/Cube",
            "/World/cube_03/Cube",
            "/World/cube_04/Cube",
            "/World/cube_05/Cube",
        ],
        max_distance=C.LIDAR_MAX_RANGE,
        ray_alignment="base",
        pattern_cfg=patterns.LidarPatternCfg(
            channels=C.LIDAR_V_LAYERS,
            vertical_fov_range=(C.LIDAR_V_FOV_LOW, C.LIDAR_V_FOV_HIGH),
            horizontal_fov_range=(-180.0, 180.0),
            horizontal_res=360.0 / C.LIDAR_H_BINS,   # 5° → 72 columns
        ),
    )


# ── Environment config ────────────────────────────────────────────────────────
@configclass
class DroneCaEnvCfg(DirectRLEnvCfg):
    # ── Required DirectRLEnvCfg fields ──────────────────────────────────────
    decimation: int = C.DECIMATION                # 5 physics steps @ 10 ms = 50 ms control
    episode_length_s: float = C.EPISODE_LENGTH_S  # 60 s
    observation_space: int = C.OBS_DIM            # 444
    action_space: int = C.ACT_DIM                 # 4

    sim: SimulationCfg = SimulationCfg(dt=C.SIM_DT, render_interval=C.DECIMATION)
    scene: DroneCaSceneCfg = DroneCaSceneCfg(
        num_envs=C.NUM_ENVS,
        env_spacing=C.ENV_SPACING,
    )

    # ── Assets / sensors ────────────────────────────────────────────────────
    robot:      RigidObjectCfg = field(default_factory=_drone_cfg)
    obstacle_0: RigidObjectCfg = field(default_factory=lambda: _obstacle_cfg(0))
    obstacle_1: RigidObjectCfg = field(default_factory=lambda: _obstacle_cfg(1))
    obstacle_2: RigidObjectCfg = field(default_factory=lambda: _obstacle_cfg(2))
    lidar:      MultiMeshRayCasterCfg = field(default_factory=_lidar_cfg)

    # ── Controller gains ─────────────────────────────────────────────────────
    Kp_vel: float = 0.4    # velocity error → desired attitude angle  [rad/(m/s)]
    Kp_att: float = 12.0   # attitude proportional gain               [1/s²]
    Kd_att: float = 4.0    # attitude derivative gain                  [1/s]
    Kp_z:   float = 2.0    # altitude-hold proportional gain          [1/s]
    Kp_yaw: float = 3.0    # yaw-rate tracking proportional gain      [1/s]
    VZ_MAX: float = 2.0    # max vertical speed commanded by action[3] [m/s]


# ── Environment class ─────────────────────────────────────────────────────────

class DroneCaEnv(DirectRLEnv):
    """T1000 octocopter collision-avoidance env with 72×6 LiDAR and 4-dim action."""

    cfg: DroneCaEnvCfg

    def __init__(self, cfg: DroneCaEnvCfg, render_mode: str | None = None, **kwargs):
        # Must be initialized before super().__init__() because _setup_scene() is called inside it
        self._obstacle_objects: list[RigidObject] = []
        super().__init__(cfg, render_mode, **kwargs)

        # ── Path geometry (env-local frame) ──────────────────────────────────
        self._p_start = torch.tensor(C.PATH_START, dtype=torch.float32, device=self.device)
        self._p_goal  = torch.tensor(C.PATH_GOAL,  dtype=torch.float32, device=self.device)
        path_vec_xy   = self._p_goal[:2] - self._p_start[:2]
        self._path_len = float(torch.norm(path_vec_xy).item())
        path_dir_xy = path_vec_xy / self._path_len
        # Expand to (N, 2) for batched operations
        self._path_dir_xy = path_dir_xy.unsqueeze(0).expand(self.num_envs, -1).clone()

        # ── Vertical layer boundaries on device ──────────────────────────────
        self._v_bounds = torch.tensor(V_BOUNDARIES, dtype=torch.float32, device=self.device)

        # ── Curriculum state ─────────────────────────────────────────────────
        self._curriculum = CurriculumManager(self.num_envs, self.device)

        # ── Pre-allocated write buffers ───────────────────────────────────────
        self._wrench_b = torch.zeros(self.num_envs, 6, device=self.device)

    # ── Scene setup ───────────────────────────────────────────────────────────

    def _setup_scene(self):
        self.robot = RigidObject(self.cfg.robot)
        self.scene.rigid_objects["drone"] = self.robot

        for i, attr in enumerate(("obstacle_0", "obstacle_1", "obstacle_2")):
            obj = RigidObject(getattr(self.cfg, attr))
            self._obstacle_objects.append(obj)
            self.scene.rigid_objects[f"obstacle_{i}"] = obj

        self.lidar = MultiMeshRayCaster(self.cfg.lidar)
        self.scene.sensors["lidar"] = self.lidar

        _down_mesh_paths = [
            "/World/GroundPlane/CollisionMesh",
            "/World/cube/Cube",
            "/World/cube_01/Cube",
            "/World/cube_02/Cube",
            "/World/cube_03/Cube",
            "/World/cube_04/Cube",
            "/World/cube_05/Cube",
        ]
        self._down_ray = RayCaster(
            cfg=RayCasterCfg(
                prim_path="/World/envs/env_.*/Drone",
                mesh_prim_paths=_down_mesh_paths,
                pattern_cfg=patterns.GridPatternCfg(
                    resolution=0.1, size=[0.1, 0.1]
                ),
                attach_yaw_only=True,
                max_distance=20.0,
            )
        )
        self.scene.sensors["down_ray"] = self._down_ray

        sim_utils.spawn_ground_plane("/World/ground_plane", cfg=sim_utils.GroundPlaneCfg())

        self.scene.clone_environments(copy_from_source=False)
        self.scene.filter_collisions(global_prim_paths=["/World/ground_plane"])

        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)

    # ── Physics step ──────────────────────────────────────────────────────────

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        """Decode 4-dim policy action → body-frame wrench; cache for _apply_action."""
        vx_cmd       = actions[:, 0] * C.VX_MAX          # body-forward velocity [m/s]
        vy_cmd       = actions[:, 1] * C.VY_MAX          # body-lateral velocity [m/s]
        yaw_rate_cmd = actions[:, 2] * C.YAW_MAX         # desired yaw rate [rad/s]
        vz_cmd       = actions[:, 3] * self.cfg.VZ_MAX   # vertical velocity correction [m/s]

        quat_w    = self.robot.data.root_quat_w
        lin_vel_b = self.robot.data.root_lin_vel_b
        ang_vel_b = self.robot.data.root_ang_vel_b
        pos_w     = self.robot.data.root_pos_w

        roll, pitch, _ = math_utils.euler_xyz_from_quat(quat_w)
        roll  = math_utils.wrap_to_pi(roll)
        pitch = math_utils.wrap_to_pi(pitch)

        # Terrain-following altitude control
        down_dist  = self._down_ray.data.ray_hits_w[:, 0, 2]   # terrain Z at drone position
        terrain_z  = pos_w[:, 2] - down_dist                    # terrain height
        target_z   = terrain_z + C.ALT_TARGET                   # target = terrain + 2m
        z_err      = target_z - pos_w[:, 2]
        vz_des     = self.cfg.Kp_z * z_err + vz_cmd

        # Outer loop: velocity error → desired body attitude
        pitch_des = torch.clamp(self.cfg.Kp_vel * (vx_cmd - lin_vel_b[:, 0]), -0.35, 0.35)
        roll_des  = torch.clamp(-self.cfg.Kp_vel * (vy_cmd - lin_vel_b[:, 1]), -0.35, 0.35)

        # Inner loop: attitude PD → body moments
        p, q, r = ang_vel_b[:, 0], ang_vel_b[:, 1], ang_vel_b[:, 2]
        Mx = self.cfg.Kp_att * (roll_des  - roll)  - self.cfg.Kd_att * p
        My = self.cfg.Kp_att * (pitch_des - pitch) - self.cfg.Kd_att * q
        Mz = self.cfg.Kp_yaw * (yaw_rate_cmd - r)

        cos_rp = (torch.cos(roll) * torch.cos(pitch)).clamp(min=0.1)
        T      = (_MASS_KG * (_GRAVITY + vz_des) / cos_rp).clamp(0.0, _MAX_THRUST)

        self._wrench_b[:, :] = 0.0
        self._wrench_b[:, 2] = T
        self._wrench_b[:, 3] = Mx
        self._wrench_b[:, 4] = My
        self._wrench_b[:, 5] = Mz

    def _apply_action(self) -> None:
        quat_w    = self.robot.data.root_quat_w
        forces_w  = math_utils.quat_apply(quat_w, self._wrench_b[:, :3])
        torques_w = math_utils.quat_apply(quat_w, self._wrench_b[:, 3:])
        self.robot.set_external_force_and_torque(
            forces=forces_w.unsqueeze(1),
            torques=torques_w.unsqueeze(1),
            body_ids=[0],
        )

    # ── Observations ──────────────────────────────────────────────────────────

    def _get_observations(self) -> dict:
        pos_w     = self.robot.data.root_pos_w
        quat_w    = self.robot.data.root_quat_w
        lin_vel_b = self.robot.data.root_lin_vel_b
        env_orig  = self.scene.env_origins
        pos_loc   = pos_w - env_orig

        # ── 432-dim LiDAR voxel grid ─────────────────────────────────────────
        lidar_obs = self._compute_lidar_voxel()  # (N, 432)

        # ── 3-dim position (env-local, normalized by path length) ─────────────
        pos_norm = (pos_loc / self._path_len).clamp(-1.0, 1.0)

        # ── 3-dim velocity (body frame, normalized) ───────────────────────────
        vel_norm = torch.stack([
            (lin_vel_b[:, 0] / C.VX_MAX).clamp(-1.0, 1.0),
            (lin_vel_b[:, 1] / C.VY_MAX).clamp(-1.0, 1.0),
            (lin_vel_b[:, 2] / self.cfg.VZ_MAX).clamp(-1.0, 1.0),
        ], dim=-1)

        # ── 1-dim yaw ────────────────────────────────────────────────────────
        _, _, yaw = math_utils.euler_xyz_from_quat(quat_w)
        yaw = math_utils.wrap_to_pi(yaw).unsqueeze(-1)

        # ── 2-dim goal vector in body frame ──────────────────────────────────
        goal_w    = self._p_goal.unsqueeze(0) + env_orig
        diff_w    = goal_w - pos_w
        goal_dist = torch.norm(diff_w, dim=-1, keepdim=True)
        goal_dist_norm = (goal_dist / self._path_len).clamp(0.0, 1.0)

        diff_b  = math_utils.quat_apply_inverse(quat_w, diff_w)
        goal_ang = torch.atan2(diff_b[:, 1], diff_b[:, 0]).unsqueeze(-1)

        # ── 3-dim path observation: CTE, progress, heading error ──────────────
        cte, progress = self._path_obs(pos_loc)
        cte_norm      = (cte / 10.0).clamp(-1.0, 1.0).unsqueeze(-1)
        progress_obs  = progress.clamp(0.0, 1.0).unsqueeze(-1)

        path_yaw     = torch.atan2(self._path_dir_xy[:, 1], self._path_dir_xy[:, 0])
        heading_err  = _wrap_to_pi(path_yaw - yaw.squeeze(-1)).unsqueeze(-1)
        heading_norm = (heading_err / math.pi).clamp(-1.0, 1.0)

        # Assemble 444-dim observation
        obs = torch.cat([
            lidar_obs,      # 432
            pos_norm,       # 3
            vel_norm,       # 3
            yaw,            # 1
            goal_dist_norm, # 1
            goal_ang,       # 1
            cte_norm,       # 1
            progress_obs,   # 1
            heading_norm,   # 1
        ], dim=-1)  # (N, 444)

        return {"policy": obs}

    # ── Rewards ───────────────────────────────────────────────────────────────

    def _get_rewards(self) -> torch.Tensor:
        pos_w    = self.robot.data.root_pos_w
        vel_b    = self.robot.data.root_lin_vel_b
        quat_w   = self.robot.data.root_quat_w
        env_orig = self.scene.env_origins
        pos_loc  = pos_w - env_orig

        cte, _ = self._path_obs(pos_loc)

        # CTE penalty — roadmap LAMBDA_CTE=0.5
        r_cte = -0.5 * (cte / 10.0).abs().clamp(0.0, 1.0)

        # Forward progress reward — roadmap ALPHA_FWD=0.3
        r_fwd = 0.3 * (vel_b[:, 0] / C.VX_MAX).clamp(-1.0, 1.0)

        # Heading alignment penalty — roadmap BETA_HEADING=0.1
        _, _, yaw = math_utils.euler_xyz_from_quat(quat_w)
        path_yaw = torch.atan2(self._path_dir_xy[:, 1], self._path_dir_xy[:, 0])
        heading_err = _wrap_to_pi(path_yaw - math_utils.wrap_to_pi(yaw))
        r_heading = -0.1 * (heading_err / math.pi).abs()

        # Goal bonus — roadmap R_GOAL=5.0
        goal_w    = self._p_goal.unsqueeze(0) + env_orig
        goal_dist = torch.norm(goal_w - pos_w, dim=-1)
        r_goal    = 5.0 * (goal_dist < 2.0).float()

        # Altitude violation penalty — roadmap R_ALTITUDE_VIOLATION=-5.0
        alt_bad = ((pos_w[:, 2] < C.ALT_MIN) | (pos_w[:, 2] > C.ALT_MAX)).float()
        r_alt   = -5.0 * alt_bad

        # Hard crash (ground / OOB) — roadmap R_COLLISION=-10.0
        r_crash = -10.0 * self._is_crashed(pos_w, pos_loc).float()

        return r_cte + r_fwd + r_heading + r_goal + r_alt + r_crash

    # ── Termination ───────────────────────────────────────────────────────────

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        pos_w    = self.robot.data.root_pos_w
        env_orig = self.scene.env_origins
        pos_loc  = pos_w - env_orig

        goal_w       = self._p_goal.unsqueeze(0) + env_orig
        goal_reached = torch.norm(goal_w - pos_w, dim=-1) < 2.0
        crashed      = self._is_crashed(pos_w, pos_loc)
        terminated   = goal_reached | crashed

        max_steps = math.ceil(C.EPISODE_LENGTH_S / (C.DECIMATION * C.SIM_DT))
        timed_out  = (self.episode_length_buf >= max_steps) & ~terminated

        return terminated, timed_out

    def _get_extras(self) -> dict:
        pos_w    = self.robot.data.root_pos_w
        env_orig = self.scene.env_origins
        pos_loc  = pos_w - env_orig
        goal_w   = self._p_goal.unsqueeze(0) + env_orig
        _, progress = self._path_obs(pos_loc)
        extras = {
            "goal_dist_mean": torch.norm(goal_w - pos_w, dim=-1).mean().item(),
            "progress_mean":  progress.mean().item(),
        }
        extras.update(self._curriculum.info())
        return extras

    # ── Reset ─────────────────────────────────────────────────────────────────

    def _reset_idx(self, env_ids: torch.Tensor) -> None:
        # Record outcomes before resetting (terminated envs)
        if self.episode_length_buf is not None and len(env_ids) > 0:
            goal_w    = self._p_goal.unsqueeze(0) + self.scene.env_origins[env_ids]
            goal_dist = torch.norm(goal_w - self.robot.data.root_pos_w[env_ids], dim=-1)
            success   = (goal_dist < 2.0)
            self._curriculum.record_done(env_ids, success)

        super()._reset_idx(env_ids)
        n        = len(env_ids)
        phase    = self._curriculum.current
        env_orig = self.scene.env_origins[env_ids]

        # ── Drone: random along path within curriculum spawn_range ────────────
        spawn_range = float(min(phase.spawn_range, self._path_len))
        t         = torch.rand(n, device=self.device) * spawn_range
        path_frac = 1.0 - t / self._path_len          # 1.0 = at start, 0.0 = at goal
        spawn_x   = self._p_start[0] + path_frac * self._path_len
        spawn_y   = (torch.rand(n, device=self.device) - 0.5) * 10.0  # ±5 m lateral
        spawn_z   = torch.full((n,), C.ALT_TARGET, device=self.device)
        spawn_world = torch.stack([spawn_x, spawn_y, spawn_z], dim=-1) + env_orig

        rand_yaw = (torch.rand(n, device=self.device) - 0.5) * 0.4
        cos_hy   = torch.cos(rand_yaw * 0.5)
        sin_hy   = torch.sin(rand_yaw * 0.5)

        root_state = self.robot.data.default_root_state[env_ids].clone()
        root_state[:, :3] = spawn_world
        root_state[:, 3] = cos_hy   # w
        root_state[:, 4] = 0.0      # x
        root_state[:, 5] = 0.0      # y
        root_state[:, 6] = sin_hy   # z
        root_state[:, 7:] = 0.0
        self.robot.write_root_state_to_sim(root_state, env_ids=env_ids)

        # ── Obstacles: randomize active slots, park inactive ones ─────────────
        num_active = min(phase.obstacle_count, _MAX_OBSTACLES)
        for slot, obs_obj in enumerate(self._obstacle_objects):
            obs_state = obs_obj.data.default_root_state[env_ids].clone()
            obs_state[:, 7:] = 0.0

            if slot < num_active:
                frac  = torch.rand(n, device=self.device)
                obs_x = self._p_start[0] + frac * spawn_range
                obs_y = (torch.rand(n, device=self.device) - 0.5) * 30.0
                obs_z = torch.full((n,), 5.0, device=self.device)
                obs_state[:, :3] = (
                    torch.stack([obs_x, obs_y, obs_z], dim=-1) + env_orig
                )
            else:
                park = torch.tensor([0.0, _PARK_OFFSET_Y, 5.0], device=self.device)
                obs_state[:, :3] = env_orig + park.unsqueeze(0)

            obs_obj.write_root_state_to_sim(obs_state, env_ids=env_ids)

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _compute_lidar_voxel(self) -> torch.Tensor:
        """Convert RayCaster hits to (N, 432) voxel grid via GPU scatter_reduce.

        Each bin holds the minimum normalized distance across all rays that
        fall in that azimuth × elevation cell. 1.0 = clear / no obstacle.
        """
        hits_w     = self.lidar.data.ray_hits_w    # (N, B, 3) world-frame
        sensor_pos = self.lidar.data.pos_w          # (N, 3)

        diff  = hits_w - sensor_pos.unsqueeze(1)   # (N, B, 3) sensor-relative
        x, y, z = diff[:, :, 0], diff[:, :, 1], diff[:, :, 2]
        dist_3d  = torch.norm(diff, dim=-1)         # (N, B)
        dist_h   = torch.sqrt(x ** 2 + y ** 2 + 1e-12)

        # Angles
        azimuth_deg   = torch.rad2deg(torch.atan2(y, x)) % 360.0
        elevation_deg = torch.rad2deg(torch.atan2(z, dist_h))

        # Horizontal bin [0, 72)
        h_idx = (azimuth_deg / (360.0 / H_BINS)).long() % H_BINS

        # Vertical bin [0, 6) — non-uniform boundaries
        v_idx = torch.full_like(h_idx, -1)
        for v in range(V_LAYERS):
            in_layer = (elevation_deg >= self._v_bounds[v]) & (elevation_deg < self._v_bounds[v + 1])
            v_idx    = torch.where(in_layer & (v_idx < 0), h_idx.new_full([], v), v_idx)

        # Valid rays: in sensor range and within a recognized vertical layer
        valid    = (dist_3d > MIN_RANGE) & (dist_3d < MAX_RANGE) & (v_idx >= 0)
        norm_dist = (dist_3d / MAX_RANGE).clamp(0.0, 1.0)

        # Flat voxel index per ray [0, 432)
        flat_local = (v_idx.clamp(min=0) * H_BINS + h_idx).clamp(0, _LIDAR_BINS - 1)

        # Global index across all envs (for flat scatter_reduce)
        N, B = dist_3d.shape
        env_offset = (
            torch.arange(N, device=self.device).unsqueeze(1).expand(N, B) * _LIDAR_BINS
        )
        global_idx = (env_offset + flat_local).view(-1)

        # Source: normalized dist for valid rays, 1.0 (clear) for invalid ones
        src = torch.where(valid, norm_dist, torch.ones_like(norm_dist)).view(-1)

        # Scatter amin into flat buffer initialized to 1.0 (all-clear)
        voxel_flat = torch.ones(N * _LIDAR_BINS, device=self.device)
        voxel_flat.scatter_reduce_(0, global_idx, src, reduce="amin", include_self=True)

        return voxel_flat.view(N, _LIDAR_BINS)

    def _path_obs(self, pos_loc: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Signed CTE [m] and normalized progress [0,1] for all envs."""
        sp   = pos_loc[:, :2] - self._p_start[:2].unsqueeze(0)  # (N, 2)
        sg   = self._path_dir_xy                                  # (N, 2) unit
        proj = (sp * sg).sum(dim=-1)                              # (N,) along-path
        cte  = sp[:, 0] * sg[:, 1] - sp[:, 1] * sg[:, 0]        # (N,) signed XTE
        return cte, (proj / self._path_len).clamp(0.0, 1.0)

    def _is_crashed(self, pos_w: torch.Tensor, pos_loc: torch.Tensor) -> torch.Tensor:
        ground_hit  = pos_w[:, 2] < 0.2
        ceiling_hit = pos_w[:, 2] > C.ALT_MAX
        oob_behind  = pos_loc[:, 0] < -50.0          # well behind path start
        oob_lateral = pos_loc[:, 1].abs() > 100.0    # far off-path
        return ground_hit | ceiling_hit | oob_behind | oob_lateral


def _wrap_to_pi(angle: torch.Tensor) -> torch.Tensor:
    return (angle + math.pi) % (2 * math.pi) - math.pi
