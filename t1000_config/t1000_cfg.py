"""
TAROT T1000 Octocopter Configuration for Isaac Lab.

Physical specs:
    - Mass: 10.5 kg
    - Arm length: 0.395 m (center to motor)
    - Rotors: 8 (flat octocopter, 8 arms at 45° intervals)
    - Max rotor RPS: 148 rev/s
    - Prop radius: 0.2032 m (8-inch prop)
"""

import math

import isaaclab.sim as sim_utils
from isaaclab_contrib.actuators import ThrusterCfg
from isaaclab_contrib.assets.multirotor import MultirotorCfg

# ================================================================
# T1000 Physical Constants
# ================================================================
MASS_KG = 10.5
ARM_LENGTH_M = 0.395          # center to motor [m]
PROP_RADIUS_M = 0.2032        # 8-inch prop [m]
ROTOR_MAX_RPS = 148.0
NUM_ROTORS = 8
GRAVITY = 9.81

# Per-rotor thrust at hover and max
HOVER_THRUST_EACH = (MASS_KG * GRAVITY) / NUM_ROTORS   # ~12.88 N
MAX_THRUST_EACH   = HOVER_THRUST_EACH * 2.0             # ~25.76 N

# Hover RPS estimate (linear approximation: ~55% of max)
HOVER_RPS = ROTOR_MAX_RPS * 0.55   # ~81.4 RPS

# Thrust coefficient: F = k_f * rps^2  →  k_f = F_hover / rps_hover^2
K_F = HOVER_THRUST_EACH / (HOVER_RPS ** 2)   # ≈ 1.95e-3 N/rps^2

# Drag-to-thrust ratio (yaw torque per unit thrust)
KQ = 0.016

# ================================================================
# Rotor layout — flat octocopter, arms at 45° intervals (top view)
#
#        0° (front)
#   315°   |   45°
# 270° ---[X]--- 90°
#   225°   |   135°
#       180° (back)
#
# Rotor indices 0..7 correspond to angles 0, 45, 90, 135, 180, 225, 270, 315
# Spin directions alternate CCW / CW
# ================================================================

ROTOR_ANGLES_DEG = [0, 45, 90, 135, 180, 225, 270, 315]
ROTOR_ANGLES_RAD = [math.radians(a) for a in ROTOR_ANGLES_DEG]
ROTOR_DIRS       = [1, -1, 1, -1, 1, -1, 1, -1]   # 1=CCW, -1=CW
ROTOR_NAMES      = [f"rotor_{i}" for i in range(NUM_ROTORS)]

L = ARM_LENGTH_M

# ================================================================
# Control-allocation matrix  shape: (6, 8)
# Row order: [Fx, Fy, Fz, Tx, Ty, Tz]
#
# For rotor at position r = (L*cos(θ), L*sin(θ), 0) producing thrust Fz:
#   torque = r × F = (L*sin(θ)*Fz,  -L*cos(θ)*Fz,  0)
# Yaw torque from drag: Tz = -KQ * direction * thrust  (reaction is opposite spin)
# ================================================================

_sin = [math.sin(a) for a in ROTOR_ANGLES_RAD]
_cos = [math.cos(a) for a in ROTOR_ANGLES_RAD]

ALLOCATION_MATRIX = [
    [0.0] * NUM_ROTORS,                              # Fx (no lateral force)
    [0.0] * NUM_ROTORS,                              # Fy (no lateral force)
    [1.0] * NUM_ROTORS,                              # Fz (all rotors push up)
    [L * _sin[i] for i in range(NUM_ROTORS)],        # Tx (roll)
    [-L * _cos[i] for i in range(NUM_ROTORS)],       # Ty (pitch)
    [-KQ * ROTOR_DIRS[i] for i in range(NUM_ROTORS)],# Tz (yaw, reaction opposes spin)
]

# ================================================================
# T1000 MultirotorCfg
# ================================================================
_USD_PATH = "/home/caim/Inha_UE5/isaac_drone_ca/assets/t1000/t1000_articulation.usd"

TAROT_T1000_CFG = MultirotorCfg(
    prim_path="/World/envs/env_.*/T1000",
    spawn=sim_utils.UsdFileCfg(
        usd_path=_USD_PATH,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            max_linear_velocity=20.0,
            max_angular_velocity=180.0,
        ),
        mass_props=sim_utils.MassPropertiesCfg(mass=10.5),
        collision_props=sim_utils.CollisionPropertiesCfg(
            collision_enabled=True,
        ),
    ),
    init_state=MultirotorCfg.InitialStateCfg(
        pos=(0.0, 0.0, 1.0),
        rps={".*": HOVER_RPS},
    ),
    actuators={
        "thrusters": ThrusterCfg(
            thruster_names_expr=ROTOR_NAMES,
            thrust_range=(0.0, MAX_THRUST_EACH),
            thrust_const_range=(K_F * 0.95, K_F * 1.05),   # ±5% manufacturing spread
            tau_inc_range=(0.05, 0.05),                      # rise time constant [s]
            tau_dec_range=(0.10, 0.10),                      # fall time constant [s]
            torque_to_thrust_ratio=KQ,
        ),
    },
    allocation_matrix=ALLOCATION_MATRIX,
    rotor_directions=ROTOR_DIRS,
)
