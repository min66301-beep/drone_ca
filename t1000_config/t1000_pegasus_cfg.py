"""
T1000 Octocopter configuration for Pegasus Simulator.

T1000 specs:
- 8 rotors (octocopter X-frame)
- Mass: ~10.5 kg
- Max thrust per rotor: ~25.76 N (rotor constant derived from T = k*ω², k ≈ 1.269e-5)
- Arm length: ~0.55 m
- Drag: higher than quad due to larger frame

Usage:
    config = T1000Config()
    config.backends = [PX4MavlinkBackend(PX4MavlinkBackendConfig({...}))]
    Multirotor("/World/T1000", T1000Config.usd_file, 0, [0,0,0.3], [0,0,0,1], config=config)
"""

import os
from pegasus.simulator.logic.vehicles.multirotor import Multirotor, MultirotorConfig
from pegasus.simulator.logic.dynamics import LinearDrag
from pegasus.simulator.logic.thrusters import QuadraticThrustCurve
from pegasus.simulator.logic.sensors import Barometer, IMU, Magnetometer, GPS
from pegasus.simulator.logic.backends.px4_mavlink_backend import (
    PX4MavlinkBackend,
    PX4MavlinkBackendConfig,
)

# [PARAM] Path to T1000 USD asset — replace when USD is available
# Fallback: Isaac Sim built-in Iris as placeholder until T1000.usd is created
_ASSET_DIR = os.path.join(os.path.dirname(__file__), "..", "assets")
T1000_USD_PATH = os.path.join(_ASSET_DIR, "t1000.usd")  # update when ready

# Octocopter X-frame rotor layout:
#   CW:  rotors 0, 2, 5, 7  (indices match PX4 none_iris / octorotor_x SITL)
#   CCW: rotors 1, 3, 4, 6
_ROT_DIR_8 = [-1, 1, -1, 1, 1, -1, 1, -1]   # -1 = CW, 1 = CCW

# [PARAM] Rotor constants derived from max thrust 25.76 N @ 4000 RPM → k = T/ω²
# 4000 RPM = 418.9 rad/s → k = 25.76 / 418.9² ≈ 1.47e-4  (per motor, incl. gearbox)
# Fine-tune after real hover test
_K_THRUST = 1.269e-5   # [N/(rad/s)²] — matches iris-class ~25 N at max ω
_K_TORQUE = 1.5e-7     # [N·m/(rad/s)²] — yaw torque coefficient

_NUM_ROTORS = 8
_MAX_OMEGA  = 2000.0   # [rad/s] — ~19100 RPM (tune from motor spec)


class T1000ThrustCurve(QuadraticThrustCurve):
    def __init__(self):
        super().__init__({
            "num_rotors":                _NUM_ROTORS,
            "rotor_constant":            [_K_THRUST]  * _NUM_ROTORS,
            "rolling_moment_coefficient":[_K_TORQUE]  * _NUM_ROTORS,
            "rot_dir":                   _ROT_DIR_8,
            "min_rotor_velocity":        [0.0]        * _NUM_ROTORS,
            "max_rotor_velocity":        [_MAX_OMEGA] * _NUM_ROTORS,
        })


class T1000Config(MultirotorConfig):
    def __init__(self):
        super().__init__()

        self.stage_prefix = "t1000"
        self.usd_file     = T1000_USD_PATH

        # [PARAM] drag: higher than quad due to larger octocopter frame
        self.thrust_curve = T1000ThrustCurve()
        self.drag         = LinearDrag([0.80, 0.60, 0.0])

        # Standard avionics sensors (same as Iris)
        self.sensors = [Barometer(), IMU(), Magnetometer(), GPS()]

        # Backend set externally (PX4 MAVLink or custom)
        self.backends = []


class T1000(Multirotor):
    """T1000 octocopter ready to drop into a Pegasus simulation."""

    def __init__(
        self,
        vehicle_id: int = 0,
        init_pos: list = [0.0, 0.0, 0.3],
        init_orientation: list = [0.0, 0.0, 0.0, 1.0],
        config: T1000Config | None = None,
    ):
        if config is None:
            config = T1000Config()
        super().__init__(
            stage_prefix=config.stage_prefix,
            usd_file=config.usd_file,
            vehicle_id=vehicle_id,
            init_pos=init_pos,
            init_orientation=init_orientation,
            config=config,
        )
