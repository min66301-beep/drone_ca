"""
Pegasus + PX4 SITL single-vehicle connection test.

Spawns T1000 (or Iris placeholder) in Isaac Sim, connects to a running
PX4 SITL process via MAVLink, and lets PX4 arm + hover.

Prerequisites:
    # Terminal 1 — start PX4 SITL:
    cd ~/PX4-Autopilot && make px4_sitl none_iris

    # Terminal 2 — run this script:
    isaac_run scripts/pegasus_px4_test.py

Controls (after armed in QGC / MAVProxy):
    - PX4 takes full control via MAVLink
    - Camera: Isaac Sim viewport navigation
"""

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import carb
from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": False, "width": 1280, "height": 720})

import omni.timeline
from omni.isaac.core.world import World
from scipy.spatial.transform import Rotation

from pegasus.simulator.params import ROBOTS, SIMULATION_ENVIRONMENTS
from pegasus.simulator.logic.vehicles.multirotor import Multirotor, MultirotorConfig
from pegasus.simulator.logic.backends.px4_mavlink_backend import (
    PX4MavlinkBackend,
    PX4MavlinkBackendConfig,
)
from pegasus.simulator.logic.interface.pegasus_interface import PegasusInterface
from pegasus.simulator.logic.dynamics import LinearDrag
from pegasus.simulator.logic.thrusters import QuadraticThrustCurve
from pegasus.simulator.logic.sensors import Barometer, IMU, Magnetometer, GPS

# ── T1000 USD check ────────────────────────────────────────────────────────────
_ASSET_DIR = os.path.join(os.path.dirname(__file__), "..", "assets")
T1000_USD  = os.path.join(_ASSET_DIR, "t1000.usd")
_USE_T1000 = os.path.isfile(T1000_USD)

if _USE_T1000:
    print(f"[pegasus_px4_test] Using T1000 USD: {T1000_USD}")
    _DRONE_USD = T1000_USD
    _NUM_ROTORS = 8
    _ROT_DIR = [-1, 1, -1, 1, 1, -1, 1, -1]
    _K_THRUST = [1.269e-5] * 8
    _K_TORQUE = [1.5e-7]   * 8
    _MAX_OMEGA = [2000.0]  * 8
    _MIN_OMEGA = [0.0]     * 8
    _DRAG = [0.80, 0.60, 0.0]
else:
    print("[pegasus_px4_test] T1000 USD not found — using Iris placeholder")
    _DRONE_USD  = ROBOTS["Iris"]
    _NUM_ROTORS = 4
    _ROT_DIR = [-1, -1, 1, 1]
    _K_THRUST = [8.54858e-6] * 4
    _K_TORQUE = [1e-6]       * 4
    _MAX_OMEGA = [1100.0]    * 4
    _MIN_OMEGA = [0.0]       * 4
    _DRAG = [0.50, 0.30, 0.0]

# ── PX4 MAVLink config ────────────────────────────────────────────────────────
# px4_autolaunch=False because PX4 is already running in terminal 1
_PX4_CFG = PX4MavlinkBackendConfig({
    "vehicle_id":        0,
    "connection_type":   "tcpin",
    "connection_ip":     "localhost",
    "connection_baseport": 4560,
    "px4_autolaunch":    False,     # PX4 already running
    "enable_lockstep":   True,
    "num_rotors":        _NUM_ROTORS,
    "update_rate":       250.0,
    "input_scaling":     [1000.0] * _NUM_ROTORS,
    "zero_position_armed": [100.0] * _NUM_ROTORS,
})


class T1000App:
    def __init__(self):
        self.timeline = omni.timeline.get_timeline_interface()
        self.pg       = PegasusInterface()
        self.pg._world = World(**self.pg._world_settings)
        self.world    = self.pg.world

        # Load a simple gridroom environment
        self.pg.load_environment(SIMULATION_ENVIRONMENTS["Curved Gridroom"])

        # Build vehicle config
        cfg = MultirotorConfig()
        cfg.stage_prefix = "t1000" if _USE_T1000 else "iris_placeholder"
        cfg.usd_file     = _DRONE_USD
        cfg.thrust_curve = QuadraticThrustCurve({
            "num_rotors":                 _NUM_ROTORS,
            "rotor_constant":             _K_THRUST,
            "rolling_moment_coefficient": _K_TORQUE,
            "rot_dir":                    _ROT_DIR,
            "min_rotor_velocity":         _MIN_OMEGA,
            "max_rotor_velocity":         _MAX_OMEGA,
        })
        cfg.drag     = LinearDrag(_DRAG)
        cfg.sensors  = [Barometer(), IMU(), Magnetometer(), GPS()]
        cfg.backends = [PX4MavlinkBackend(_PX4_CFG)]

        Multirotor(
            cfg.stage_prefix,
            cfg.usd_file,
            0,
            [0.0, 0.0, 0.3],
            Rotation.from_euler("XYZ", [0, 0, 0], degrees=True).as_quat(),
            config=cfg,
        )

        self.world.reset()
        self._step = 0

    def run(self):
        self.timeline.play()
        print("[pegasus_px4_test] Sim running — arm drone in QGC/MAVProxy to test")
        print("  MAVProxy: mavproxy.py --master=udp:localhost:14550")
        print("  QGC: connect to UDP 14550")

        while simulation_app.is_running():
            self.world.step(render=True)
            self._step += 1
            if self._step % 500 == 0:
                print(f"[pegasus_px4_test] step={self._step}")

        carb.log_warn("pegasus_px4_test closing")
        self.timeline.stop()
        simulation_app.close()


def main():
    app = T1000App()
    app.run()


if __name__ == "__main__":
    main()
