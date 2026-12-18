"""Common evaluation interface for driving agents on our generated CARLA 0.9.15 maps.

An agent adapter subclasses EvalAgent. The harness (eval_harness.py) owns the CARLA world, the scenario
replay, the route and the metrics; the adapter only turns sensor data into a control. Adapters run either
in-process (same Python env as the harness) or out-of-process through agent_server.py (any Python env that
has numpy; the agent's own heavy deps stay in its env). The API mirrors the CARLA leaderboard's
AutonomousAgent so leaderboard agents (LBC, TF++, InterFuser, Bench2Drive UniAD/VAD, ...) wrap thinly.

CONTRACT
--------
sensors() -> list of dicts, leaderboard format. Supported types:
    {'type': 'sensor.camera.rgb', 'id': str, 'x','y','z','roll','pitch','yaw': float, 'width','height': int, 'fov': float}
    {'type': 'sensor.lidar.ray_cast', 'id': str, 'x','y','z','roll','pitch','yaw': float,
        optional: 'range','rotation_frequency','channels','upper_fov','lower_fov','points_per_second', ...(any lidar attribute)}
    {'type': 'sensor.other.gnss', 'id': str, 'x','y','z': float}
    {'type': 'sensor.other.imu',  'id': str, 'x','y','z','roll','pitch','yaw': float}
    {'type': 'sensor.speedometer', 'id': str}
    Optional extra keys are passed to the blueprint as attributes when the blueprint has them.
    Coordinates: vehicle frame, metres/degrees, CARLA conventions (x forward, y right, z up).

set_route(route) with route = dict:
    'world': list of (x, y, z, yaw_deg, command)  dense (~1 m) route in CARLA world coordinates
    'gps':   list of (lat, lon, alt, command)      same points as the CARLA GNSS sensor would report them
                                                   (map.transform_to_geolocation of each point)
    'world_ds', 'gps_ds': the same, downsampled like the leaderboard (<= 50 m apart + every command change)
    'geo_reference': (lat0, lon0)                  the map's geo reference (our generated maps: (0, 0))
    command: CARLA RoadOption value (VOID -1, LEFT 1, RIGHT 2, STRAIGHT 3, LANEFOLLOW 4, CHANGELANELEFT 5, CHANGELANERIGHT 6)
    NOTE many agents hard-code the stock towns' geo reference (49 N, 8 E) when converting GPS to metres. On our
    maps (0, 0) that distorts distances; such adapters should use the 'world' route and the ego position from
    data['_ego'] (see below) or convert GPS with the map's own reference.

run_step(data, timestamp) -> dict(steer=float[-1,1], throttle=float[0,1], brake=float[0,1])
    data: dict id -> (frame:int, payload) exactly like leaderboard input_data:
        camera  payload: np.uint8  (H, W, 4) BGRA  (as CARLA delivers it)
        lidar   payload: np.float32 (N, 4)  x, y, z, intensity in the sensor frame (CARLA 0.9.15 convention)
        gnss    payload: np.float64 (3,) lat, lon, alt
        imu     payload: np.float64 (7,) accel xyz, gyro xyz, compass (rad, 0 = north, clockwise)
        speedometer payload: {'speed': forward speed m/s}
    plus data['_ego'] = (frame, {'x','y','z','yaw','pitch','roll','speed'}) : the ego's true pose. Sensor-only
    agents should not use it for perception; it exists so adapters can bypass GPS-reference problems
    (position/heading only) and so privileged agents (e.g. Roach, PlanT) can be served.
    Privileged in-process agents may also read self.carla (world, ego actor, replay) set by the harness.

destroy(): free resources.

EXTRA (optional)
    self.debug: dict  -> saved per step by the harness into debug.jsonl when --save-debug is on
    self.render(): np.uint8 RGB image of the agent's own view -> saved every --save-view ticks
"""
from typing import Any, Dict, List


class EvalAgent:
    name = 'base'
    in_process_only = False           # True for agents that need live CARLA handles (e.g. Roach's BEV)

    def setup(self, cfg: Dict[str, Any]) -> None:
        pass

    def sensors(self) -> List[Dict[str, Any]]:
        raise NotImplementedError

    def set_route(self, route: Dict[str, Any]) -> None:
        pass

    def run_step(self, data: Dict[str, Any], timestamp: float) -> Dict[str, float]:
        raise NotImplementedError

    def destroy(self) -> None:
        pass
