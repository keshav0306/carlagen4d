"""Sensor buffer for driving carla_garage's DataAgent without the leaderboard evaluator: spawns the agent's
sensor suite on the ego, keeps the latest reading of each sensor and assembles the agent's input dict."""
import copy
import math

import carla
import numpy as np


class CollectBuffer:
    CAMERA_TYPES = ("sensor.camera.rgb", "sensor.camera.depth",
                    "sensor.camera.semantic_segmentation")

    def __init__(self, world, ego, sensor_specs):
        self.world = world
        self.ego = ego
        self.actors = {}
        self.latest = {}
        self.cam_ids = set()
        bl = world.get_blueprint_library()

        for spec in sensor_specs:
            stype = spec["type"]
            if stype in ("sensor.speedometer", "sensor.opendrive_map"):
                continue  # pseudo-sensors; hd_map pulled from client in _init

            bp = bl.find(stype)
            if stype in self.CAMERA_TYPES:
                bp.set_attribute("image_size_x", str(spec["width"]))
                bp.set_attribute("image_size_y", str(spec["height"]))
                bp.set_attribute("fov", str(spec["fov"]))
                self.cam_ids.add(spec["id"])
            elif stype == "sensor.lidar.ray_cast":
                bp.set_attribute("range", "85")
                bp.set_attribute("rotation_frequency",
                                 str(spec.get("rotation_frequency", 10)))
                bp.set_attribute("points_per_second",
                                 str(spec.get("points_per_second", 600000)))
                bp.set_attribute("channels", "64")
                bp.set_attribute("upper_fov", "10")
                bp.set_attribute("lower_fov", "-30")
                bp.set_attribute("dropoff_general_rate", "0.45")
                bp.set_attribute("dropoff_intensity_limit", "0.8")
                bp.set_attribute("dropoff_zero_intensity", "0.4")
            elif stype in ("sensor.other.gnss", "sensor.other.imu"):
                if "sensor_tick" in spec:
                    bp.set_attribute("sensor_tick", str(spec["sensor_tick"]))

            tf = carla.Transform(
                carla.Location(x=float(spec.get("x", 0.0)),
                               y=float(spec.get("y", 0.0)),
                               z=float(spec.get("z", 0.0))),
                carla.Rotation(roll=float(spec.get("roll", 0.0)),
                               pitch=float(spec.get("pitch", 0.0)),
                               yaw=float(spec.get("yaw", 0.0))),
            )
            sensor = world.spawn_actor(bp, tf, attach_to=ego)
            sid = spec["id"]
            sensor.listen(lambda data, _sid=sid: self._on(_sid, data))
            self.actors[sid] = sensor

    def _on(self, sid, data):
        if isinstance(data, carla.libcarla.Image):
            arr = copy.deepcopy(np.frombuffer(data.raw_data, dtype=np.uint8))
            self.latest[sid] = (data.frame, np.reshape(arr, (data.height, data.width, 4)))
        elif isinstance(data, carla.libcarla.LidarMeasurement):
            pts = copy.deepcopy(np.frombuffer(data.raw_data, dtype=np.float32))
            self.latest[sid] = (data.frame, np.reshape(pts, (int(pts.shape[0] / 4), 4)))
        elif isinstance(data, carla.libcarla.IMUMeasurement):
            arr = np.array([data.accelerometer.x, data.accelerometer.y,
                            data.accelerometer.z, data.gyroscope.x,
                            data.gyroscope.y, data.gyroscope.z,
                            data.compass], dtype=np.float64)
            self.latest[sid] = (data.frame, arr)
        elif isinstance(data, carla.libcarla.GnssMeasurement):
            self.latest[sid] = (data.frame, np.array(
                [data.latitude, data.longitude, data.altitude], dtype=np.float64))

    def _forward_speed(self):
        v = self.ego.get_velocity()
        t = self.ego.get_transform()
        pitch = math.radians(t.rotation.pitch)
        yaw = math.radians(t.rotation.yaw)
        ori = np.array([math.cos(pitch) * math.cos(yaw),
                        math.cos(pitch) * math.sin(yaw), math.sin(pitch)])
        return float(np.dot(np.array([v.x, v.y, v.z]), ori))

    def ready(self):
        need = {"imu", "lidar"} | self.cam_ids
        return need.issubset(set(self.latest.keys()))

    def build_input(self, frame):
        data = {sid: (f, d) for sid, (f, d) in self.latest.items()}
        data["speed"] = (frame, {"speed": self._forward_speed()})
        return data

    def destroy(self):
        for s in self.actors.values():
            try:
                s.stop(); s.destroy()
            except Exception:
                pass
        self.actors = {}
