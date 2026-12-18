"""
bg_composite.py — put the episode's static background into TF++'s sensors at capture time.

  BackgroundCompositor(bg_dir)
    .set_weather(carla_weather)                     sun direction / strength / ambient for Blender
    .composite_cameras({cam_id: (bgra, depth_m, carla.Transform)})
        → {cam_id: bgra}   one EEVEE render per camera (persistent Blender process), merged with
                           CARLA's image by per-pixel depth (composite.py rules: seam fill, the
                           nearer surface wins), so CARLA vehicles/pedestrians still occlude buildings
    .composite_lidar(points_xyzi, sensor_transform, rng)
        → points           TF++'s 64-channel pattern raycast against the asset mesh (Open3D):
                           a CARLA return is replaced where an asset is nearer on the same ray, and
                           rays CARLA missed (open sky) gain the asset hit, with CARLA's dropoff
                           rate and atmospheric intensity falloff

Camera images are BGRA uint8 as delivered by CARLA callbacks; depth is metric metres (float32)
from the co-located depth camera; LiDAR points are CARLA sensor-frame (x fwd, y right, z up).
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Dict, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench_env as BE  # noqa: E402  (also puts the repo root on sys.path: composite.py lives there)

BLENDER = BE.BLENDER_BIN

# TF++ LiDAR (carla_garage config / leaderboard AgentWrapper): 64 channels, upper 10°, lower -30°,
# 600k points/s at 10 Hz, range 85 m, dropoff_general_rate 0.45, atmosphere attenuation 0.004
LIDAR_CHANNELS, LIDAR_UPPER, LIDAR_LOWER, LIDAR_RANGE = 64, 10.0, -30.0, 85.0
LIDAR_PPS, LIDAR_HZ, LIDAR_DROPOFF, LIDAR_ATTEN = 600000, 10.0, 0.45, 0.004


# CARLA's generated OpenDRIVE maps get an untextured, near-white road surface, where the hand-built
# towns TF++ was pretrained on have dark asphalt. Measured on one scanline, our lane paint sat only
# ~11/255 above the road against ~27 in Town03, so the markings were nearly invisible. Scaling the road
# pixels down is what makes the paint read, and it closes a real appearance gap at the same time.
# Tags are CARLA CityScapes ids read from the semantic camera's red channel: a generated road comes back
# as 0 (Unlabeled) because the mesh carries no road tag; 1/24 are included for hand-built maps.
ROAD_TAGS = (0, 1, 24)
ROAD_TONE = float(os.environ.get("TFPP_ROAD_TONE", "0.62"))


def darken_road(rgb: np.ndarray, sem_bgra: np.ndarray, tone: float = None) -> np.ndarray:
    """Scale road pixels toward asphalt. A uniform per-pixel scale, so channel order does not matter."""
    t = ROAD_TONE if tone is None else float(tone)
    if t >= 0.999 or sem_bgra is None:
        return rgb
    tags = sem_bgra[:, :, 2] if sem_bgra.ndim == 3 else sem_bgra
    if tags.shape[:2] != rgb.shape[:2]:
        return rgb
    mask = np.isin(tags, ROAD_TAGS)
    if not mask.any():
        return rgb
    out = rgb.copy()
    out[mask] = (out[mask].astype(np.float32) * t).clip(0, 255).astype(np.uint8)
    return out


def depth_bgra_to_m(bgra: np.ndarray) -> np.ndarray:
    b, g, r = bgra[:, :, 0].astype(np.float32), bgra[:, :, 1].astype(np.float32), bgra[:, :, 2].astype(np.float32)
    return (r + g * 256.0 + b * 65536.0) / 16777215.0 * 1000.0


def _transform_dict(tf) -> dict:
    return {"x": tf.location.x, "y": tf.location.y, "z": tf.location.z,
            "roll": tf.rotation.roll, "pitch": tf.rotation.pitch, "yaw": tf.rotation.yaw}


def _die_with_parent():
    """preexec_fn: Blender gets SIGKILL when this Python process dies (kill -9 / crash), instead of lingering
    with its GPU context and /dev/shm output."""
    import ctypes, signal
    ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGKILL)   # PR_SET_PDEATHSIG


class BackgroundCompositor:
    def __init__(self, bg_dir: str, gpu: int = 0, log_path: str = None):
        import open3d as o3d
        self.bg_dir = bg_dir
        self.cam_fov = {}
        self.render_scale = 1.0
        self.timing = {"render_s": 0.0, "composite_s": 0.0, "lidar_s": 0.0, "frames": 0, "sweeps": 0}
        mesh = np.load(os.path.join(bg_dir, "assets.npz"))
        tmesh = o3d.t.geometry.TriangleMesh()
        tmesh.vertex.positions = o3d.core.Tensor(mesh["v"])
        tmesh.triangle.indices = o3d.core.Tensor(mesh["f"])
        self._scene = o3d.t.geometry.RaycastingScene()
        self._scene.add_triangles(tmesh)
        self._o3d = o3d
        self.out_dir = tempfile.mkdtemp(prefix="tfpp_bg_", dir="/dev/shm" if os.path.isdir("/dev/shm") else None)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
        # EEVEE renders through EGL, which ignores CUDA_VISIBLE_DEVICES and always took GPU 0; the shim
        # hands Blender the EGL display of device `gpu` (egl_device_shim/egl_device_shim.c)
        shim = os.path.join(HERE, "egl_device_shim", "egl_device_shim.so")
        if os.path.isfile(shim):
            env["LD_PRELOAD"] = (shim + " " + env["LD_PRELOAD"]) if env.get("LD_PRELOAD") else shim
            env["EGL_DEVICE_INDEX"] = str(gpu)
        # Cryptomatte id -> CARLA semantic class, written by blender_setup_scene next to the .blend.
        # Absent for scenes built before the semantic fix, in which case labelling is simply skipped.
        self._sem_table = {}
        _tbl = os.path.join(bg_dir, "sem_crypto.json")
        if os.path.isfile(_tbl):
            try:
                self._sem_table = json.load(open(_tbl))
            except Exception:
                self._sem_table = {}
        self._log = open(log_path or os.path.join(self.out_dir, "blender.log"), "w")
        self._proc = subprocess.Popen([BLENDER, "--background", os.path.join(bg_dir, "scene.blend"), "--python",
                                       os.path.join(HERE, "blender_render_server.py"), "--", "--out-dir", self.out_dir],
                                      stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._log, text=True, bufsize=1, env=env,
                                      preexec_fn=_die_with_parent)
        self._closed = False
        import atexit
        import signal
        atexit.register(self.close)          # an exception in the caller still stops Blender and frees /dev/shm
        # `timeout` and the pools stop jobs with SIGTERM, which skips atexit unless it becomes an exit
        if signal.getsignal(signal.SIGTERM) in (signal.SIG_DFL, None) and threading.current_thread() is threading.main_thread():
            signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(128 + signum))
        self._wait("@@READY", timeout=300)

    # ── Blender process ──────────────────────────────────────────────
    def _wait(self, token: str, timeout: float = 120.0) -> str:
        box = {}

        def read():
            for line in self._proc.stdout:
                if line.startswith(token):
                    box["line"] = line
                    return
                self._log.write(line)
        t = threading.Thread(target=read, daemon=True)
        t.start()
        t.join(timeout)
        if "line" not in box:
            raise RuntimeError(f"Blender render server did not answer {token} within {timeout:.0f}s "
                               f"(exit={self._proc.poll()}, log {self._log.name})")
        return box["line"]

    def _call(self, msg: dict, timeout: float = 120.0) -> dict:
        self._proc.stdin.write(json.dumps(msg) + "\n")
        self._proc.stdin.flush()
        return json.loads(self._wait("@@DONE", timeout)[len("@@DONE "):])

    def set_intrinsics(self, fov_by_cam: dict) -> None:
        """Horizontal FOV per camera id; resolution comes from the CARLA image. Without this the Blender
        scene renders at TF++'s own 1024x512 / 110 deg, which only matches TF++'s camera."""
        self.cam_fov.update(fov_by_cam)

    def set_weather(self, weather) -> dict:
        alt = float(weather.sun_altitude_angle)
        cloud = float(weather.cloudiness) / 100.0
        energy = (4.5 if alt > 3 else 1.2) * (1.0 - 0.7 * cloud) * max(0.35, min(1.0, math.sin(math.radians(max(alt, 5))) * 1.6))
        msg = {"cmd": "sun", "azimuth_deg": float(weather.sun_azimuth_angle), "altitude_deg": max(alt, 2.0),
               "energy": round(energy, 3), "ambient": round(0.45 + 0.35 * cloud, 3)}
        self._call(msg)
        return msg

    # ── cameras ──────────────────────────────────────────────────────
    def composite_cameras(self, cams: Dict[str, Tuple[np.ndarray, np.ndarray, object]]) -> Dict[str, np.ndarray]:
        import cv2
        from composite import load_exr_depth_optional, fill_mesh_seams
        t0 = time.time()
        sc = float(getattr(self, "render_scale", 1.0))     # < 1: render the background layer smaller, upscale to
        res = self._call({"cmd": "render", "cams": [                                  # the camera size before merging
            dict(_transform_dict(c[2]), name=cid, width=max(8, int(round(c[0].shape[1] * sc))),
                 height=max(8, int(round(c[0].shape[0] * sc))), fov=self.cam_fov.get(cid))
            for cid, c in cams.items()]})
        t1 = time.time()
        out = {}
        for cid, _cam in cams.items():
            bgra, depth_m, _ = _cam[0], _cam[1], _cam[2]
            sem = _cam[3] if len(_cam) > 3 else None
            f = res["files"][cid]
            asset = cv2.imread(f["rgba"], cv2.IMREAD_UNCHANGED)                # BGRA
            if asset is None:
                raise RuntimeError(f"Blender produced no image for camera {cid} ({f['rgba']}); render server "
                                   f"exit={self._proc.poll()}, log kept at {self._keep_log()}")
            adepth = load_exr_depth_optional(f["depth"])
            if asset.shape[:2] != bgra.shape[:2]:              # rendered smaller (render_scale): back to camera size
                wh = (bgra.shape[1], bgra.shape[0])
                asset = cv2.resize(asset, wh, interpolation=cv2.INTER_LINEAR)
                if adepth is not None:
                    adepth = cv2.resize(adepth, wh, interpolation=cv2.INTER_NEAREST)
            rgb = np.ascontiguousarray(bgra[:, :, :3][:, :, ::-1])            # CARLA BGRA -> RGB for fill_mesh_seams
            # Darken CARLA's road BEFORE Blender is composited over it: the lane paint is a Blender
            # layer, so doing it here leaves the paint at full brightness and only the asphalt drops.
            # Applying it after the blend would scale paint and road together and change nothing.
            rgb = darken_road(rgb, sem)
            alpha = asset[:, :, 3]
            rgb, depth = fill_mesh_seams(rgb, depth_m.astype(np.float32), log=lambda *a: None, only=alpha <= 10)
            carla_depth = np.where(depth > 990.0, 1e6, depth)
            vis = (alpha > 10)
            if adepth is not None:
                vis &= np.where(np.isfinite(adepth), adepth, 1e6) <= carla_depth + 0.05
            a = (alpha.astype(np.float32) / 255.0) * vis
            asset_rgb = asset[:, :, :3][:, :, ::-1].astype(np.float32)
            comp = (asset_rgb * a[:, :, None] + rgb.astype(np.float32) * (1.0 - a[:, :, None])).clip(0, 255).astype(np.uint8)
            o = bgra.copy()
            o[:, :, :3] = comp[:, :, ::-1]
            out[cid] = o
            # Label the pixels we just painted. Without this the semantic camera describes only the
            # CARLA layer, so composited buildings and vegetation come back as sky and the frame is
            # unusable as a segmentation target.
            if sem is not None:
                self._label_assets(sem, f.get("index"), a, self._sem_table)
        self.timing["render_s"] += t1 - t0
        self.timing["composite_s"] += time.time() - t1
        self.timing["frames"] += len(cams)
        return out

    @staticmethod
    def _read_crypto(path):
        """(id, coverage) rank-0 planes from a Cryptomatte EXR, or None."""
        try:
            import OpenEXR, Imath
        except ImportError:
            return None
        try:
            exr = OpenEXR.InputFile(path)
            hdr = exr.header()
            dw = hdr["dataWindow"]
            w, h = dw.max.x - dw.min.x + 1, dw.max.y - dw.min.y + 1
            pt = Imath.PixelType(Imath.PixelType.FLOAT)
            names = list(hdr["channels"])
            # The File Output slot is written as "<slot>.R/.G/.B/.A"; rank 0 is (R=id, G=coverage).
            def pick(suffix):
                for n in names:
                    if n.endswith("." + suffix) or n == suffix:
                        return n
                return None
            cid, ccov = pick("R"), pick("G")
            if not cid or not ccov:
                return None
            ids = np.frombuffer(exr.channel(cid, pt), dtype=np.float32).reshape(h, w)
            cov = np.frombuffer(exr.channel(ccov, pt), dtype=np.float32).reshape(h, w)
            return ids, cov
        except Exception:
            return None

    @staticmethod
    def _label_assets(sem: np.ndarray, index_path, alpha: np.ndarray, table: dict) -> None:
        """Write Blender asset classes into the CARLA semantic image, in place.

        alpha is the same coverage/occlusion mask used for the RGB blend, so the labels agree with
        the pixels that were actually composited. Classes come from the Cryptomatte id of each
        object, looked up in the table blender_setup_scene wrote next to the .blend.
        """
        import cv2
        if not index_path or not os.path.isfile(index_path) or not table:
            return
        got = BackgroundCompositor._read_crypto(index_path)
        if got is None:
            return
        ids, cov = got
        if ids.shape[:2] != sem.shape[:2]:
            ids = cv2.resize(ids, (sem.shape[1], sem.shape[0]), interpolation=cv2.INTER_NEAREST)
            cov = cv2.resize(cov, (sem.shape[1], sem.shape[0]), interpolation=cv2.INTER_NEAREST)
        painted = (alpha > 0.5) & (cov > 0.5)
        if not painted.any():
            return
        labels = np.zeros(sem.shape[:2], np.uint8)
        for raw, cls in table.items():                 # a scene has ~10^2 objects, so this is cheap
            labels[np.isclose(ids, np.float32(raw), rtol=0.0, atol=0.0)] = cls
        painted &= labels > 0
        if not painted.any():
            return
        if sem.ndim == 3:
            # CARLA hands over the semantic camera as BGRA with the tag in channel 2 (same
            # convention darken_road relies on); the other channels are the palette preview.
            sem[:, :, 2][painted] = labels[painted]
        else:
            sem[painted] = labels[painted]

    # ── LiDAR ────────────────────────────────────────────────────────
    def composite_lidar(self, points: np.ndarray, sensor_tf, rng: np.random.Generator) -> np.ndarray:
        """points: (N, 4) x, y, z, intensity in the CARLA sensor frame (one tick = a partial sweep)."""
        t0 = time.time()
        m = np.array(sensor_tf.get_matrix(), dtype=np.float64)                 # sensor -> world
        origin = m[:3, 3]
        rot = m[:3, :3]
        # 1) CARLA returns: shorten where an asset is nearer along the same ray
        pts = points[:, :3].astype(np.float64)
        rng_carla = np.linalg.norm(pts, axis=1)
        keep = rng_carla > 1e-3
        pts, inten, rng_carla = pts[keep], points[keep, 3], rng_carla[keep]
        dirs_s = pts / rng_carla[:, None]
        dirs_w = dirs_s @ rot.T
        # 2) rays CARLA did not return (sky / beyond the road mesh), within the azimuth this tick swept
        bins = np.zeros(360, dtype=bool)
        if len(pts):
            az = np.degrees(np.arctan2(pts[:, 1], pts[:, 0]))
            bins[np.floor(az + 180.0).astype(int) % 360] = True
            bins = bins | np.roll(bins, 1) | np.roll(bins, -1)
        else:
            bins[:] = True
        per_deg = LIDAR_PPS / LIDAR_HZ / LIDAR_CHANNELS / 360.0                  # rays per degree per channel
        steps = max(1, int(round(per_deg)))
        azs = np.radians((np.flatnonzero(bins)[:, None] + (np.arange(steps) + 0.5) / steps - 180.0).ravel())
        el = np.radians(np.linspace(LIDAR_LOWER, LIDAR_UPPER, LIDAR_CHANNELS))
        e, a = np.meshgrid(el, azs)
        grid_s = np.stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)], -1).reshape(-1, 3)
        grid_w = grid_s @ rot.T
        all_dirs = np.vstack([dirs_w, grid_w]).astype(np.float32)
        rays = np.hstack([np.repeat(origin[None].astype(np.float32), len(all_dirs), 0), all_dirs])
        t_hit = self._scene.cast_rays(self._o3d.core.Tensor(rays))["t_hit"].numpy()
        hit_carla, hit_grid = t_hit[:len(dirs_w)], t_hit[len(dirs_w):]
        nearer = hit_carla < rng_carla - 0.05
        new_rng = np.where(nearer, hit_carla, rng_carla)
        out_pts = dirs_s * new_rng[:, None]
        out_int = np.where(nearer, np.exp(-LIDAR_ATTEN * hit_carla), inten)
        # grid rays: keep asset hits in directions CARLA had no return nearby
        valid = np.isfinite(hit_grid) & (hit_grid < LIDAR_RANGE)
        if valid.any() and len(pts):
            from scipy.spatial import cKDTree
            tree = cKDTree(dirs_s)
            d, _ = tree.query(grid_s[valid], k=1)
            empty = d > math.radians(0.6)                                       # no CARLA ray within ~0.6°
            idx = np.flatnonzero(valid)[empty]
        else:
            idx = np.flatnonzero(valid)
        idx = idx[rng.random(len(idx)) >= LIDAR_DROPOFF]
        add_pts = grid_s[idx] * hit_grid[idx, None]
        add_int = np.exp(-LIDAR_ATTEN * hit_grid[idx])
        merged = np.vstack([np.c_[out_pts, out_int], np.c_[add_pts, add_int]]).astype(np.float32)
        self.timing["lidar_s"] += time.time() - t0
        self.timing["sweeps"] += 1
        return merged

    def _keep_log(self) -> str:
        """Copy Blender's log out of the scratch dir (which close() deletes) for post-mortems."""
        dst = os.path.join(BE.paths.OUT, "logs", "blender_failures",
                           f"{os.path.basename(self.out_dir)}_{os.getpid()}.log")
        try:
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            self._log.flush()
            shutil.copy(self._log.name, dst)
        except Exception:
            return "(could not copy)"
        return dst

    def close(self):
        if getattr(self, "_closed", True):
            return
        self._closed = True
        try:
            self._proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
            self._proc.stdin.flush()
            self._proc.wait(timeout=20)
        except Exception:
            self._proc.kill()
        self._log.close()
        shutil.rmtree(self.out_dir, ignore_errors=True)
