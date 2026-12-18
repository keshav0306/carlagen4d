"""eval_harness.py -- one closed-loop episode for ANY registered agent (agent_registry.py) on a generated map.

Load the map (or a stock town), bake the BEV raster, replay the episode's scripted actors (+ optional
deterministic ambient traffic), drive, score. The agent is reached only through agent_base.EvalAgent, either
in-process or as an agent_server.py process in its own env; sensors are spawned from the agent's sensors()
spec and delivered frame-synchronised in leaderboard format (+ data['_ego'] true pose).

Outputs in --out: metrics.json, states.jsonl (every 0.5 s, incl. scripted actors), route.json, map_raster.h5,
optional view_pngs/ (agent.render()), cam_pngs/ (cameras), debug.jsonl (agent.debug), agent.log.
The benchmark tables re-score from states.jsonl + route.json + map_raster.h5 (../scoring/), not from
metrics.json's route_completion.

usage (via run_episode.py, which starts/stops the CARLA server):
  python eval_harness.py --agent lbc --episode-dir <dir with map.xodr + foreground.json> --out <dir> --port 3500
"""
from __future__ import annotations

import argparse, json, math, os, queue, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
PENALTY = {"pedestrian": 0.5, "vehicle": 0.6, "layout": 0.65, "red_light": 0.7}


def _on_road(cmap, loc):
    """Is the ego on a driving lane?

    Asked of the map directly rather than inferred from distance to the route: a vehicle can be
    far from its route and still on a road, or close to it and already on grass. Returns True on
    any failure so that a map query problem never ends an episode by itself.
    """
    try:
        return cmap.get_waypoint(loc, project_to_road=False,
                                 lane_type=carla.LaneType.Driving) is not None
    except Exception:
        return True


def _kind(type_id: str) -> str:
    if type_id.startswith("walker"):
        return "pedestrian"
    if type_id.startswith("vehicle"):
        return "vehicle"
    return "layout"


def downsample_route(route_opts, sample_factor=50.0, dist_of=None):
    """Leaderboard's route downsampling (<= sample_factor m apart, every road-option change, lane changes)."""
    ids, prev, dist, prev_loc = [], None, 0.0, None
    for i, (loc, opt) in enumerate(route_opts):
        if opt in (5, 6):
            ids.append(i); dist = 0.0
        elif prev != opt and prev not in (5, 6):
            ids.append(i); dist = 0.0
        elif dist > sample_factor:
            ids.append(i); dist = 0.0
        elif i == len(route_opts) - 1:
            ids.append(i); dist = 0.0
        if prev_loc is not None:
            dist += math.dist(loc[:2], prev_loc[:2])
        prev, prev_loc = opt, loc
    return ids


class SensorRig:
    """Spawns the agent's sensors on the ego and returns frame-synchronised leaderboard-style data."""

    CAMERA_ATTR = {"width": "image_size_x", "height": "image_size_y"}
    # What the CARLA leaderboard's agent_wrapper sets for every sensor of each type (the conditions leaderboard-trained
    # agents -- LBC, TF++, InterFuser, ... -- saw). Applied first; attributes in the agent's own spec override them.
    LEADERBOARD_DEFAULTS = {
        "sensor.camera.rgb": {"lens_circle_multiplier": 3.0, "lens_circle_falloff": 3.0,
                              "chromatic_aberration_intensity": 0.5, "chromatic_aberration_offset": 0},
        "sensor.lidar.ray_cast": {"range": 85, "rotation_frequency": 10, "channels": 64, "upper_fov": 10, "lower_fov": -30,
                                  "points_per_second": 600000, "atmosphere_attenuation_rate": 0.004,
                                  "dropoff_general_rate": 0.45, "dropoff_intensity_limit": 0.8, "dropoff_zero_intensity": 0.4},
        "sensor.other.gnss": {"noise_alt_bias": 0.0, "noise_lat_bias": 0.0, "noise_lon_bias": 0.0},
    }
    SKIP = {"type", "id", "x", "y", "z", "roll", "pitch", "yaw", "sensor_tick", "reading_frequency"}

    def __init__(self, world, ego, specs):
        import carla
        self.carla, self.world, self.ego = carla, world, ego
        self.sensors, self.queues, self.types, self.speedo = {}, {}, {}, []
        bpl = world.get_blueprint_library()
        for s in specs:
            sid, typ = s["id"], s["type"]
            if typ == "sensor.speedometer":
                self.speedo.append(sid); continue
            bp = bpl.find(typ)
            for k, v in self.LEADERBOARD_DEFAULTS.get(typ, {}).items():
                if bp.has_attribute(k):
                    bp.set_attribute(k, str(v))
            for k, v in s.items():
                if k in self.SKIP:
                    continue
                name = self.CAMERA_ATTR.get(k, k)
                if bp.has_attribute(name):
                    bp.set_attribute(name, str(v))
            tf = carla.Transform(carla.Location(x=float(s.get("x", 0)), y=float(s.get("y", 0)), z=float(s.get("z", 0))),
                                 carla.Rotation(roll=float(s.get("roll", 0)), pitch=float(s.get("pitch", 0)), yaw=float(s.get("yaw", 0))))
            actor = world.spawn_actor(bp, tf, attach_to=ego)
            q = queue.Queue()
            actor.listen(q.put)
            self.sensors[sid], self.queues[sid], self.types[sid] = actor, q, typ
        self.last_tf = {}

    def _convert(self, typ, m):
        import numpy as np
        if typ.startswith("sensor.camera"):
            return np.frombuffer(m.raw_data, dtype=np.uint8).reshape(m.height, m.width, 4).copy()
        if typ.startswith("sensor.lidar"):
            return np.frombuffer(m.raw_data, dtype=np.float32).reshape(-1, 4).copy()
        if typ == "sensor.other.gnss":
            return np.array([m.latitude, m.longitude, m.altitude], dtype=np.float64)
        if typ == "sensor.other.imu":
            return np.array([m.accelerometer.x, m.accelerometer.y, m.accelerometer.z,
                             m.gyroscope.x, m.gyroscope.y, m.gyroscope.z, m.compass], dtype=np.float64)
        return m

    def collect(self, frame, timeout=10.0):
        out = {}
        for sid, q in self.queues.items():
            deadline = time.time() + timeout
            while True:
                m = q.get(timeout=max(0.01, deadline - time.time()))
                if m.frame >= frame:
                    out[sid] = (m.frame, self._convert(self.types[sid], m))
                    self.last_tf[sid] = m.transform
                    break
        if self.speedo:
            v, f = self.ego.get_velocity(), self.ego.get_transform().get_forward_vector()
            spd = v.x * f.x + v.y * f.y + v.z * f.z
            for sid in self.speedo:
                out[sid] = (frame, {"speed": spd})
        return out

    def destroy(self):
        for a in self.sensors.values():
            try:
                a.stop(); a.destroy()
            except Exception:
                pass


def build_route(rep, cmap):
    pts, opts = [], []
    for w, opt in rep.route:
        tf = w.transform
        pts.append((tf.location.x, tf.location.y, tf.location.z, tf.rotation.yaw))
        opts.append(int(getattr(opt, "value", opt)))
    world_r = [(x, y, z, yaw, o) for (x, y, z, yaw), o in zip(pts, opts)]
    import carla
    gps_r = []
    for (x, y, z, _), o in zip(pts, opts):
        g = cmap.transform_to_geolocation(carla.Location(x=x, y=y, z=z))
        gps_r.append((g.latitude, g.longitude, g.altitude, o))
    ids = downsample_route([((x, y, z), o) for (x, y, z, _), o in zip(pts, opts)], 50.0)
    g0 = cmap.transform_to_geolocation(carla.Location(0, 0, 0))
    return {"world": world_r, "gps": gps_r, "world_ds": [world_r[i] for i in ids], "gps_ds": [gps_r[i] for i in ids],
            "geo_reference": (g0.latitude, g0.longitude)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", required=True)
    ap.add_argument("--episode-dir", default=None)
    ap.add_argument("--town", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--roach-repo", default=None,
                    help="Roach repo copy whose BEV maps dir this episode bakes into (one per parallel lane)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-seconds", type=float, default=120.0)
    ap.add_argument("--blocked-seconds", type=float, default=20.0)
    ap.add_argument("--offroad-ticks", type=int, default=10,
                    help="end the episode after this many consecutive ticks with the ego off the "
                         "drivable surface; 0 disables the check")
    ap.add_argument("--ambient", type=int, default=0)
    ap.add_argument("--target-m", type=float, default=250.0)
    ap.add_argument("--save-view", type=int, default=0, help="save agent.render() every N ticks")
    ap.add_argument("--save-cams", type=int, default=0, help="save the agent's camera images every N ticks")
    ap.add_argument("--save-debug", action="store_true")
    ap.add_argument("--lights-green", action="store_true",
                    help="set every traffic light green and freeze it (re-asserted every 10 ticks). Used by the\n"
                         "stock-town appearance control: stock towns carry many more signals than the generated\n"
                         "maps, so under a short --max-seconds legal waiting at reds would trip --blocked-seconds.")
    ap.add_argument("--keep-scenario", action="store_true",
                    help="with --town, replay the episode-dir's foreground.json (a scenario transplanted onto the\n"
                         "stock town) instead of building a fresh episode on that town")
    ap.add_argument("--background", action="store_true",
                    help="composite the map's generated background (buildings/vegetation/lane paint) into the agent's\n                         cameras and LiDAR each tick, via bg_assets + bg_composite (persistent Blender EEVEE)")
    ap.add_argument("--bg-scale", type=float, default=1.0,
                    help="render the background layer at this fraction of the camera resolution and upscale it "
                         "(cost scales with pixels; 0.5 = 4x cheaper, slightly softer background)")
    ap.add_argument("--bg-gpu", type=int, default=0, help="GPU index for the compositor's Blender (inside CUDA_VISIBLE_DEVICES)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    sys.path.insert(0, HERE)
    import bench_env as BE
    args.roach_repo = args.roach_repo or BE.ROACH_REPO
    from agent_registry import REGISTRY
    from agent_client import load_agent
    spec = REGISTRY[args.agent]

    os.environ.setdefault("DATAGEN", "0")
    os.environ.pop("SAVE_PATH", None)
    if args.ambient:
        os.environ["TFPP_AMBIENT"] = str(args.ambient)
        if args.episode_dir:
            os.environ.setdefault("TFPP_AMBIENT_XODR", os.path.join(args.episode_dir, "map.xodr"))

    import random
    import numpy as np
    import cv2
    import carla
    import bake_map_assets as bake
    from episode_replay import load_episode, make_replay

    random.seed(args.seed); np.random.seed(args.seed)
    client = carla.Client("127.0.0.1", args.port)
    client.set_timeout(180.0)
    world = client.load_world(args.town) if args.town else bake.load_our_map(client, os.path.join(args.episode_dir, "map.xodr"))
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.05
    world.apply_settings(settings)
    cmap = world.get_map()
    map_name = cmap.name.split("/")[-1]
    if spec.get("render"):
        # procedural maps default to a low-sun sky; camera agents were trained on CARLA towns in standard weathers
        world.set_weather(carla.WeatherParameters.ClearNoon)

    n_lights = 0
    n_lights_not_green = None
    if args.lights_green:
        # Order matters. world.freeze_all_traffic_lights(True) re-imposes each GROUP's default
        # phase (one approach green, the siblings red) and then freezes it there. Calling it AFTER
        # the per-actor set_state(Green) therefore silently undoes the forcing and pins a subset of
        # approaches at PERMANENT red -- strictly worse than the normal cycle, because the ego then
        # waits at a light that never turns. So: freeze the world first, force green second, and
        # verify by reading the states back.
        try:
            world.freeze_all_traffic_lights(True)
        except Exception:
            pass          # older CARLA builds lack the world-level helper; per-actor freeze suffices
        lights = list(world.get_actors().filter("traffic.traffic_light*"))
        n_lights = len(lights)
        for _ in range(3):
            for tl in lights:
                tl.set_state(carla.TrafficLightState.Green)
                tl.set_green_time(10_000.0)
                tl.set_red_time(0.0)
                tl.freeze(True)
            world.tick()
            n_lights_not_green = sum(1 for tl in lights
                                     if tl.get_state() != carla.TrafficLightState.Green)
            if n_lights_not_green == 0:
                break
        print("[lights-green] forced %d traffic light(s) green and frozen; %s not green after forcing"
              % (n_lights, n_lights_not_green), flush=True)
        if n_lights_not_green:
            print("[lights-green] WARNING: %d light(s) refused to go green -- the stock-vs-generated "
                  "contrast is NOT signalisation-matched for this episode" % n_lights_not_green, flush=True)

    roach_maps_dir = os.path.join(args.roach_repo, "carla_gym", "core", "obs_manager", "birdview", "maps")
    t0 = time.time()
    bake.bake_h5(cmap, roach_maps_dir, 5.0)       # BEV raster: Roach's input, and map_raster.h5 for plots
    bake_wall_s = time.time() - t0

    from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
    CarlaDataProvider.set_client(client)
    CarlaDataProvider.set_world(world)

    no_scenario = args.episode_dir and not os.path.isfile(os.path.join(args.episode_dir, "foreground.json"))
    if (args.town and not args.keep_scenario) or no_scenario:
        from make_novel_episode import build as build_novel
        fg = build_novel(client, world, seed=args.seed, target_m=args.target_m)
    else:
        fg = load_episode(os.path.join(args.episode_dir, "foreground.json"))
    rep = make_replay(client, world, fg, port=args.port, seed=args.seed)
    spawn = rep.start_transform
    spawn = carla.Transform(carla.Location(spawn.location.x, spawn.location.y, spawn.location.z + 0.5), spawn.rotation)
    ego = CarlaDataProvider.request_new_actor("vehicle.lincoln.mkz_2020", spawn, rolename="hero")
    if ego is None:
        raise RuntimeError("could not spawn the hero ego")
    world.tick(); CarlaDataProvider.on_carla_tick()
    n_actors = rep.spawn(ego)
    contacts = []
    col = world.spawn_actor(world.get_blueprint_library().find("sensor.other.collision"), carla.Transform(), attach_to=ego)
    col.listen(lambda e: contacts.append((e.timestamp, e.other_actor.id, e.other_actor.type_id)))
    world.tick(); CarlaDataProvider.on_carla_tick()

    # ---- agent through the common interface ----
    agent = load_agent(spec, log=os.path.join(args.out, "agent.log"))
    cfg = {"out": args.out, "episode_dir": args.episode_dir, "seed": args.seed, "roach_repo": args.roach_repo,
           "map_name": map_name}
    if not spec.get("python"):
        cfg["carla"] = {"client": client, "world": world, "ego": ego, "replay": rep}     # in-process agents only
    sensor_specs = agent.setup(cfg)
    compositor, depth_ids, lidar_ids, bg_rng = None, {}, [], None
    rig_specs = list(sensor_specs)
    if args.background:
        # The map's generated background (GLB buildings/vegetation, grass, lane paint) rendered by a persistent
        # Blender EEVEE process and merged with CARLA's image by depth, so CARLA actors still occlude it;
        # LiDAR returns are raycast against the same asset mesh. Same path TF++ collection/eval uses.
        import bg_assets
        from bg_composite import BackgroundCompositor
        t_bg = time.time()
        compositor = BackgroundCompositor(bg_assets.resolve(args.episode_dir), gpu=args.bg_gpu,
                                          log_path=os.path.join(args.out, "blender.log"))
        compositor.set_weather(world.get_weather())
        compositor.render_scale = args.bg_scale
        compositor.set_intrinsics({sp["id"]: sp.get("fov") for sp in sensor_specs if sp["type"].startswith("sensor.camera")})
        bg_rng = np.random.default_rng(args.seed)
        for sp in sensor_specs:
            if sp["type"].startswith("sensor.camera"):
                d = dict(sp); d["type"] = "sensor.camera.depth"; d["id"] = sp["id"] + "__depth"
                rig_specs.append(d); depth_ids[sp["id"]] = d["id"]
            elif sp["type"].startswith("sensor.lidar"):
                lidar_ids.append(sp["id"])
        print(f"[harness] background compositor ready in {time.time() - t_bg:.0f}s "
              f"({len(depth_ids)} camera(s), {len(lidar_ids)} lidar)", flush=True)
    rig = SensorRig(world, ego, rig_specs)
    route = build_route(rep, cmap)
    agent.set_route(route)
    world.tick(); CarlaDataProvider.on_carla_tick()
    rig.collect(world.get_snapshot().frame)                      # drain the first (possibly stale) frame

    dt = settings.fixed_delta_seconds
    step, outcome, slow_since = 0, "timeout", None
    red_lights, last_light = [], None
    off_ticks = 0
    min_ttc = math.inf
    states, speeds, over_limit_ticks = [], [], 0
    error_count, last_error, n_view = 0, None, 0
    dbg_f = open(os.path.join(args.out, "debug.jsonl"), "w") if args.save_debug else None
    t_wall = time.time()
    goal_s = rep.planned_end_s
    # Something between the initial forcing and this loop (scenario replay / agent setup) reverts the
    # traffic-light groups to their default phase (episode_replay resets signals when it spawns actors),
    # so re-assert green immediately before the loop and every 10 ticks, and count how often it was needed.
    def _reassert_green():
        bad = [tl for tl in world.get_actors().filter("traffic.traffic_light*")
               if tl.get_state() != carla.TrafficLightState.Green]
        for tl in bad:
            tl.set_state(carla.TrafficLightState.Green)
            tl.set_green_time(10_000.0)
            tl.freeze(True)
        return len(bad)
    n_green_reasserted = 0
    if args.lights_green:
        n_green_reasserted += _reassert_green()
    try:
        while step * dt < args.max_seconds:
            if args.lights_green and step % 10 == 0:
                n_green_reasserted += _reassert_green()
            world.tick()
            CarlaDataProvider.on_carla_tick()
            frame = world.get_snapshot().frame
            t = step * dt
            rep.tick(ego, t)
            step += 1
            try:
                data = rig.collect(frame)
                tf, vv = ego.get_transform(), ego.get_velocity()
                data["_ego"] = (frame, {"x": tf.location.x, "y": tf.location.y, "z": tf.location.z, "yaw": tf.rotation.yaw,
                                        "pitch": tf.rotation.pitch, "roll": tf.rotation.roll, "speed": math.hypot(vv.x, vv.y)})
                if compositor is not None:
                    from bg_composite import depth_bgra_to_m
                    cams = {cid: (data[cid][1], depth_bgra_to_m(data[did][1]), rig.last_tf[cid])
                            for cid, did in depth_ids.items() if cid in data and did in data}
                    if cams:
                        done = compositor.composite_cameras(cams)
                        for cid, img in done.items():
                            data[cid] = (data[cid][0], img)
                    for lid in lidar_ids:
                        if lid in data:
                            data[lid] = (data[lid][0], compositor.composite_lidar(data[lid][1], rig.last_tf[lid], bg_rng))
                    for did in depth_ids.values():
                        data.pop(did, None)
                ctrl, dbg = agent.run_step(data, t)
                control = carla.VehicleControl(steer=float(np.clip(ctrl["steer"], -1, 1)), throttle=float(np.clip(ctrl["throttle"], 0, 1)),
                                               brake=float(np.clip(ctrl["brake"], 0, 1)))
                error_count = 0
                if dbg_f is not None and dbg is not None:
                    dbg_f.write(json.dumps({"t": round(t, 2), **dbg}) + "\n")
                if args.save_cams and step % args.save_cams == 0:
                    cams = [data[s["id"]][1] for s in sensor_specs if s["type"].startswith("sensor.camera")]
                    if cams:
                        os.makedirs(os.path.join(args.out, "cam_pngs"), exist_ok=True)
                        h = min(c.shape[0] for c in cams)
                        strip = np.hstack([cv2.resize(c[:, :, :3], (int(c.shape[1] * h / c.shape[0]), h)) for c in cams])
                        cv2.imwrite(os.path.join(args.out, "cam_pngs", f"tick_{step:05d}.jpg"), strip)
                if args.save_view and step % args.save_view == 0:
                    v_ = agent.view()
                    if v_ is not None:
                        os.makedirs(os.path.join(args.out, "view_pngs"), exist_ok=True)
                        cv2.imwrite(os.path.join(args.out, "view_pngs", f"tick_{step:05d}.png"), cv2.cvtColor(v_, cv2.COLOR_RGB2BGR))
                        n_view += 1
            except Exception as exc:
                import traceback
                error_count += 1
                last_error = f"{type(exc).__name__}: {exc}"[:2000]
                print(f"[harness] agent step error: {last_error}", flush=True)
                traceback.print_exc()
                control = carla.VehicleControl(throttle=0.0, brake=1.0)
            ego.apply_control(control)
            if error_count >= 5:
                outcome = "agent_error"
                break

            loc, v = ego.get_location(), ego.get_velocity()
            speed = math.hypot(v.x, v.y)
            prog = rep.ego_progress(loc)
            tl = ego.get_traffic_light()
            wp = cmap.get_waypoint(loc)
            if tl is not None and tl.get_state() == carla.TrafficLightState.Red and wp is not None and wp.is_junction \
                    and speed > 1.0 and tl.id != last_light:
                red_lights.append({"t": round(t, 2), "light": tl.id}); last_light = tl.id
            yaw = math.radians(ego.get_transform().rotation.yaw)
            fx, fy = math.cos(yaw), math.sin(yaw)
            for rec in rep.actors.values():
                a = rec["actor"]
                if not a.is_alive:
                    continue
                al, av = a.get_location(), a.get_velocity()
                dx, dy = al.x - loc.x, al.y - loc.y
                ahead, lateral = dx * fx + dy * fy, abs(-dx * fy + dy * fx)
                closing = (v.x - av.x) * fx + (v.y - av.y) * fy
                if 0 < ahead < 40 and lateral < 2.5 and closing > 0.1:
                    min_ttc = min(min_ttc, (ahead - 2.5) / closing if ahead > 2.5 else 0.0)
            limit = ego.get_speed_limit() / 3.6 if ego.get_speed_limit() else None
            speeds.append(speed)
            if limit and speed > 1.1 * limit:
                over_limit_ticks += 1
            if step % 10 == 0:
                rec_ = {"t": round(t, 2), "x": round(loc.x, 2), "y": round(loc.y, 2), "speed": round(speed, 2), "progress_m": round(prog, 1)}
                actors_ = {}
                for lab_, r_ in getattr(rep, "actors", {}).items():
                    try:
                        a_ = r_["actor"]
                        if a_.is_alive:
                            al_ = a_.get_location()
                            actors_[lab_] = [round(al_.x, 2), round(al_.y, 2), round(a_.get_velocity().length(), 2)]
                    except Exception:
                        pass
                if actors_:
                    rec_["actors"] = actors_
                states.append(rec_)
            if prog >= goal_s:
                outcome = "completed"; break
            if args.offroad_ticks > 0:
                # Nothing else can stop a run that leaves the road: there is no collision
                # geometry off the drivable surface, so no contact is registered, and the
                # blocked check reads horizontal speed, which stays high while the ego coasts
                # away. Without this the episode plays out the full cap somewhere off the map.
                # A few ticks of grace covers a car straddling a lane edge or crossing the gap
                # some junctions leave between arms.
                off_ticks = 0 if _on_road(cmap, loc) else off_ticks + 1
                if off_ticks >= args.offroad_ticks:
                    outcome = "off_road"; break
            if speed < 0.1 and t > 5.0:
                slow_since = t if slow_since is None else slow_since
                if t - slow_since >= args.blocked_seconds:
                    outcome = "blocked"; break
            else:
                slow_since = None
    finally:
        if dbg_f is not None:
            dbg_f.close()

    collisions, seen = [], {}
    for ts, aid, type_id in contacts:
        if aid in seen and ts - seen[aid] < 1.0:
            seen[aid] = ts; continue
        seen[aid] = ts
        collisions.append({"t": round(ts, 2), "kind": _kind(type_id), "other": type_id})
    rc = max(0.0, min(1.0, rep.ego_progress(ego.get_location()) / max(goal_s, 1e-6)))
    penalty = 1.0
    for c in collisions:
        penalty *= PENALTY[c["kind"]]
    penalty *= PENALTY["red_light"] ** len(red_lights)
    metrics = {"episode_dir": args.episode_dir, "town": args.town, "map_name": map_name, "seed": args.seed,
               "lights_green": bool(args.lights_green), "n_traffic_lights_forced": n_lights,
               "n_lights_not_green": n_lights_not_green, "n_green_reasserted": n_green_reasserted,
               "agent": args.agent, "agent_kind": spec.get("kind"),
               "outcome": outcome, "route_completion": round(rc, 4), "infraction_penalty": round(penalty, 4),
               "driving_score": round(rc * penalty, 4), "collisions": collisions, "red_lights": red_lights,
               "min_ttc_s": None if math.isinf(min_ttc) else round(min_ttc, 2),
               "mean_speed_mps": round(sum(speeds) / len(speeds), 2) if speeds else None,
               "max_speed_mps": round(max(speeds), 2) if speeds else None,
               "time_over_speed_limit_frac": round(over_limit_ticks / len(speeds), 3) if speeds else None,
               "sim_seconds": round(step * dt, 1), "wall_seconds": round(time.time() - t_wall, 1), "bake_wall_s": round(bake_wall_s, 2),
               "route_length_m": round(rep.route_length, 1), "goal_m": round(goal_s, 1),
               "replayed_actors": n_actors, "replay_events": rep.events, "agent_errors": last_error, "n_view_saved": n_view,
               "background": None if compositor is None else {"bg_dir": compositor.bg_dir, "timing": compositor.timing}}
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=1)
    with open(os.path.join(args.out, "states.jsonl"), "w") as fh:
        for r in states:
            fh.write(json.dumps(r) + "\n")
    with open(os.path.join(args.out, "route.json"), "w") as f:
        json.dump({"route_xy": [[round(p[0], 2), round(p[1], 2)] for p in route["world"]], "goal_m": round(goal_s, 1),
                   "route_length_m": round(rep.route_length, 1)}, f)
    try:
        import shutil
        h5 = os.path.join(roach_maps_dir, os.path.basename(cmap.name) + ".h5")
        if os.path.isfile(h5):
            shutil.copy(h5, os.path.join(args.out, "map_raster.h5"))
    except Exception as exc:
        print(f"[harness] map raster copy skipped: {exc}", flush=True)
    print("[eval_harness]", json.dumps({k: metrics[k] for k in ("agent", "outcome", "route_completion", "driving_score",
                                                              "min_ttc_s", "sim_seconds", "wall_seconds")}), flush=True)
    # teardown: sensors first (their callbacks), then the agent, then the scenario
    rig.destroy()
    col.destroy()
    if compositor is not None:
        try:
            compositor.close()
        except Exception:
            pass
    try:
        agent.destroy()
    except Exception:
        pass
    try:
        rep.destroy()
    except Exception:
        pass
    settings.synchronous_mode = False
    world.apply_settings(settings)
    sys.stdout.flush()
    os._exit(0)                           # sensor/agent threads can still hold the GIL at interpreter teardown


if __name__ == "__main__":
    main()
