"""
collect_episode.py — expert (carla_garage's privileged DataAgent) training data on one CARLAGen4D
episode: generated map + replayed foreground actors (evaluation/policy_benchmark/harness/episode_replay.py).

Writes carla_garage's dataset layout under --save-path:
    <Town>_Rep<rep>_<route_index>/{rgb,semantics,depth,lidar,boxes,measurements,...}/NNNN.*
    <Town>_Rep<rep>_<route_index>/results.json.gz       the route's real outcome (crashed or stuck routes
                                                        are marked failed, so they can be filtered out)
    <Town>_Rep<rep>_<route_index>/collect_summary.json  includes the episode's map_id (used by the splits)

carla_garage's loader only accepts route folders named Town<digits>_Rep<digits>_*, so use a --town such as
Town101 (numbers outside the stock 01-15). Normally launched by collect_generated.py, which sets
PYTHONPATH (downstream/common/carla_env.garage_pythonpath) and runs it from a private copy of
carla_garage's team_code (the expert caches its BEV raster and speed limits there, keyed by the runtime
map name, which is the same "OpenDriveMap" for every generated map).
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import pathlib
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from downstream.common import carla_env as CE  # noqa: E402,F401  (puts the benchmark harness on sys.path)
from common import paths  # noqa: E402
# CARLA presets whose look the Blender background layer can reproduce (sun + cloud cover only)
MATCHABLE_WEATHERS = ["ClearNoon", "CloudyNoon", "WetNoon", "WetCloudyNoon", "ClearSunset", "CloudySunset",
                      "WetSunset", "WetCloudySunset"]


EXPERT_JUNCTION_KMH = 30.0   # matches JUNCTION_KMH in xodr_markings.py (carla_garage default is 64)


def bake_map_speed_limits(cmap, xodr_text, speed_dir):
    """The expert's per-waypoint speed limits from the map's own <road><type><speed> (instead of a
    flat 50 km/h everywhere). Same file format as bake_map_assets.bake_speed_limits."""
    import numpy as np
    sys.path.insert(0, paths.SRC)
    from xodr_markings import road_speed_limits
    speeds = road_speed_limits(xodr_text)
    os.makedirs(speed_dir, exist_ok=True)
    wps = cmap.generate_waypoints(1.0)
    locs = np.array([[w.transform.location.x, w.transform.location.y, w.transform.location.z] for w in wps])
    lim = np.array([speeds.get(w.road_id, 30.0) for w in wps], dtype=float)
    np.save(os.path.join(speed_dir, f"{cmap.name.split('/')[-1]}_speed_limits.npy"), {"speed_limits": lim, "locations": locs})
    return lim


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episode-dir", required=True, help="folder with map.xodr and foreground.json")
    ap.add_argument("--save-path", required=True)
    ap.add_argument("--town", required=True)
    ap.add_argument("--route-index", type=int, default=0)
    ap.add_argument("--repetition", default="0")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-seconds", type=float, default=120.0, help="simulated seconds cap")
    ap.add_argument("--stuck-seconds", type=float, default=15.0)
    ap.add_argument("--ego-model", default="vehicle.lincoln.mkz_2020")
    ap.add_argument("--background", action="store_true",
                    help="composite the map's CARLA4DGen background (buildings, vegetation, ground, lane paint) "
                         "into rgb / rgb_augmented / lidar at capture time (EEVEE + raycast, bg_composite.py)")
    ap.add_argument("--gpu", type=int, default=0, help="GPU for the Blender render server")
    ap.add_argument("--no-actors", action="store_true",
                    help="drive the same ego route without replaying the foreground actors")
    args = ap.parse_args()

    os.environ["DATAGEN"] = "1"
    os.environ["SAVE_PATH"] = args.save_path
    os.environ["TOWN"] = args.town
    os.environ["REPETITION"] = args.repetition
    os.environ.setdefault("DEBUG_CHALLENGE", "0")
    os.environ.setdefault("TMP_VISU", "0")

    import carla
    import bake_map_assets as bake
    from episode_replay import load_episode, make_replay

    team_code = os.path.join(os.getcwd(), "team_code")
    client = carla.Client("127.0.0.1", args.port)
    client.set_timeout(180.0)
    world = bake.load_our_map(client, os.path.join(args.episode_dir, "map.xodr"))
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.05
    world.apply_settings(settings)
    cmap = world.get_map()
    bake.bake_h5(cmap, os.path.join(team_code, "birds_eye_view", "maps_2ppm_cv"), 2.0)
    bake_map_speed_limits(cmap, open(os.path.join(args.episode_dir, "map.xodr")).read(), os.path.join(team_code, "speed_limits"))

    from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
    CarlaDataProvider.set_client(client)
    CarlaDataProvider.set_world(world)

    fg = load_episode(os.path.join(args.episode_dir, "foreground.json"))
    # so ambient traffic can read this map's posted limits (no-op unless TFPP_AMBIENT is set)
    os.environ.setdefault('TFPP_AMBIENT_XODR', os.path.join(args.episode_dir, 'map.xodr'))
    rep = make_replay(client, world, fg, port=args.port, seed=args.seed)
    spawn = rep.start_transform
    spawn = carla.Transform(carla.Location(spawn.location.x, spawn.location.y, spawn.location.z + 0.5), spawn.rotation)
    ego = CarlaDataProvider.request_new_actor(args.ego_model, spawn, rolename="hero")
    if ego is None:
        raise RuntimeError("could not spawn the hero ego")
    world.tick()
    CarlaDataProvider.on_carla_tick()
    if args.no_actors:
        import signals as SG
        SG.reset(world)
        n_actors = 0
    else:
        n_actors = rep.spawn(ego)

    collisions = []
    col_sensor = world.spawn_actor(world.get_blueprint_library().find("sensor.other.collision"), carla.Transform(), attach_to=ego)
    col_sensor.listen(lambda e: collisions.append({"frame": e.frame, "other": e.other_actor.type_id}))

    from data_agent import DataAgent
    from leaderboard.utils.route_manipulation import location_route_to_gps, _get_latlon_ref
    from collect_buffer import CollectBuffer as _CollectBuffer
    import numpy as np
    import random as _random

    # weather: only presets the Blender background layer can match (no fog / rain storms / night)
    _weathers = [getattr(carla.WeatherParameters, n) for n in MATCHABLE_WEATHERS]
    import zlib
    _wrng = _random.Random(args.seed * 1000003 + zlib.crc32(args.town.encode()))   # same weather for the same route, every run
    chosen_weather = _wrng.choice(MATCHABLE_WEATHERS)
    world.set_weather(getattr(carla.WeatherParameters, chosen_weather))

    def _shuffle(self):
        self.chosen_preset = chosen_weather
        self.weather_tmp = getattr(carla.WeatherParameters, chosen_weather)
        self._world.set_weather(self.weather_tmp)
        for vehicle in self._world.get_actors().filter("*vehicle*"):
            vehicle.set_light_state(carla.VehicleLightState.NONE)
    DataAgent.shuffle_weather = _shuffle

    class _TfBuffer(_CollectBuffer):
        """Also keeps each image's capture transform (needed to render the background from it)."""
        def _on(self, sid, data):
            super()._on(sid, data)
            if hasattr(data, "transform"):
                self.tf = getattr(self, "tf", {})
                self.tf[sid] = (data.frame, data.transform)

        def wait_frame(self, frame, ids, timeout=5.0):
            t0 = time.time()
            while time.time() - t0 < timeout:
                if all(self.latest.get(i, (None,))[0] == frame and self.tf.get(i, (None,))[0] == frame for i in ids):
                    return True
                time.sleep(0.002)
            return False

    compositor = None
    if args.background:
        import bg_assets
        from bg_composite import BackgroundCompositor, depth_bgra_to_m
        bg_dir = bg_assets.build(args.episode_dir)
        compositor = BackgroundCompositor(bg_dir, gpu=args.gpu)
    lidar_rng = np.random.default_rng(args.seed)

    conf_path = str(pathlib.Path(args.save_path).parent / args.town / "route")
    agent = DataAgent(conf_path, route_index=args.route_index)
    agent.setup(conf_path, route_index=args.route_index)
    # generated maps are residential: carla_garage lets the expert take junctions at up to 64 km/h
    agent.config.max_speed_in_junction = EXPERT_JUNCTION_KMH / 3.6
    world_plan = [(wp.transform, opt) for (wp, opt) in rep.route]
    lat_ref, lon_ref = _get_latlon_ref(world)
    agent.set_global_plan(location_route_to_gps(world_plan, lat_ref, lon_ref), world_plan)
    buf = _TfBuffer(world, ego, agent.sensors())
    buf.tf = {}

    dt = settings.fixed_delta_seconds
    brake = carla.VehicleControl(throttle=0.0, brake=1.0)
    step, stuck_since, moved, status, error = 0, None, False, "Completed", None
    composite_skips, weather_msg = 0, None
    t_wall = time.time()
    goal_s = rep.planned_end_s
    while step * dt < args.max_seconds:
        world.tick()
        CarlaDataProvider.on_carla_tick()
        t = step * dt
        rep.tick(ego, t)
        step += 1
        if not buf.ready():
            ego.apply_control(brake)
            continue
        frame = world.get_snapshot().frame
        if compositor is not None:
            saving = (agent.step + 1) % agent.config.data_save_freq == 0 if hasattr(agent, "config") else True
            cams = ["rgb", "depth", "rgb_augmented", "depth_augmented"] if saving else []
            if not buf.wait_frame(frame, cams + ["lidar"]):
                composite_skips += 1
                ego.apply_control(brake)
                continue
        inp = buf.build_input(frame)
        lid = inp.get("lidar")
        if lid is None or lid[1].shape[0] == 0:
            ego.apply_control(brake)
            continue
        if compositor is not None:
            if weather_msg is None:
                weather_msg = compositor.set_weather(world.get_weather())
            if saving:
                done = compositor.composite_cameras({
                    "rgb": (inp["rgb"][1], depth_bgra_to_m(inp["depth"][1]), buf.tf["rgb"][1],
                            inp["semantics"][1]),
                    "rgb_augmented": (inp["rgb_augmented"][1], depth_bgra_to_m(inp["depth_augmented"][1]),
                                      buf.tf["rgb_augmented"][1], inp["semantics_augmented"][1])})
                inp["rgb"] = (inp["rgb"][0], done["rgb"])
                inp["rgb_augmented"] = (inp["rgb_augmented"][0], done["rgb_augmented"])
            inp["lidar"] = (lid[0], compositor.composite_lidar(lid[1], buf.tf["lidar"][1], lidar_rng))
        try:
            ego.apply_control(agent.run_step(inp, t, sensors=None))
        except Exception as exc:
            status, error = "Failed - Agent crashed", f"{type(exc).__name__}: {exc}"
            break
        spd = buf._forward_speed()
        moved = moved or spd > 0.5
        if spd < 0.2 and moved:
            stuck_since = t if stuck_since is None else stuck_since
            if t - stuck_since > args.stuck_seconds:
                status = "Failed - Agent got blocked"
                break
        else:
            stuck_since = None
        if rep.ego_progress(ego.get_location()) >= goal_s:
            break
    progress = rep.ego_progress(ego.get_location())
    rc = max(0.0, min(1.0, progress / max(goal_s, 1e-6)))
    if status == "Completed" and rc < 0.95:
        status = "Failed - Route timeout"
    penalty = 0.6 ** len({c["other"] for c in collisions}) if collisions else 1.0
    score = 100.0 * rc * penalty
    if collisions and status == "Completed":
        status = "Failed"                               # carla_garage skips routes with status "Failed"

    route_dir = pathlib.Path(args.save_path) / f"{args.town}_Rep{args.repetition}_{args.route_index}"
    route_dir.mkdir(parents=True, exist_ok=True)
    results = {"scores": {"score_composed": score, "score_route": 100.0 * rc, "score_penalty": penalty},
               "num_infractions": len(collisions),
               "infractions": {"min_speed_infractions": [], "collisions": collisions},
               "status": status}
    with gzip.open(route_dir / "results.json.gz", "wt", encoding="utf-8") as f:
        json.dump(results, f, indent=1)
    n_frames = len(list((route_dir / "lidar").glob("*.laz"))) if (route_dir / "lidar").exists() else 0
    map_id = None
    if os.path.isfile(os.path.join(args.episode_dir, "episode.json")):
        map_id = json.load(open(os.path.join(args.episode_dir, "episode.json"))).get("map_id")
    summary = {"episode_dir": args.episode_dir, "map_id": map_id, "town": args.town, "status": status, "error": error,
               "route_completion": round(rc, 3), "collisions": collisions, "saved_frames": n_frames,
               "sim_seconds": round(step * dt, 1), "wall_seconds": round(time.time() - t_wall, 1),
               "route_length_m": round(rep.route_length, 1), "goal_m": round(goal_s, 1),
               "replayed_actors": n_actors, "replay_events": rep.events, "weather": chosen_weather,
               "background": None if compositor is None else {"bg_dir": compositor.bg_dir, "timing": compositor.timing,
                                                              "skipped_ticks": composite_skips, "sun": weather_msg}}
    json.dump(summary, open(route_dir / "collect_summary.json", "w"), indent=1)
    print("[collect_episode]", json.dumps({k: summary[k] for k in ("status", "route_completion", "saved_frames",
                                                                    "sim_seconds", "wall_seconds", "replayed_actors")}), flush=True)

    if compositor is not None:
        compositor.close()
    buf.destroy()
    col_sensor.destroy()
    rep.destroy()
    try:
        agent.destroy()
    except Exception:
        pass
    settings.synchronous_mode = False
    world.apply_settings(settings)


if __name__ == "__main__":
    main()
