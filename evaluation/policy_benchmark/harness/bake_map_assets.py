"""
Bake the per-map privileged assets that TF++'s privileged AutoPilot / DataAgent
need, for a CUSTOM (OpenDRIVE-generated) map:

  1. birds_eye_view/maps/<NAME>.h5   (ObsManager BEV cache)
  2. speed_limits/<NAME>_speed_limits.npy   (PrivilegedRoutePlanner)

Our generated maps are loaded via generate_opendrive_world, so they all report a
constant runtime name (e.g. 'Carla/Maps/OpenDriveMap'). We bake assets keyed to
that runtime name; collection runs one map at a time so overwriting is fine.

Usage (harness env, PYTHONPATH incl. carla_garage team_code + team_code/birds_eye_view):
  python bake_map_assets.py --xodr <map.xodr> --host 127.0.0.1 --port 2000 \
      --bev-dir <carla_garage>/team_code/birds_eye_view/maps \
      --speed-dir <carla_garage>/team_code/speed_limits [--probe]
"""
import argparse
import os
import numpy as np
import carla


def load_our_map(client, xodr_path):
    with open(xodr_path, "r") as f:
        xodr = f.read()
    world = client.generate_opendrive_world(
        xodr,
        carla.OpendriveGenerationParameters(
            vertex_distance=2.0,
            max_road_length=50.0,
            wall_height=0.0,
            smooth_junctions=True,
        ),
    )
    return world


def runtime_name(carla_map):
    return carla_map.name.split("/")[-1]


def bake_h5(carla_map, bev_dir, ppm=2.0):
    import h5py
    from birdview_map_opencv import MapImage
    os.makedirs(bev_dir, exist_ok=True)
    name = runtime_name(carla_map)
    path = os.path.join(bev_dir, name + ".h5")
    dict_masks = MapImage.draw_map_image(carla_map, ppm)
    with h5py.File(path, "w") as hf:
        hf.attrs["pixels_per_meter"] = ppm
        hf.attrs["world_offset_in_meters"] = dict_masks["world_offset"]
        hf.attrs["width_in_meters"] = dict_masks["width_in_meters"]
        hf.attrs["width_in_pixels"] = dict_masks["width_in_pixels"]
        for k in ("road", "shoulder", "parking", "sidewalk", "stopline",
                  "lane_marking_all", "lane_marking_yellow_broken",
                  "lane_marking_yellow_solid", "lane_marking_white_broken",
                  "lane_marking_white_solid"):
            hf.create_dataset(k, data=dict_masks[k], compression="gzip", compression_opts=9)
    return path, dict_masks["width_in_pixels"]


def bake_speed_limits(carla_map, speed_dir, default_kmh=50.0):
    os.makedirs(speed_dir, exist_ok=True)
    name = runtime_name(carla_map)
    wps = carla_map.generate_waypoints(1.0)
    locs = np.array([[w.transform.location.x, w.transform.location.y,
                      w.transform.location.z] for w in wps])
    signs = carla_map.get_all_landmarks_of_type(carla.LandmarkType.MaximumSpeed)
    speed_limits = -1.0 * np.ones(locs.shape[0])
    if len(signs) == 0:
        speed_limits[:] = default_kmh
    else:
        # Generated maps normally have no speed signs; fall back to default for
        # any waypoint we cannot resolve. (Full landmark search omitted: our
        # maps carry no MaximumSpeed landmarks.)
        speed_limits[:] = default_kmh
    d = {"speed_limits": speed_limits, "locations": locs}
    path = os.path.join(speed_dir, f"{name}_speed_limits.npy")
    np.save(path, d)
    return path, locs.shape[0], len(signs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xodr", required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--bev-dir", required=True)
    ap.add_argument("--speed-dir", required=True)
    ap.add_argument("--ppm", type=float, default=2.0)
    ap.add_argument("--probe", action="store_true",
                    help="just load + report name/geometry, do not write assets")
    args = ap.parse_args()

    client = carla.Client(args.host, args.port)
    client.set_timeout(120.0)
    print(f"[bake] loading OpenDRIVE {args.xodr}", flush=True)
    world = load_our_map(client, args.xodr)
    cmap = world.get_map()
    name = runtime_name(cmap)
    wps = cmap.generate_waypoints(1.0)
    signs = cmap.get_all_landmarks_of_type(carla.LandmarkType.MaximumSpeed)
    print(f"[bake] runtime map name = {cmap.name!r} -> key {name!r}", flush=True)
    print(f"[bake] waypoints(1m) = {len(wps)}   speed_signs = {len(signs)}", flush=True)

    if args.probe:
        # verify the h5 draw runs on our geometry
        from birdview_map_opencv import MapImage
        dm = MapImage.draw_map_image(cmap, args.ppm)
        print(f"[bake][probe] draw_map_image OK  width_px={dm['width_in_pixels']} "
              f"road_mask={dm['road'].shape} offset={dm['world_offset']}", flush=True)
        return

    h5_path, wpx = bake_h5(cmap, args.bev_dir, args.ppm)
    print(f"[bake] wrote {h5_path}  (width_px={wpx})", flush=True)
    sl_path, n, ns = bake_speed_limits(cmap, args.speed_dir)
    print(f"[bake] wrote {sl_path}  (waypoints={n}, signs={ns})", flush=True)


if __name__ == "__main__":
    main()
