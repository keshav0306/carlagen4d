"""Is the ego on the drivable surface?

"Off the map" is better decided against the road itself than against distance from the route:
an agent can be 30 m from its route and still on a road, and it can be 5 m from its route and
already on grass. Every episode stores the map's own road raster, so the test is exact and needs
no simulator.

The mask is grown by GROW_M before testing. A vehicle is about 2 m wide and the raster is a
centre-line-derived road surface, so a car correctly straddling a lane edge, or crossing the
small gap some junctions leave between arms, would otherwise read as off-road for a sample or
two. Requiring MIN_OFF consecutive off-road samples covers the rest.
"""
import numpy as np

GROW_M = 1.5
MIN_OFF = 2          # consecutive samples (states are logged every 0.5 s)


def road_test(h5_path):
    """Return f(xy Nx2) -> bool array, True where the point is on the drivable surface."""
    import h5py
    from scipy.ndimage import maximum_filter
    with h5py.File(h5_path, "r") as f:
        ppm = float(f.attrs["pixels_per_meter"])
        ox, oy = [float(v) for v in f.attrs["world_offset_in_meters"]]
        road = f["road"][:] > 0
        for extra in ("parking", "shoulder"):        # still drivable surface, not terrain
            if extra in f:
                road |= f[extra][:] > 0
    k = int(round(GROW_M * ppm))
    if k > 0:
        # binary dilation by a (2k+1)^2 square, as a separable max filter (identical result, much faster)
        road = maximum_filter(road.astype(np.uint8), size=2 * k + 1, mode="constant", cval=0) > 0
    h, w = road.shape

    def on(xy):
        c = np.floor((xy[:, 0] - ox) * ppm).astype(int)
        r = np.floor((xy[:, 1] - oy) * ppm).astype(int)
        ok = (c >= 0) & (c < w) & (r >= 0) & (r < h)   # outside the raster is off the map
        out = np.zeros(len(xy), bool)
        out[ok] = road[r[ok], c[ok]]
        return out

    return on


def raster_matches_route(route, on, min_frac=0.9):
    """Is this raster actually the map this episode ran on?

    At least one episode was found with a raster baked from a different town: the window and the
    road density both differed from its siblings, and every ego position read as off-road. The
    route is by construction on the road, so if the route itself does not lie on the raster the
    raster is the wrong one and no off-road judgement can be made from it.
    """
    return float(on(route).mean()) >= min_frac


def cut_off_road(xy, on):
    """Index of the first sample that begins a run of MIN_OFF off-road samples, else None."""
    off = ~on(xy)
    if not off.any():
        return None
    run = 0
    for i, o in enumerate(off):
        run = run + 1 if o else 0
        if run >= MIN_OFF:
            return i - MIN_OFF + 1
    return None
