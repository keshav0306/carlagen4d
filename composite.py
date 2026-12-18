"""
composite.py
============
Depth-aware compositing: paste the Blender-rendered asset onto the CARLA RGB
image only where the asset is NOT occluded by CARLA foreground geometry.

Algorithm
─────────
1. Load carla_rgb.png          – the background scene (H×W×3 uint8)
2. Load carla_depth_m.npy      – CARLA depth in metres  (H×W float32)
3. Load blender_asset*.png     – asset RGBA over black   (H×W×4 uint8)
4. Load blender_depth*.exr     – asset Z in metres       (H×W float32)
5. For each pixel:
     if asset_alpha[y,x] > threshold:
         if blender_depth[y,x] <= carla_depth[y,x] + epsilon:
             # asset is in front of (or at) CARLA geometry → visible
             composite[y,x] = alpha_blend(asset_rgba, carla_rgb)
         else:
             # asset is behind CARLA geometry → occluded, keep CARLA pixel
             composite[y,x] = carla_rgb[y,x]
     else:
         composite[y,x] = carla_rgb[y,x]
6. Save output_composite.png.

Occlusion margin (epsilon)
──────────────────────────
A small epsilon (~0.05 m) is added to the comparison threshold to avoid
z-fighting artefacts where the asset sits exactly on the road surface.

Depth alignment note
────────────────────
Blender Z-depth (from the EXR) is the *perpendicular* distance from the
camera plane (not ray-length / Euclidean distance).
CARLA's depth sensor also encodes perpendicular Z-depth (the encoded value
is the distance along the camera's optical axis, not the ray length).
So no correction is needed here – both depths are comparable directly.

Usage
─────
    python composite.py --output-dir output [--epsilon 0.05] [--alpha-thresh 10]

Requirements: pip install numpy Pillow OpenEXR (or use imageio[freeimage])
"""

import argparse, glob, os, sys
import numpy as np

try:
    from PIL import Image
except ImportError:
    sys.exit("Pillow not found: pip install Pillow")

# OpenEXR reading – try two back-ends
def load_exr_depth(path: str) -> np.ndarray:
    """
    Return float32 (H×W) depth array from the multilayer EXR written by Blender.

    Blender's OPEN_EXR_MULTILAYER compositor output names channels with the
    slot path as a prefix.  When the slot is named "blender_depth" the depth
    value (wired from CombineXYZ.X) appears under the key "blender_depth.X".
    Fallback keys are tried for robustness across Blender versions.
    """
    # ── priority channel names produced by our compositor node setup ──────────
    # OPEN_EXR_MULTILAYER: "<slot_name>.<component>"
    # The slot was named "blender_depth", depth was wired to X of CombineXYZ.
    MULTILAYER_KEYS = [
        "blender_depth.X",   # primary: our slot name + X component
        "blender_depth.R",   # some Blender builds use R instead of X
        "RenderLayer.Depth", # older Blender default slot name
        "Depth",             # single-layer fallback
    ]
    SCALAR_KEYS = ["Z", "V", "R", "G", "B", "Y"]

    # ── Back-end 1: OpenEXR + Imath (most reliable for multilayer) ───────────
    try:
        import OpenEXR, Imath
        exr = OpenEXR.InputFile(path)
        hdr = exr.header()
        dw  = hdr["dataWindow"]
        W   = dw.max.x - dw.min.x + 1
        H   = dw.max.y - dw.min.y + 1
        pt  = Imath.PixelType(Imath.PixelType.FLOAT)
        channels = hdr["channels"]

        # Try known multilayer key names first, then any scalar key
        for key in MULTILAYER_KEYS + SCALAR_KEYS:
            if key in channels:
                raw = exr.channel(key, pt)
                print(f"[composite] EXR: reading channel '{key}' via OpenEXR")
                return np.frombuffer(raw, dtype=np.float32).reshape(H, W)

        # Last resort: just take the first available channel
        first_key = next(iter(channels))
        print(f"[composite] EXR: falling back to first channel '{first_key}'")
        raw = exr.channel(first_key, pt)
        return np.frombuffer(raw, dtype=np.float32).reshape(H, W)
    except ImportError:
        pass
    except Exception as e:
        print(f"[composite] OpenEXR back-end failed ({e}), trying next …")

    # ── Back-end 2: imageio (works with freeimage plugin) ────────────────────
    try:
        import imageio
        # imageio reads multilayer EXR as a dict-like object in v3+
        try:
            import imageio.v3 as iio3
            arr = iio3.imread(path, plugin="EXR-FI")
            if isinstance(arr, dict):
                for key in MULTILAYER_KEYS + SCALAR_KEYS:
                    if key in arr:
                        print(f"[composite] EXR: reading channel '{key}' via imageio v3")
                        return arr[key].astype(np.float32)
                arr = next(iter(arr.values()))
            if arr.ndim == 3:
                arr = arr[:, :, 0]
            return arr.astype(np.float32)
        except Exception:
            pass

        # imageio v2 fallback
        arr = np.array(imageio.imread(path))
        if arr.ndim == 3:
            arr = arr[:, :, 0]
        return arr.astype(np.float32)
    except ImportError:
        pass
    except Exception as e:
        print(f"[composite] imageio back-end failed ({e}), trying next …")

    # ── Back-end 3: OpenCV (reads first channel of multilayer as BGR) ─────────
    try:
        import cv2
        arr = cv2.imread(path, cv2.IMREAD_ANYCOLOR | cv2.IMREAD_ANYDEPTH)
        if arr is None:
            raise RuntimeError(f"cv2 returned None for {path}")
        if arr.ndim == 3:
            # multilayer → cv2 stacks channels; X (our depth) is first in BGR
            arr = arr[:, :, 0]
        print("[composite] EXR: read via OpenCV (channel 0)")
        return arr.astype(np.float32)
    except ImportError:
        pass
    except Exception as e:
        print(f"[composite] cv2 back-end failed ({e})")

    sys.exit(
        "Cannot read EXR file. Install one of:\n"
        "  pip install OpenEXR          (recommended)\n"
        "  pip install imageio[freeimage]\n"
        "  pip install opencv-python"
    )


def load_exr_depth_optional(path):
    """Like load_exr_depth but returns None instead of exiting on failure."""
    if not path or not os.path.isfile(path):
        return None
    try:
        depth = load_exr_depth(path)
        valid = np.isfinite(depth) & (depth > 0.0)
        if not np.any(valid):
            raise ValueError(f"EXR contains no positive finite depth values: {path}")
        return depth
    except SystemExit as exc:
        raise RuntimeError(f"Could not read asset depth EXR: {path}") from exc
    except Exception as exc:
        raise RuntimeError(f"Invalid asset depth EXR {path}: {exc}") from exc


def find_file(directory: str, pattern: str) -> str:
    """Find a single file matching a glob pattern; error if not found."""
    matches = sorted(glob.glob(os.path.join(directory, pattern)))
    if not matches:
        sys.exit(f"[composite] Could not find '{pattern}' in {directory}")
    if len(matches) > 1:
        print(f"[composite] Multiple matches for '{pattern}', using {matches[-1]}")
    return matches[-1]


def alpha_blend(fg_rgba: np.ndarray, bg_rgb: np.ndarray,
                alpha: np.ndarray) -> np.ndarray:
    """
    Alpha-composite fg over bg.
    fg_rgba : (H,W,4) uint8
    bg_rgb  : (H,W,3) uint8
    alpha   : (H,W)   float32 in [0,1]
    Returns : (H,W,3) uint8
    """
    fg  = fg_rgba[:, :, :3].astype(np.float32) / 255.0
    bg  = bg_rgb.astype(np.float32) / 255.0
    a   = alpha[:, :, np.newaxis]
    out = fg * a + bg * (1.0 - a)
    return (out * 255.0).clip(0, 255).astype(np.uint8)


def fill_mesh_seams(rgb, depth, log=print, max_gap_px=None, only=None):
    """Fill thin see-through gaps in CARLA's generated road mesh.

    A sky pixel (depth ~1000 m) counts as a seam when CARLA geometry lies within
    ``max_gap_px`` of it on both sides along a row or a column. Seams close to the camera are
    several pixels wide, so the gap width allowed grows towards the bottom of the image."""
    import cv2
    H, W = depth.shape[:2]
    sky = depth > 990.0
    if not sky.any() or sky.all():
        return rgb, depth
    geom = (~sky).astype(np.uint8)
    seam = np.zeros_like(sky)
    max_gap = int(max_gap_px or os.environ.get("COMPOSITE_SEAM_PX", "24"))
    # process in horizontal bands with a kernel that grows with image row (perspective)
    bands = 8
    for bi in range(bands):
        y0, y1 = H * bi // bands, H * (bi + 1) // bands
        k = max(3, int(round(3 + (max_gap - 3) * (bi + 1) / bands)) | 1)
        lo, hi = max(0, y0 - k), min(H, y1 + k)
        g = geom[lo:hi]
        closed = np.zeros_like(g)
        for kern in (np.ones((1, k), np.uint8), np.ones((k, 1), np.uint8)):
            closed |= cv2.morphologyEx(g, cv2.MORPH_CLOSE, kern)
        seam[y0:y1] = (closed[y0 - lo:y0 - lo + (y1 - y0)] > 0) & sky[y0:y1]
    if only is not None:
        seam &= only
    n = int(seam.sum())
    if not n:
        return rgb, depth
    m = seam.astype(np.uint8) * 255
    rgb = cv2.inpaint(np.ascontiguousarray(rgb), m, 3, cv2.INPAINT_TELEA)
    d = depth.copy()
    d_src = np.where(sky, np.float32(1e6), depth).astype(np.float32)
    grown = d_src.copy()
    for _ in range(max(1, max_gap // 2)):          # nearest-geometry depth, grown into the seam
        grown = np.where(grown >= 1e6, cv2.erode(grown, np.ones((3, 3), np.uint8)), grown)
        if not (grown[seam] >= 1e6).any():
            break
    d[seam] = np.where(grown[seam] < 1e6, grown[seam], depth[seam])
    log(f"[composite] filled {n} mesh-seam pixel(s)")
    return rgb, d


def composite_dir(d, epsilon=0.05, alpha_thresh=10, save_debug=True, quiet=False):
    """Composite one frame whose inputs live in directory ``d``.

    Expects ``carla_rgb.png``, ``carla_depth_m.npy`` and ``blender_asset*.png``
    (plus optional ``blender_depth*.exr``) inside ``d``; writes
    ``output_composite.png`` into ``d``. Safe to call repeatedly in-process
    (used by the decoupled batch renderer).
    """
    def _log(*a):
        if not quiet:
            print(*a)

    # ── load inputs ───────────────────────────────────────────────────────────
    carla_rgb_path   = find_file(d, "carla_rgb.png")
    carla_depth_path = find_file(d, "carla_depth_m.npy")
    asset_rgba_path  = find_file(d, "blender_asset*.png")

    _log(f"[composite] Loading CARLA RGB  : {carla_rgb_path}")
    carla_rgb = np.array(Image.open(carla_rgb_path).convert("RGB"))
    H, W = carla_rgb.shape[:2]

    _log(f"[composite] Loading CARLA depth: {carla_depth_path}")
    carla_depth = np.load(carla_depth_path).astype(np.float32)

    _log(f"[composite] Loading asset RGBA : {asset_rgba_path}")
    asset_rgba = np.array(Image.open(asset_rgba_path).convert("RGBA"))

    # Asset (Blender) depth is OPTIONAL — on systems without an EXR reader we
    # fall back to CARLA-depth-only occlusion.
    asset_depth_path = None
    for pat in ("blender_depth*.exr", "*.exr"):
        matches = sorted(glob.glob(os.path.join(d, pat)))
        # Never reach into the parent directory: a stale EXR from a previous
        # view (e.g. town_overview_oblique0001.exr) would be loaded as this
        # view's asset depth and corrupt the occlusion mask.
        matches = [m for m in matches if os.path.dirname(os.path.abspath(m)) == os.path.abspath(d)]
        if matches:
            asset_depth_path = matches[-1]
            break
    _log(f"[composite] Loading asset depth: {asset_depth_path}")
    asset_depth = load_exr_depth_optional(asset_depth_path)
    have_asset_depth = asset_depth is not None

    # ── sanity-check dimensions ───────────────────────────────────────────────
    check_list = [("carla_depth", carla_depth), ("asset_rgba", asset_rgba)]
    if have_asset_depth:
        check_list.append(("asset_depth", asset_depth))
    for name, arr in check_list:
        if arr.shape[:2] != (H, W):
            _log(f"[composite] Warning: {name} shape {arr.shape[:2]} "
                 f"does not match {(H,W)}. Resizing …")
            from PIL import Image as PILImage
            img = PILImage.fromarray(arr if arr.ndim == 2 else arr)
            arr = np.array(img.resize((W, H), PILImage.LANCZOS))
            if name == "carla_depth": carla_depth = arr.astype(np.float32)
            elif name == "asset_rgba": asset_rgba = arr
            elif name == "asset_depth": asset_depth = arr.astype(np.float32)

    # ── build occlusion mask ──────────────────────────────────────────────────
    asset_alpha_raw = asset_rgba[:, :, 3].astype(np.float32)
    asset_active    = asset_alpha_raw > alpha_thresh

    # CARLA's OpenDRIVE mesh leaves hairline gaps between lanes (e.g. between a driving lane
    # and a raised sidewalk); the sky shows through them as light-blue lines along the road.
    # Fill sky pixels enclosed by CARLA geometry from their neighbours, in RGB and depth.
    # Only where Blender drew nothing: elsewhere the Blender layer already covers the sky
    # pixel, and a filled-in road depth there could wrongly hide ground between two roads.
    carla_rgb, carla_depth = fill_mesh_seams(carla_rgb, carla_depth, _log,
                                             only=asset_rgba[:, :, 3] <= alpha_thresh)

    # CARLA depth of 1000 m means "sky / no geometry"
    carla_depth_safe = carla_depth.copy()
    carla_depth_safe = np.where(carla_depth_safe > 990.0, 1e6, carla_depth_safe)

    if have_asset_depth:
        asset_depth_clamped = np.where(
            np.isfinite(asset_depth), asset_depth, 1e6
        ).astype(np.float32)
        visible_mask = (
            asset_active &
            (asset_depth_clamped <= carla_depth_safe + epsilon)
        )
    else:
        NEAR_M = float(os.environ.get("COMPOSITE_NEAR_M", "12.0"))
        visible_mask = asset_active & (carla_depth_safe > NEAR_M)
        asset_depth_clamped = np.full((H, W), 1e6, dtype=np.float32)

    _log(f"[composite] Visible asset pixels: "
         f"{int(visible_mask.sum())} / {int(asset_active.sum())} active "
         f"(asset_depth={'yes' if have_asset_depth else 'no'})")

    # ── composite ─────────────────────────────────────────────────────────────
    alpha_norm = (asset_alpha_raw / 255.0) * visible_mask.astype(np.float32)
    composite  = alpha_blend(asset_rgba, carla_rgb, alpha_norm)

    # ── save ──────────────────────────────────────────────────────────────────
    out_path = os.path.join(d, "output_composite.png")
    Image.fromarray(composite).save(out_path)
    _log(f"[composite] Composite saved → {out_path}")

    if save_debug:
        mask_img = Image.fromarray((visible_mask * 255).astype(np.uint8))
        mask_img.save(os.path.join(d, "debug_visible_mask.png"))
        carla_vis  = (np.clip(carla_depth_safe,  0, 100) / 100 * 255).astype(np.uint8)
        asset_vis  = (np.clip(asset_depth_clamped, 0, 100) / 100 * 255).astype(np.uint8)
        Image.fromarray(carla_vis).save(os.path.join(d, "debug_carla_depth_vis.png"))
        Image.fromarray(asset_vis).save(os.path.join(d, "debug_asset_depth_vis.png"))
        _log("[composite] Debug masks saved.")

    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir",   default="output")
    ap.add_argument("--epsilon",      default=0.05, type=float,
                    help="Depth margin in metres to avoid z-fighting")
    ap.add_argument("--alpha-thresh", default=10,   type=int,
                    help="Alpha channel threshold (0-255) to consider asset pixel active")
    args = ap.parse_args()
    composite_dir(args.output_dir, epsilon=args.epsilon,
                  alpha_thresh=args.alpha_thresh, save_debug=True, quiet=False)


if __name__ == "__main__":
    main()