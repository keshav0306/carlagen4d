"""Stack the simulator clip above its translated version (one column = one frame before and after), and
optionally typeset a caption into the result, for videos and figures.

    python side_by_side.py --top <dir>/rgb.mp4 --bottom <transfer out>/<name>.mp4 --out <name>_rgb_vs_transfer.mp4 \
        [--caption "The ego vehicle takes a right on a T junction"] [--frames-dir <dir for PNG frames>]
"""
import argparse
import os

import cv2
import numpy as np


def read(path):
    c = cv2.VideoCapture(path)
    fps = c.get(cv2.CAP_PROP_FPS) or 29.0
    frames = []
    while True:
        ok, f = c.read()
        if not ok:
            break
        frames.append(f)
    return frames, fps


def caption(img, text, rel_y=0.85, scale=1.0):
    """Centred caption on a translucent dark box."""
    h, w = img.shape[:2]
    font, th = cv2.FONT_HERSHEY_SIMPLEX, max(1, int(2 * scale))
    (tw, tht), _ = cv2.getTextSize(text, font, scale, th)
    x, y = (w - tw) // 2, int(h * rel_y)
    ov = img.copy()
    cv2.rectangle(ov, (x - 20, y - tht - 14), (x + tw + 20, y + 14), (16, 12, 10), -1)
    img = cv2.addWeighted(ov, 0.7, img, 0.3, 0)
    cv2.putText(img, text, (x, y), font, scale, (249, 245, 242), th, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--top", required=True, help="simulator clip")
    ap.add_argument("--bottom", required=True, help="translated clip")
    ap.add_argument("--out", required=True)
    ap.add_argument("--caption", default=None)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--frames-dir", default=None, help="also write every frame as PNG here")
    a = ap.parse_args()
    top, fps = read(a.top)
    bot, _ = read(a.bottom)
    n = min(len(top), len(bot))
    if n == 0:
        raise SystemExit("empty input clip")

    def fit(f):
        return cv2.resize(f, (a.width, int(round(f.shape[0] * a.width / f.shape[1]))), interpolation=cv2.INTER_AREA)

    first = np.vstack([fit(top[0]), fit(bot[0])])
    vw = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (first.shape[1], first.shape[0]))
    if a.frames_dir:
        os.makedirs(a.frames_dir, exist_ok=True)
    for i in range(n):
        f = np.vstack([fit(top[i]), fit(bot[i])])
        if a.caption:
            f = caption(f, a.caption)
        vw.write(f)
        if a.frames_dir:
            cv2.imwrite(os.path.join(a.frames_dir, f"{i:04d}.png"), f)
    vw.release()
    print(f"wrote {a.out} ({n} frames)")


if __name__ == "__main__":
    main()
