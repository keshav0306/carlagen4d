"""Colouring of BEV class maps for visualisations (classes as in the camera-to-BEV target)."""
import cv2
import numpy as np

IGNORE = 255
PAL = np.array([[0, 0, 0], [110, 110, 110], [200, 200, 200], [0, 255, 255], [157, 234, 50],
                [0, 160, 160], [0, 255, 0], [0, 255, 255], [0, 0, 255], [30, 170, 250], [0, 255, 0]], np.uint8)
LEGEND = [('road', (110, 110, 110)), ('sidewalk', (200, 200, 200)), ('lane solid', (0, 255, 255)),
          ('lane broken', (157, 234, 50)), ('vehicle', (30, 170, 250)), ('walker/TL green', (0, 255, 0)),
          ('TL red', (0, 0, 255)), ('IGNORE', (255, 0, 255)), ('ego (not a class)', (255, 255, 255))]


def col(x):
    o = np.zeros(x.shape + (3,), np.uint8)
    for c in np.unique(x):
        o[x == c] = (255, 0, 255) if c == IGNORE else (PAL[c] if c < len(PAL) else (255, 255, 255))
    return o


def ego_marker(img, centre):
    """Draw the (unlabelled) ego vehicle: a white arrow at the bottom centre, or at the centre."""
    h, w = img.shape[:2]
    cx, cy = (w // 2, h // 2) if centre else (w // 2, h - 8)
    tri = np.array([[cx, cy - 22], [cx - 11, cy + 4], [cx + 11, cy + 4]])
    cv2.drawContours(img, [tri], -1, (255, 255, 255), -1)
    cv2.drawContours(img, [tri], -1, (0, 0, 0), 1)
    return img


def legend_bar(width):
    bar = np.full((28, width, 3), 255, np.uint8)
    x = 8
    for name, c in LEGEND:
        cv2.rectangle(bar, (x, 8), (x + 16, 22), c, -1)
        cv2.rectangle(bar, (x, 8), (x + 16, 22), (0, 0, 0), 1)
        cv2.putText(bar, name, (x + 21, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1)
        x += 30 + 8 * len(name)
    return bar
