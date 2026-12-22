"""Synthetic camera images for the perception and main-loop tests (no lab images yet).

Tiles are ivory rectangles with a phone-photo template (vision/templates/proto_phone,
the stand-in set) as their face, on a dark background:
  hand_image    webcam 1920 x 1080, the 17 positions on one horizontal line;
  center_image  TM camera 900 x 900 through the FAKE homography of
                config/dryrun_calib_fake.json (X = 230 + 0.6 u, Y = 510 - 0.6 v).
The geometry matches config/dryrun_example.json (tiles 24.7 x 32.8 mm) and the 11/26
row (pitch 35.80 mm). A `Scene` holds the table state; `SceneFrames` renders it on
every grab with the same calls as RosImageSource.
"""
import json
import math
import os
import time

import cv2
import numpy as np

from vision.tile_reader import load_templates

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEMPLATES = load_templates("vision/templates/proto_phone")
with open(os.path.join(ROOT, "config", "dryrun_calib_fake.json"), encoding="utf-8") as fp:
    H = np.array(json.load(fp)["H"], np.float64)
HINV = np.linalg.inv(H)

IVORY = (205, 222, 232)          # BGR, low saturation, high value
BG = (28, 26, 30)
TILE_W, TILE_H = 24.7, 32.8
FACE, MARGIN = (60, 80), 0.06

WEBCAM_SIZE = (1920, 1080)
ROW_U0, ROW_STEP, ROW_V = 200.0, 93.75, 540.0
ROW_POINTS = [[ROW_U0 + k * ROW_STEP, ROW_V] for k in range(17)]
PITCH_MM = 572.76 / 16
MM_PER_PX = PITCH_MM / ROW_STEP
T1, T17 = [455.26, 665.0], [50.26, 260.0]
CENTER_SIZE = (900, 900)


def tile_picture(label):
    fw, fh = FACE
    tw, th = int(round(fw / (1 - 2 * MARGIN))), int(round(fh / (1 - 2 * MARGIN)))
    t = np.full((th, tw, 3), IVORY, np.uint8)
    x0, y0 = (tw - fw) // 2, (th - fh) // 2
    t[y0:y0 + fh, x0:x0 + fw] = cv2.resize(TEMPLATES[label], (fw, fh))
    return t


def paste(canvas, quad, label):
    """Draw tile `label` with its corners TL, TR, BR, BL at `quad` (px)."""
    t = tile_picture(label)
    h, w = t.shape[:2]
    m = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]),
                                    np.float32(quad))
    size = (canvas.shape[1], canvas.shape[0])
    warped = cv2.warpPerspective(t, m, size, flags=cv2.INTER_AREA)
    mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), m, size)
    canvas[mask > 127] = warped[mask > 127]


def hand_image(row, offsets_mm=None):
    """`row`: {position: label}; `offsets_mm`: {position: mm along 1 -> 17}."""
    img = np.full((WEBCAM_SIZE[1], WEBCAM_SIZE[0], 3), BG, np.uint8)
    tw, th = TILE_W / MM_PER_PX, TILE_H / MM_PER_PX
    for pos, label in row.items():
        u = ROW_POINTS[pos - 1][0] + (offsets_mm or {}).get(pos, 0.0) / MM_PER_PX
        v = ROW_V
        paste(img, [[u - tw / 2, v - th / 2], [u + tw / 2, v - th / 2],
                    [u + tw / 2, v + th / 2], [u - tw / 2, v + th / 2]], label)
    return img


def to_px(x, y):
    p = HINV @ np.array([x, y, 1.0])
    return [p[0] / p[2], p[1] / p[2]]


def center_image(tiles, size=CENTER_SIZE):
    """`tiles`: list of (x, y, label, angle_deg) in robot mm; face-up tiles."""
    img = np.full((size[1], size[0], 3), BG, np.uint8)
    hw, hh = TILE_W / 2, TILE_H / 2
    for x, y, label, ang in tiles:
        c, s = math.cos(math.radians(ang)), math.sin(math.radians(ang))
        quad = []
        for dx, dy in ((-hw, hh), (hw, hh), (hw, -hh), (-hw, -hh)):   # top = +Y = image up
            quad.append(to_px(x + c * dx - s * dy, y + s * dx + c * dy))
        paste(img, quad, label)
    return img


class Scene:
    """Table state: hand row {pos: label}, offsets, center tiles [(x, y, label, angle)]."""

    def __init__(self, row, center=None, offsets=None):
        self.row = dict(row)
        self.center = list(center or [])
        self.offsets = dict(offsets or {})


class SceneFrames:
    """Renders the scene on every grab (same calls as RosImageSource)."""

    def __init__(self, scene, which):
        self.scene, self.which, self.topic, self.count = scene, which, which, 0

    @staticmethod
    def clock():
        return time.time()

    def frame_after(self, t_request, timeout_s):
        self.count += 1
        s = self.scene
        img = (hand_image(s.row, s.offsets) if self.which == "hand"
               else center_image(s.center))
        return img, 0.0, None


def face_geometry():
    """Exact front-face geometry of hand_image (tiles drawn at the box centres)."""
    from vision.face_geometry import FaceGeometry
    tw, th = TILE_W / MM_PER_PX, TILE_H / MM_PER_PX
    return FaceGeometry([tuple(p) for p in ROW_POINTS], [tw] * 17, (ROW_V - th / 2, 0.0),
                        (ROW_V + th / 2, 0.0), WEBCAM_SIZE, {"source": "synthetic"})


def session(date="2026-12-01"):
    """Session layout with the synthetic webcam points and face geometry."""
    from common import session_layout as sl
    d = sl.new_layout(T1, T17, sl.SPACED_PITCH_MM, date=date)
    d["webcam"] = {"image": "synthetic", "method": "synthetic", "size_px": list(WEBCAM_SIZE),
                   "points_px": ROW_POINTS, "face_geometry": face_geometry().as_dict()}
    return d
