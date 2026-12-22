"""Find touching ivory tiles in a photo and cut out their faces (vision prototype).

Method (works on the team's phone photo data/photos/Mahjong.jpg):
1. ivory mask: low saturation and high value in HSV;
2. gaps between touching tiles are thin dark lines: black-hat filter, then a
   morphological opening with long line kernels keeps only lines longer than
   any printed symbol (vertical gaps are one tile high, row gaps run across
   many tiles);
3. ivory minus gaps -> connected components -> keep tile-sized boxes;
4. group the boxes into rows (by centre y) and sort each row by x.

Known limit: the working parameter range is narrow (gap threshold 6 works,
8 already merges / splits tiles), partly because the rows are tilted in the
photo. On the robot, tile positions come from the known table layout and the
calibration, not from free segmentation.
"""
from __future__ import annotations

from typing import List, Sequence, Tuple

import cv2
import numpy as np

from common.config import Config

Box = Tuple[int, int, int, int]          # x, y, w, h in pixels

PROTO_KEYS = [
    "vision_proto.ivory_s_max", "vision_proto.ivory_v_min",
    "vision_proto.blackhat_kernel_px", "vision_proto.gap_threshold",
    "vision_proto.gap_vertical_px", "vision_proto.gap_horizontal_px",
    "vision_proto.tile_w_range_px", "vision_proto.tile_h_range_px",
    "vision_proto.face_margin", "vision_proto.face_size_px",
]


class SegmentParams:
    def __init__(self, cfg: Config):
        cfg.require(PROTO_KEYS)
        g = lambda k, t=float: cfg.get("vision_proto." + k, t)
        self.s_max = g("ivory_s_max", int)
        self.v_min = g("ivory_v_min", int)
        self.bh_kernel = g("blackhat_kernel_px", int)
        self.gap_thr = g("gap_threshold", (int, float))
        self.gap_v = g("gap_vertical_px", int)
        self.gap_h = g("gap_horizontal_px", int)
        self.w_range = cfg.get_vector("vision_proto.tile_w_range_px", 2)
        self.h_range = cfg.get_vector("vision_proto.tile_h_range_px", 2)
        self.margin = g("face_margin")
        w, h = cfg.get_vector("vision_proto.face_size_px", 2)
        self.face_size = (int(w), int(h))


def gap_mask(img: np.ndarray, p: SegmentParams) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (p.bh_kernel, p.bh_kernel))
    bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, k)
    dark = (bh > p.gap_thr).astype(np.uint8) * 255
    v = cv2.morphologyEx(dark, cv2.MORPH_OPEN,
                         cv2.getStructuringElement(cv2.MORPH_RECT, (1, p.gap_v)))
    h = cv2.morphologyEx(dark, cv2.MORPH_OPEN,
                         cv2.getStructuringElement(cv2.MORPH_RECT, (p.gap_h, 1)))
    return cv2.dilate(v | h, np.ones((3, 3), np.uint8))


def find_tiles(img: np.ndarray, p: SegmentParams) -> List[Box]:
    """Tile-sized boxes of ivory regions separated by gap lines."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    ivory = ((hsv[..., 1] < p.s_max) & (hsv[..., 2] > p.v_min)).astype(np.uint8) * 255
    tiles = cv2.bitwise_and(ivory, cv2.bitwise_not(gap_mask(img, p)))
    tiles = cv2.morphologyEx(tiles, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    _, _, stats, _ = cv2.connectedComponentsWithStats(tiles)
    boxes = []
    for x, y, w, h, _ in stats[1:]:
        if p.w_range[0] <= w <= p.w_range[1] and p.h_range[0] <= h <= p.h_range[1]:
            boxes.append((int(x), int(y), int(w), int(h)))
    return boxes


def group_rows(boxes: Sequence[Box]) -> List[List[Box]]:
    """Rows top to bottom, each sorted left to right.

    A new row starts when a box centre is more than half a tile height below
    the previous one (rows may be tilted a little).
    """
    if not boxes:
        return []
    by_y = sorted(boxes, key=lambda b: b[1] + b[3] / 2)
    med_h = float(np.median([b[3] for b in boxes]))
    rows: List[List[Box]] = [[by_y[0]]]
    for b in by_y[1:]:
        prev = rows[-1][-1]
        if (b[1] + b[3] / 2) - (prev[1] + prev[3] / 2) > med_h / 2:
            rows.append([b])
        else:
            rows[-1].append(b)
    return [sorted(r, key=lambda b: b[0]) for r in rows]


def crop_face(img: np.ndarray, box: Box, p: SegmentParams,
              extra_px: int = 0) -> np.ndarray:
    """Inner part of the tile face, resized to face_size (+ extra_px border on each side).

    The border lets template matching search small shifts.
    """
    x, y, w, h = box
    mx, my = int(round(w * p.margin)), int(round(h * p.margin))
    x0, y0, x1, y1 = x + mx, y + my, x + w - mx, y + h - my
    fw, fh = p.face_size
    if extra_px:
        sx, sy = (x1 - x0) / fw, (y1 - y0) / fh
        x0 -= int(round(extra_px * sx))
        x1 += int(round(extra_px * sx))
        y0 -= int(round(extra_px * sy))
        y1 += int(round(extra_px * sy))
    H, W = img.shape[:2]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    return cv2.resize(img[y0:y1, x0:x1], (fw + 2 * extra_px, fh + 2 * extra_px),
                      interpolation=cv2.INTER_AREA)


# Layout of data/photos/Mahjong.jpg, as tile indices.
# Row 4: 中 發 白 東 西 南 北 春 夏; row 5: 梅 蘭 菊 竹 秋 冬.
# Flowers: 34-37 = 春 夏 秋 冬, 38-41 = 梅 蘭 菊 竹.
PHOTO_LAYOUT = [
    list(range(9, 18)),                        # 筒 1-9
    list(range(18, 27)),                       # 條 1-9
    list(range(0, 9)),                         # 萬 1-9
    [31, 32, 33, 27, 29, 28, 30, 34, 35],      # 中 發 白 東 西 南 北 春 夏
    [38, 39, 40, 41, 36, 37],                  # 梅 蘭 菊 竹 秋 冬
]


def label_photo_tiles(rows: List[List[Box]]) -> List[Tuple[int, Box]]:
    """Attach tile indices from the known layout. Raises if the row sizes differ."""
    sizes = [len(r) for r in rows]
    want = [len(r) for r in PHOTO_LAYOUT]
    if sizes != want:
        raise ValueError("found rows of %s tiles, layout expects %s" % (sizes, want))
    return [(t, b) for row, labels in zip(rows, PHOTO_LAYOUT) for t, b in zip(labels, row)]
