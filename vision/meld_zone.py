"""Other seats' melds, read by the TM camera at robot.photo_pose (12/16).

EXPERIMENTAL, behind vision.auto_center.meld_zones (default false); offline only, tested with
real tile crops pasted into the 12/15 images, not yet with real melds.

The other seats lay their melds flat, touching the inner side of their own wall. When a known
discard has left the table (app/auto_center.py), `read_meld` looks for exactly three new
face-up tiles side by side at one wall. One of them must be the taken discard, and the three
must be a pong or a chow; the other two are the tiles to count as seen. Anything else gives
None with the reason: nothing is guessed. info["seat"] = whose wall (tools/meld_check.py).
"""
from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from vision.tm_discard import DiscardDetector, new_light

TILE_W, TILE_H = 24.7, 33.0               # mm, a tile lying on its back
TOL = 0.18                                # relative size tolerance (parallax near the edges)
BAND_MM = 10.0                            # tile centre at most this far out of the wall mask
GROUP_MM = 2 * TILE_W + 15.0              # the outer two tile centres at most this far apart
MIN_SCORE, MIN_MARGIN = 0.53, 0.075       # as vision/tm_discard.measure


def is_meld(tiles: Sequence[int]) -> bool:
    a, b, c = sorted(tiles)
    return a == b == c or (c < 27 and a // 9 == c // 9 and b == a + 1 and c == a + 2)


def seat_at_wall(geo, centres) -> str:
    """Whose wall three tile centres (pixels) lie along: left | across | right. The line of the
    tiles is parallel to the wall: 45 deg in the robot frame = the wall of 對家, 135 deg = 上家 or
    下家, told apart by the side of the center (layout.center_zones, the robot's side is masked)."""
    xy = geo.to_robot(np.asarray(centres, float))
    a, b = max(((p, q) for p in xy for q in xy), key=lambda v: math.dist(*v))
    ang = math.degrees(math.atan2(*(b - a)[::-1])) % 180
    if abs(ang - 45.0) < 45.0:
        return "across"
    return "left" if float((xy.mean(axis=0) - geo.center) @ np.ones(2)) > 0 else "right"


def split(rect, mm: float) -> List[np.ndarray]:
    """minAreaRect -> the quads of its 1-4 tiles side by side; [] when the size does not fit."""
    (cx, cy), (w, h), ang = rect
    if w < h:
        w, h, ang = h, w, ang + 90.0
    long_mm, short_mm = w * mm, h * mm
    near = lambda v, want: abs(v - want) <= TOL * want                    # noqa: E731
    if near(long_mm, TILE_H) and near(short_mm, TILE_W):
        return [cv2.boxPoints(((cx, cy), (w, h), ang))]
    n = int(round(long_mm / TILE_W))
    if not (2 <= n <= 4 and near(long_mm, n * TILE_W) and near(short_mm, TILE_H)):
        return []
    u = np.array([math.cos(math.radians(ang)), math.sin(math.radians(ang))])
    return [cv2.boxPoints((tuple(np.array([cx, cy]) + u * w * ((k + 0.5) / n - 0.5)),
                           (w / n, h), ang)) for k in range(n)]


def read_meld(base, frame, det: DiscardDetector, taken: int) -> Tuple[Optional[list], dict]:
    """(the two tiles laid down besides `taken`, info) or (None, info with the reason)."""
    mm = det.geo.m.mm_per_px()
    f = frame.copy()
    robot = det.geo.robot_mask(f.shape)
    f[robot] = base[robot]
    cs = cv2.findContours(new_light(base, f), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
    quads, odd = [], 0
    h, w = f.shape[:2]
    for c in cs:
        if cv2.contourArea(c) * mm * mm < 0.3 * TILE_W * TILE_H:
            continue
        rect = cv2.minAreaRect(c)
        x, y = (int(min(max(v, 0), m - 1)) for v, m in zip(rect[0], (w, h)))
        if det.wall_mm[y, x] > BAND_MM:
            continue                              # a discard, not at a wall
        tiles = split(rect, mm)
        odd += not tiles
        quads += tiles
    info = dict(n=len(quads), odd=odd, labels=[], scores=[], seat=None)
    if odd or len(quads) != 3:
        info["reason"] = "%d new tiles at the walls, %d shapes not clear" % (len(quads), odd)
        return None, info
    centres = [q.mean(axis=0) for q in quads]
    if max(math.dist(a, b) for a in centres for b in centres) * mm > GROUP_MM:
        info["reason"] = "the three tiles are not side by side"
        return None, info
    info["seat"] = seat_at_wall(det.geo, centres)
    reads = [det.reader.read_quad(frame, q) for q in quads]
    info["labels"] = [r.label for r in reads]
    info["scores"] = [round(float(r.score), 3) for r in reads]
    if not all(r.accepted and r.score >= MIN_SCORE and r.margin >= MIN_MARGIN for r in reads):
        info["reason"] = "a tile is not read clearly"
    elif taken not in info["labels"]:
        info["reason"] = "the taken discard is not one of them"
    elif not is_meld(info["labels"]):
        info["reason"] = "the three tiles are no pong or chow"
    else:
        rest = list(info["labels"])
        rest.remove(taken)
        info["reason"] = "ok"
        return sorted(rest), info
    return None, info
