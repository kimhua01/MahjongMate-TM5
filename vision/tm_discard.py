"""Other players' discards from the TM camera at robot.photo_pose (12/15, team 14).

Ported unchanged from the lab tools ~/Downloads/tmzones2.py (measure: new / lost light
pixels against a baseline, one new tile, shape, two-frame rules; reading with the 34
webcam templates and the numeral check) and tmzones3.py v3.2 (seats by the 11/30
layout.center_zones, pixel <-> robot XY by the top-pose calibration moved rigidly to the
photo pose, wall mask). Lab results 12/15 19:48-20:19 (tmzones3_194851_375623): 9
accepted discards, all tile and seat right, 0 wrong; 4 refused on a seat boundary.

New here: besides the walls, the robot's own sector (out_135, with the release spots) is
masked, so the robot's discards and a teammate moving them inside that sector are not
seen. Nothing here moves the arm.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Optional, Tuple

import cv2 as cv
import numpy as np

from common.config import Config
from mahjong.tiles import tile_name, tile_name_zh
from vision.tile_reader import TileReader, face_query
from vision.top_calib import TableModel, guide_to_robot, robot_to_guide

BIAS_PX = np.array([-9.3, -16.3])          # tmzones3 12/15 19:00 (3 fixed tiles)
EDGE_MM = 12.0                             # every tile corner this far from a seat boundary
SPOT_MM = 45.0                             # no tile corner this near a release spot
WALL_MM = 25.0                             # changes this near the walls are ignored
MELD_OUT_MM = 12.0                         # a meld touching a wall stands 33 - 25 = 8 mm out
MELD_GAP_MM = 20.0                         # the same for 2+ tiles with a gap to the wall
WALL_TILES = 4.0                           # a light blob larger than this many tiles = wall
SEATS = {"left": (4.6, 85.4), "across": (265.4, 364.6), "right": (184.6, 265.4)}
LETTER = {"left": "L", "across": "A", "right": "R"}
ROBOT = (85.4, 184.6)


def make_reader(cfg: Config) -> TileReader:
    """The 34 webcam templates, as tmzones2.reader()."""
    r = TileReader(cfg, "vision.hand_camera.templates_dir",
                   margin_key="vision.hand_camera.face_margin",
                   border_key="vision.hand_camera.read_border_px",
                   min_margin_key="vision.hand_camera.min_margin")
    if r.labels != list(range(34)):
        raise ValueError("auto center needs all 34 webcam templates")
    return r


def _rot(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])


class Geometry:
    """tmzones3.Geometry (pixel <-> robot XY at the photo pose, seats)."""

    def __init__(self, cfg: Config):
        top = cfg.get("vision.top")
        calib = json.loads(Path(top["calib_file"]).read_text(encoding="utf8"))
        self.calib_id = calib.get("calib_id")
        self.m = TableModel(calib["k1"], *calib["model"], tuple(calib["size"]))
        self.row = calib["row"]
        self.top = [float(v) for v in top["pose"]]
        self.photo = [float(v) for v in cfg.get("robot.photo_pose")]
        for p in (self.top, self.photo):
            if abs(abs(p[3]) - 180) > .1 or abs(p[4]) > .1:
                raise ValueError("pose must look straight down: %r" % p)
        if abs(self.top[2] - self.photo[2]) > .1:
            raise ValueError("top pose and photo pose need the same Z")
        self.center = np.array(cfg.get("layout.center_xy"), float)
        corners = np.array(cfg.get("layout.center_corners_xy"), float)
        ang = sorted(math.degrees(math.atan2(*(c - self.center)[::-1])) % 360 for c in corners)
        if max(abs(a - b) for a, b in zip(ang, [4.6, 85.4, 184.6, 265.4])) > .5:
            raise ValueError("layout.center_corners_xy changed, check the seat sectors")
        self.spots = np.array(cfg.get("pick.release_spots_xy"), float)
        self.size = tuple(calib["size"])

    def to_robot(self, px):
        px = np.atleast_2d(np.asarray(px, float)) - BIAS_PX
        pt = guide_to_robot(self.m.to_guide(px), *self.row)
        q = (pt - self.top[:2]) @ _rot(-self.top[5]).T
        return self.photo[:2] + q @ _rot(self.photo[5]).T

    def angles(self, xy):
        d = np.atleast_2d(xy) - self.center
        return np.degrees(np.arctan2(d[:, 1], d[:, 0])) % 360

    def seat_of(self, quad) -> Tuple[Optional[str], str]:
        xy = self.to_robot(quad)
        if min(np.linalg.norm(xy[:, None] - self.spots[None], axis=2).min(axis=1)) < SPOT_MM:
            return None, "near a release spot"
        found = set()
        for p, a in zip(xy, self.angles(xy)):
            seat = next((s for s, (lo, hi) in SEATS.items()
                         if lo <= a < hi or lo <= a + 360 < hi), None)
            if seat is None:
                return None, "robot side"
            lo, hi = SEATS[seat]
            r = np.linalg.norm(p - self.center)
            gap = min(abs((a - lo + 180) % 360 - 180), abs((a - hi + 180) % 360 - 180))
            if r * math.sin(math.radians(min(gap, 90))) < EDGE_MM:
                return None, "on a seat boundary"
            found.add(seat)
        if len(found) != 1:
            return None, "corners in different seats"
        return found.pop(), "ok"

    def robot_mask(self, shape) -> np.ndarray:
        """Pixels of the robot's sector and near the release spots (ignored)."""
        h, w = shape[:2]
        ys, xs = np.mgrid[0:h:8, 0:w:8]
        xy = self.to_robot(np.stack([xs.ravel(), ys.ravel()], 1))
        a = self.angles(xy)
        near = np.linalg.norm(xy[:, None] - self.spots[None], axis=2).min(axis=1) < SPOT_MM
        small = (((a >= ROBOT[0]) & (a < ROBOT[1])) | near).reshape(xs.shape).astype(np.uint8)
        return cv.resize(small, (w, h), interpolation=cv.INTER_NEAREST) > 0


def wall_mask(img, geo: Geometry) -> np.ndarray:
    """tmzones3 3.2: light blobs larger than WALL_TILES tiles, grown by WALL_MM."""
    hsv = cv.cvtColor(img, cv.COLOR_BGR2HSV)
    light = cv.inRange(hsv, (0, 0, 50), (179, 130, 255))
    light = cv.morphologyEx(light, cv.MORPH_CLOSE, np.ones((9, 9), np.uint8), iterations=2)
    tile_px = (24.7 / geo.m.mm_per_px()) * (33.0 / geo.m.mm_per_px())
    n, lab, st, _ = cv.connectedComponentsWithStats(light)
    big = np.isin(lab, [i for i in range(1, n) if st[i, 4] > WALL_TILES * tile_px])
    r = int(WALL_MM / geo.m.mm_per_px())
    grown = cv.dilate(big.astype(np.uint8) * 255,
                      cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    return grown > 0


# ---- tmzones2.measure, unchanged ----------------------------------------------------------
def _mask(a):
    hsv = cv.cvtColor(a, cv.COLOR_BGR2HSV)
    return cv.inRange(hsv, (0, 0, 95), (179, 110, 255))


def new_light(before, after, scale: float = 1.0) -> np.ndarray:
    """Light pixels that are new against the baseline (the mask of measure())."""
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5))
    new = cv.bitwise_and(_mask(after), cv.bitwise_not(cv.dilate(_mask(before), kernel)))
    return cv.morphologyEx(new, cv.MORPH_CLOSE, kernel, iterations=2)


light_mask = _mask                          # tile tops = light pixels (app/auto_center.py)


def measure(before, after, r: TileReader) -> dict:
    if before.shape != after.shape:
        raise ValueError("baseline and image differ in size")
    h, w = after.shape[:2]
    scale = w / 2592.
    base = _mask(before)
    current = _mask(after)
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5))
    new = cv.bitwise_and(current, cv.bitwise_not(cv.dilate(base, kernel)))
    new = cv.morphologyEx(new, cv.MORPH_CLOSE, kernel, iterations=2)
    lost = (base > 0) & (cv.dilate(current, kernel) == 0)
    lost[:120, :440] = False
    cs = cv.findContours(new, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[-2]
    cs = [c for c in cs if cv.contourArea(c) > 1800 * scale ** 2]
    info = dict(status="CHECK", regions=len(cs), lost_px=int(lost.sum()), accepted=False)
    if lost.sum() > 1750 * scale ** 2:
        info["reason"] = "scene moved"
        return info
    if not cs:
        info["reason"] = "no new tile"
        return info
    if len(cs) != 1:
        info["reason"] = "multiple changes"
        return info
    c = cs[0]
    rect = cv.minAreaRect(c)
    u, v = sorted(rect[1])
    if not (55 * scale < u < 145 * scale and 80 * scale < v < 192 * scale and 1.12 < v / u < 1.62
            and cv.contourArea(c) > .76 * u * v):
        info["reason"] = "shape or size"
        return info
    poly = cv.approxPolyDP(cv.convexHull(c), .035 * cv.arcLength(c, True), True)
    q = (poly.reshape(4, 2).astype("float32") if len(poly) == 4 and cv.contourArea(poly) > .84 * u * v
         else cv.boxPoints(rect))
    if q.min() < 4 or max(q[:, 0]) >= w - 4 or max(q[:, 1]) >= h - 4:
        info["reason"] = "cut off"
        return info
    if cv.countNonZero(cv.bitwise_and(base, cv.fillConvexPoly(np.zeros_like(base),
                                                              q.astype("int32"), 255))) > .08 * u * v:
        info["reason"] = "overlap"
        return info
    m = r.read_quad(after, q)
    info.update(m.as_dict())
    info["label"] = m.label
    info["center"] = [round(x, 1) for x in rect[0]]
    info["quad"] = q.tolist()
    info["zh"] = tile_name_zh(m.label)
    info["accepted"] = bool(m.accepted and m.score >= .53 and m.margin >= .075)
    if m.label < 9:
        query = face_query(after, q, r.face_size, r.margin, r.border)
        if r.clf.scores(query)[m.label][1]:
            query = cv.rotate(query, cv.ROTATE_180)
        b = r.border
        face = query[b:b + int(r.face_size[1]), b:b + int(r.face_size[0])]
        band = face[:len(face) // 2].astype(np.float32)
        scores = []
        for idx in range(9):
            t = min((v[0] for v in r.clf.templates[idx]), key=lambda v: abs(len(v) - len(face)))
            digit = t[4:len(t) // 2 - 4, 4:-4]
            scores.append((float(cv.matchTemplate(band, digit, cv.TM_CCOEFF_NORMED).max()), idx))
        scores.sort(reverse=True)
        gap = scores[0][0] - scores[1][0]
        info.update(numeral=tile_name(scores[0][1]), numeral_margin=round(gap, 3))
        consistent = scores[0][1] == m.label
        strong = consistent and scores[0][0] > .80 and gap > .12
        if strong and m.score > .80 and m.accepted and m.margin >= .05:
            info["accepted"] = True
        if not consistent and gap > .06:
            info["accepted"] = False
    if info["accepted"]:
        info["status"] = info["tile"]
    info["reason"] = "best %s score %.3f margin %.3f" % (info["tile"], m.score, m.margin)
    return info


class DiscardDetector:
    """Baseline + one frame -> measure() with the walls and the robot's sector masked."""

    def __init__(self, cfg: Config, reader: Optional[TileReader] = None):
        self.geo = Geometry(cfg)
        self.play_area = cv.convexHull(np.float32(cfg.get("layout.center_corners_xy")))
        self.reader = reader or make_reader(cfg)
        self.ignore = None                    # walls (first baseline) | robot sector
        self.walls = None

    def set_first_baseline(self, img) -> None:
        if img.shape[1::-1] != self.geo.size:
            raise ValueError("TM image %r, calibration %r" % (img.shape[1::-1], self.geo.size))
        self.walls = wall_mask(img, self.geo)
        self.ignore = self.walls | self.geo.robot_mask(img.shape)
        # mm from the wall mask, for melds laid at a wall
        self.wall_mm = (cv.distanceTransform((~self.walls).astype(np.uint8), cv.DIST_L2, 5)
                        * self.geo.m.mm_per_px())

    def _without_melds(self, base, f):
        """(frame without other seats' melds / flowers that lie at a wall, their number). Tiles
        touching a wall reach 8 mm out of the wall mask (12/16): without this every later
        discard was refused ("multiple changes"). Discards stay >= 3 cm from the melds."""
        mm = self.geo.m.mm_per_px()
        cs = cv.findContours(new_light(base, f), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[-2]
        out, n = f, 0
        for c in cs:
            if cv.contourArea(c) <= 1800 * (f.shape[1] / 2592.) ** 2:
                continue
            one = np.zeros(f.shape[:2], np.uint8)
            cv.drawContours(one, [c], -1, 255, -1)
            d = self.wall_mm[one > 0]
            long_mm = max(cv.minAreaRect(c)[1]) * mm
            if d.min() < 2.0 and (d.max() <= MELD_OUT_MM
                                  or (d.max() <= MELD_GAP_MM and long_mm >= 45.0)):
                if out is f:
                    out = f.copy()
                at = cv.dilate(one, np.ones((15, 15), np.uint8)) > 0
                out[at] = base[at]
                n += 1
        return out, n

    def check(self, base, frame) -> dict:
        if self.ignore is None:
            self.set_first_baseline(base)
        f = frame.copy()
        f[self.ignore] = base[self.ignore]
        info = measure(base, f, self.reader)
        if info["regions"] and not info["accepted"]:
            g, n = self._without_melds(base, f)
            if n:
                info = measure(base, g, self.reader)
                info["wall_tiles"] = n
        if "quad" in info:
            seat, why = self.geo.seat_of(info["quad"])
            info["seat"], info["seat_check"] = seat, why
            info["robot_xy"] = self.geo.to_robot(info["quad"]).mean(axis=0).round(1).tolist()
            if seat is None:
                info["accepted"] = False
        elif info["regions"] == 1 and info.get("reason") == "shape or size":
            # 12/16: a tile partly on the robot's side is cut by the mask (placement 7 of
            # 12/15 19:48). Seen whole with only the walls masked: its seat is not clear.
            f = frame.copy()
            f[self.walls] = base[self.walls]
            whole = measure(base, f, self.reader)
            if whole.get("accepted"):
                seat, why = self.geo.seat_of(whole["quad"])
                info.update({k: whole[k] for k in ("label", "center", "score", "margin", "tile")})
                info["seat_check"] = why if seat is None else "partly on the robot's side"
                info["robot_xy"] = self.geo.to_robot(whole["quad"]).mean(axis=0).round(1).tolist()
        return info
