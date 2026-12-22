"""TM-camera reader of the center area: zone counts, newest tile,
free release spots.

Input: one TM-camera image at the photo pose; pixel -> robot XY homography from the
calibration (vision.calib_file, HW3 format {"H": 3 x 3, ...}: s [X, Y, 1] = H [u, v, 1],
fitted at the height of the face-up tile tops); zones from layout.center_zones /
layout.zone_seats (vision/zones.py).

  counts    face-up tiles = ivory blobs (HSV, symbol holes filled). A blob is assigned
            to the seat zone that contains its centre (robot XY); it counts as
            round(area / one tile's area) tiles (touching discards merge into one blob),
            at least 1 if it is >= min_tile_frac of a tile. Blobs outside every zone are
            only counted under "outside".
  new tiles ivory pixels that were not ivory in the reference image (the last image
            both readings agreed on): blobs >= min_tile_frac of a tile. Each is cut out
            along its rotated rectangle and read (vision/tile_reader.py).
  free      a release spot is taken when at least spot_taken_frac of a disc of
            spot_radius_mm around it is not cloth (V > cloth_v_max): face-up AND
            face-down tiles block it.
The tile area in px is the 24.7 x 32.8 mm rectangle mapped into the image at each
zone's centre. Works on image files; nothing moves.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from common.config import Config, ConfigError
from .hand_row import filled
from .row_points import ivory_mask
from .tile_reader import Read, TileReader, resolve
from .zones import CenterZones, centroid

KEYS = ["vision.center_camera.ivory_s_max", "vision.center_camera.ivory_v_min",
        "vision.center_camera.cloth_v_max", "vision.center_camera.min_tile_frac",
        "vision.center_camera.spot_radius_mm", "vision.center_camera.spot_taken_frac",
        "tiles.width_mm", "tiles.height_mm", "pick.release_spots_xy"]


def load_homography(path: str) -> np.ndarray:
    """H (pixel -> robot XY) from a calibration file in the HW3 pixel_to_robot.json format."""
    path = resolve(path)
    try:
        with open(path, encoding="utf-8") as fp:
            H = np.array(json.load(fp)["H"], np.float64)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ConfigError("calibration %s unusable: %s" % (path, exc)) from exc
    if H.shape != (3, 3) or not np.all(np.isfinite(H)) or abs(np.linalg.det(H)) < 1e-12:
        raise ConfigError("calibration %s: H must be an invertible 3 x 3 matrix" % path)
    return H


def apply_h(H: np.ndarray, u: float, v: float) -> Tuple[float, float]:
    p = H @ np.array([u, v, 1.0])
    return float(p[0] / p[2]), float(p[1] / p[2])


@dataclass
class NewTile:
    seat: Optional[str]
    xy: Tuple[float, float]
    read: Read
    quad: List[List[float]]

    def as_dict(self) -> dict:
        return dict(seat=self.seat, xy=[round(self.xy[0], 1), round(self.xy[1], 1)],
                    **self.read.as_dict())


@dataclass
class CenterResult:
    counts: Dict[str, int] = field(default_factory=dict)        # seat -> tiles
    outside: int = 0                                             # blobs outside every zone
    new_tiles: List[NewTile] = field(default_factory=list)
    free_spots: List[bool] = field(default_factory=list)
    mask: Optional[np.ndarray] = None                            # filled ivory mask (reference)


class CenterAreaReader:
    def __init__(self, cfg: Config, zones: CenterZones, H: np.ndarray, reader: TileReader):
        cfg.require(KEYS)
        self.s_max = cfg.get("vision.center_camera.ivory_s_max", int)
        self.v_min = cfg.get("vision.center_camera.ivory_v_min", int)
        self.cloth_v_max = cfg.get("vision.center_camera.cloth_v_max", int)
        self.min_frac = cfg.get("vision.center_camera.min_tile_frac", float)
        self.spot_r = cfg.get("vision.center_camera.spot_radius_mm", float)
        self.taken_frac = cfg.get("vision.center_camera.spot_taken_frac", float)
        self.tile_w = cfg.get("tiles.width_mm", float)
        self.tile_h = cfg.get("tiles.height_mm", float)
        self.spots = [(float(x), float(y)) for x, y in cfg.get("pick.release_spots_xy", list)]
        if not 0 < self.min_frac < 1 or not 0 < self.taken_frac <= 1 or self.spot_r <= 0:
            raise ConfigError("vision.center_camera: min_tile_frac 0..1, spot_taken_frac "
                              "0..1, spot_radius_mm > 0")
        self.zones, self.H, self.reader = zones, H, reader
        self.Hinv = np.linalg.inv(H)
        self._size = None

    # ---- geometry in the image --------------------------------------------------
    def to_px(self, x: float, y: float) -> Tuple[float, float]:
        return apply_h(self.Hinv, x, y)

    def tile_area_px(self, x: float, y: float) -> float:
        w, h = self.tile_w / 2, self.tile_h / 2
        quad = np.float32([self.to_px(x + dx, y + dy)
                           for dx, dy in ((-w, -h), (w, -h), (w, h), (-w, h))])
        return float(abs(cv2.contourArea(quad)))

    def _prepare(self, size: Tuple[int, int]) -> None:
        if self._size == size:
            return
        self._size = size
        self.zone_area = {}
        for z, poly in self.zones.polys.items():
            seat = self.zones.seat_of[z]
            self.zone_area[seat] = self.tile_area_px(*centroid(poly))
        self.unit_area = min(self.zone_area.values())
        self.spot_masks = []
        for sx, sy in self.spots:
            m = np.zeros((size[1], size[0]), np.uint8)
            ring = [self.to_px(sx + self.spot_r * math.cos(a), sy + self.spot_r * math.sin(a))
                    for a in np.linspace(0, 2 * math.pi, 36, endpoint=False)]
            cv2.fillPoly(m, [np.int32(np.round(ring))], 255)
            if not m.any():
                raise ConfigError("release spot (%.1f, %.1f) is outside the TM-camera image"
                                  % (sx, sy))
            self.spot_masks.append(m > 0)

    # ---- reading ------------------------------------------------------------------
    def read(self, img: np.ndarray, ref_mask: Optional[np.ndarray]) -> CenterResult:
        """`ref_mask`: filled ivory mask of the reference image (None = empty center)."""
        h, w = img.shape[:2]
        self._prepare((w, h))
        mask = filled(ivory_mask(img, self.s_max, self.v_min))
        res = CenterResult(counts={s: 0 for s in self.zones.zone_of_seat}, mask=mask)
        n, lab, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for i in range(1, n):
            area = float(stats[i, cv2.CC_STAT_AREA])
            if area < self.min_frac * self.unit_area:
                continue
            seat = self.zones.seat_at(*apply_h(self.H, *cents[i]))
            if seat is None:
                res.outside += 1
                continue
            res.counts[seat] += max(1, int(round(area / self.zone_area[seat])))
        # new tiles: ivory now, not ivory in the reference (grown by 2 px against jitter)
        ref = np.zeros_like(mask) if ref_mask is None else cv2.dilate(
            ref_mask, np.ones((5, 5), np.uint8))
        diff = cv2.morphologyEx(cv2.bitwise_and(mask, cv2.bitwise_not(ref)), cv2.MORPH_OPEN,
                                np.ones((3, 3), np.uint8))
        found = cv2.findContours(diff, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in (found[0] if len(found) == 2 else found[1]):
            if cv2.contourArea(c) < self.min_frac * self.unit_area:
                continue
            quad = cv2.boxPoints(cv2.minAreaRect(c)).tolist()
            m = cv2.moments(c)
            u, v = m["m10"] / m["m00"], m["m01"] / m["m00"]
            xy = apply_h(self.H, u, v)
            res.new_tiles.append(NewTile(self.zones.seat_at(*xy), xy,
                                         self.reader.read_quad(img, quad), quad))
        not_cloth = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, 2] > self.cloth_v_max
        res.free_spots = [float(not_cloth[m].mean()) < self.taken_frac for m in self.spot_masks]
        return res
