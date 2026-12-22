"""A simulated center table for the TM camera (12/16 23:35). Laptop only, nothing moves.

`TmTable.image()` = the real image of the empty table with the walls (12/15 19:48, photo pose)
with tiles pasted at real places. The detector, the seats and app/auto_center.py that look at it
are the real code. Faces: cut from the real 12/15 TM images where there is one, else the webcam
template on a blank tile (synthetic: proves the order of the actions, not the recognition).
"""
from __future__ import annotations

import copy
import json
import os
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from common.config import Config
from mahjong.tiles import tile_index, tile_name

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAM = os.path.join(ROOT, "data", "lab_1215", "camera", "tmzones3_194851_375623_%s.png")
HAND = os.path.join(ROOT, "data", "lab_1215", "camera", "tm34_173749_143252_04%s.png")
RES = os.path.join(ROOT, "data", "lab_1215", "tmzones3_194851_375623", "%02d", "result.json")
REAL = {"7m": 1, "3p": 2, "5s": 3, "C": 4, "E": 5, "9m": 9, "F": 11}    # accepted placements
W, H = 103, 137                               # a tile in pixels at the photo pose
WALL_A = (2171, 1000)                         # x of the wall of 對家, y of the first tile


def available() -> bool:
    return os.path.exists(CAM % "base")


def lab_config(cfg: Config) -> Config:
    """`cfg` with the photo pose and the calibration of the 12/15 images."""
    d = copy.deepcopy(cfg._data)
    with open(RES % 1, encoding="utf-8") as fp:
        d["robot"]["photo_pose"] = json.load(fp)["photo_pose"]
    d["vision"]["top"]["calib_file"] = os.path.join(ROOT, "config", "top_calib.json")
    return Config(d, cfg.source)


class TmTable:
    def __init__(self, cfg: Config, detector):
        self.cfg, self.det = cfg, detector
        self.base = cv2.imread(CAM % "base")
        detector.set_first_baseline(self.base)
        self.faces: Dict[str, np.ndarray] = {}
        self.tiles: List[Tuple[str, str, Tuple[int, int]]] = []    # (tile, seat, centre)
        self.melds: List[List[str]] = []      # at the wall of 對家
        self.hand: Optional[Tuple[int, int]] = None
        self._hand_cut = None
        self.places = self._places()

    # ---- what lies on the table -------------------------------------------------------------
    def put(self, tile: str, seat: str) -> Tuple[int, int]:
        """The next free place of the seat (L / A / R)."""
        used = [c for _, _, c in self.tiles]
        at = next(p for p in self.places[seat] if p not in used)
        self.tiles.append((tile, seat, at))
        return at

    def take(self, tile: str, seat: str) -> Tuple[int, int]:
        k = max(i for i, t in enumerate(self.tiles) if t[:2] == (tile, seat))
        return self.tiles.pop(k)[2]

    def image(self) -> np.ndarray:
        out = self.base.copy()
        for tile, _, (x, y) in self.tiles:
            out[y - H // 2:y - H // 2 + H, x - W // 2:x - W // 2 + W] = self.face(tile)
        for k, meld in enumerate(self.melds):
            m = cv2.rotate(np.hstack([self.face(t) for t in meld]), cv2.ROTATE_90_CLOCKWISE)
            x, y = WALL_A[0] - m.shape[1], WALL_A[1] - k * (m.shape[0] + 30)
            out[y:y + m.shape[0], x:x + m.shape[1]] = m
        if self.hand is not None:             # the real hand of 12/15 17:37 over this place
            img, mask = self._hand()
            x, y = self.hand
            h, w = mask.shape
            y0, x0 = y - h + 120, x - w // 2   # the fingers reach over the place
            cut = (slice(max(0, -y0), None), slice(max(0, -x0), None))
            img, mask = img[cut], mask[cut]
            at = (slice(max(0, y0), max(0, y0) + mask.shape[0]),
                  slice(max(0, x0), max(0, x0) + mask.shape[1]))
            out[at][mask] = img[mask]
        return out

    def _hand(self):
        """(image, mask) of the hand in tm34_173749_143252_04b (04a = the same without it)."""
        if self._hand_cut is None:
            a, b = (cv2.imread(HAND % k)[0:620, 760:1420] for k in "ab")
            d = np.abs(a.astype(np.int16) - b).max(axis=2).astype(np.uint8)
            m = cv2.morphologyEx((d > 25).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((15, 15)))
            self._hand_cut = (b, m > 0)
        return self._hand_cut

    # ---- faces ------------------------------------------------------------------------------
    def face(self, tile: str) -> np.ndarray:
        if tile not in self.faces:
            self.faces[tile] = self._real(REAL[tile]) if tile in REAL else self._synthetic(tile)
        return self.faces[tile]

    def _real(self, k: int) -> np.ndarray:
        with open(RES % k, encoding="utf-8") as fp:
            before = os.path.basename(json.load(fp)["inputs"][0])
        before = before[len(os.path.basename(CAM) % "") - 4:-4]
        img = cv2.imread(CAM % ("%02db" % k))
        q = np.float32(self.det.check(cv2.imread(CAM % before), img)["quad"])
        if np.linalg.norm(q[1] - q[0]) > np.linalg.norm(q[2] - q[1]):
            q = np.roll(q, -1, 0)
        m = cv2.getPerspectiveTransform(q, np.float32([[0, 0], [W, 0], [W, H], [0, H]]))
        return cv2.warpPerspective(img, m, (W, H))

    def _synthetic(self, tile: str) -> np.ndarray:
        blank = self.face("C")                # real ivory: the colour of its light border
        ivory = np.median(blank[6:14, 10:-10].reshape(-1, 3), axis=0)
        out = np.full((H, W, 3), ivory, np.uint8)
        folder = self.cfg.get("vision.hand_camera.templates_dir", str)
        t = cv2.imread(os.path.join(ROOT, folder, "%02d_%s.png" % (tile_index(tile), tile)))
        m = self.cfg.get("vision.hand_camera.face_margin", float)
        w, h = int(round(W * (1 - 2 * m))), int(round(H * (1 - 2 * m)))
        t = cv2.resize(t, (w, h), interpolation=cv2.INTER_AREA)
        x, y = (W - w) // 2, (H - h) // 2
        out[y:y + h, x:x + w] = t
        return out

    # ---- places -----------------------------------------------------------------------------
    def _places(self) -> Dict[str, List[Tuple[int, int]]]:
        """Centres where a whole tile lies clearly in one seat's zone, 170 px apart."""
        geo, out = self.det.geo, {"L": [], "A": [], "R": []}
        letter = {"left": "L", "across": "A", "right": "R"}
        h, w = self.base.shape[:2]
        for y in range(150, h - 150, 34):
            for x in range(150, w - 150, 34):
                q = np.float32([[x - W / 2, y - H / 2], [x + W / 2, y - H / 2],
                                [x + W / 2, y + H / 2], [x - W / 2, y + H / 2]])
                box = (slice(y - 110, y + 110), slice(x - 95, x + 95))
                if self.det.ignore[box].any():
                    continue
                seat, _ = geo.seat_of(q)
                if seat is None:
                    continue
                got = out[letter[seat]]
                if all(max(abs(x - a), abs(y - b)) >= 190 for a, b in got):
                    got.append((x, y))
        return out


def check_faces(table: TmTable, tiles) -> Dict[str, str]:
    """tile -> "" when the real detector reads it right, else why not."""
    out = {}
    for t in tiles:
        table.tiles = []
        table.put(t, "L")
        i = table.det.check(table.base, table.image())
        ok = i["accepted"] and tile_name(i["label"]) == t and i["seat"] == "left"
        out[t] = "" if ok else str(i["reason"])
    table.tiles = []
    return out
