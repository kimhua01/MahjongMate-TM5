"""Read one tile face: crop it from any quadrilateral and match it against templates.

Used by the webcam reader (hand row, standing tiles) and the TM-camera reader
(center area, tiles lying face-up at any angle). Templates: one PNG per class in a
folder, named NN_<name>.png with NN = tile index (as vision/proto_t010.py writes
them); only 0..33 are used (flowers are a stretch goal). The real template sets come
from the lab images (one set per camera); until then the phone-photo set
vision/templates/proto_phone/ is a stand-in for tests and dry runs.

A read is accepted only if its margin (best score - second best) is at least
vision.match.min_margin; otherwise `read()` returns the match with accepted False.
face_margin, border_px and min_margin come from vision.match unless the caller names its
own keys (the webcam: vision.hand_camera.face_margin / read_border_px / min_margin, 12/04). A template folder
with a templates.json (tools/make_webcam_templates.py) must have been cut with the same
face_margin and face_size_px, otherwise the reader refuses it.
"""
from __future__ import annotations

import glob
import json
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import cv2
import numpy as np

from common.config import Config, ConfigError
from mahjong.tiles import N_TYPES, tile_name
from .classify import Match, TemplateClassifier

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MATCH_KEYS = ["vision.match.face_size_px", "vision.match.scales"]
MARGIN_KEY, BORDER_KEY = "vision.match.face_margin", "vision.match.border_px"
MIN_MARGIN_KEY = "vision.match.min_margin"


@dataclass
class Read:
    label: int
    score: float
    margin: float
    runner_up: Optional[int]
    accepted: bool

    def as_dict(self) -> dict:
        return dict(tile=tile_name(self.label), score=round(self.score, 3),
                    margin=round(self.margin, 3),
                    runner_up=None if self.runner_up is None else tile_name(self.runner_up),
                    accepted=self.accepted)


def resolve(path: str) -> str:
    return path if os.path.isabs(path) else os.path.join(ROOT, path)


def load_templates(folder: str, first: int = 0, last: int = N_TYPES) -> Dict[int, np.ndarray]:
    """label -> BGR face image, for labels first..last-1 found in `folder` (0..33)."""
    folder = resolve(folder)
    out = {}
    for f in sorted(glob.glob(os.path.join(folder, "*.png"))):
        m = re.match(r"^(\d+)_", os.path.basename(f))
        if m and first <= int(m.group(1)) < last:
            img = cv2.imread(f)
            if img is None:
                raise ConfigError("template %s could not be read" % f)
            out[int(m.group(1))] = img
    if not out:
        raise ConfigError("no templates NN_<name>.png in %s" % folder)
    return out


def order_quad(quad: Sequence[Sequence[float]]) -> np.ndarray:
    """4 corners of a tile, reordered so corner 0 -> 1 is a SHORT side (the tile top) and
    the order runs clockwise in the image (x right, y down), so the warp never mirrors."""
    q = np.asarray(quad, np.float32).reshape(4, 2)
    # clockwise in image coordinates = positive shoelace sum with y down
    area = sum(q[i, 0] * q[(i + 1) % 4, 1] - q[(i + 1) % 4, 0] * q[i, 1] for i in range(4))
    if area < 0:
        q = q[::-1].copy()
    if np.linalg.norm(q[1] - q[0]) > np.linalg.norm(q[2] - q[1]):
        q = np.roll(q, -1, axis=0)
    return q


def face_query(img: np.ndarray, quad, face_size: Sequence[int], margin: float,
               border: int) -> np.ndarray:
    """Warp the tile `quad` (4 corners in the image) so that its inner face (tile minus
    `margin` on each side) fills face_size, with `border` px of context on each side
    (the classifier searches small shifts there). Upright or 180 deg (both are matched)."""
    fw, fh = int(face_size[0]), int(face_size[1])
    tw, th = fw / (1.0 - 2 * margin), fh / (1.0 - 2 * margin)       # whole tile in output px
    x0, y0 = border - margin * tw, border - margin * th
    dst = np.float32([[x0, y0], [x0 + tw, y0], [x0 + tw, y0 + th], [x0, y0 + th]])
    m = cv2.getPerspectiveTransform(order_quad(quad), dst)
    return cv2.warpPerspective(img, m, (fw + 2 * border, fh + 2 * border),
                               flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)


def box_quad(x: float, y: float, w: float, h: float) -> List[List[float]]:
    return [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]


def check_cut(folder: str, margin: float, face_size, margin_key: str) -> None:
    """Refuse templates cut with another face_margin / face_size than this reader uses."""
    info_path = os.path.join(resolve(folder), "templates.json")
    if not os.path.exists(info_path):
        return                                   # e.g. the phone stand-ins: no record
    with open(info_path, encoding="utf-8") as fp:
        info = json.load(fp)
    cut_margin, cut_size = info.get("face_margin"), info.get("face_size_px")
    if cut_margin is not None and abs(float(cut_margin) - margin) > 1e-9:
        raise ConfigError("templates in %s were cut with face_margin %s, but %s is %s: "
                          "cut them again (tools/make_webcam_templates.py) or fix the config"
                          % (folder, cut_margin, margin_key, margin))
    if cut_size is not None and [int(v) for v in cut_size] != [int(v) for v in face_size]:
        raise ConfigError("templates in %s were cut at face_size_px %s, the config says %s"
                          % (folder, cut_size, list(face_size)))


class TileReader:
    def __init__(self, cfg: Config, templates_key: str,
                 templates: Optional[Dict[int, np.ndarray]] = None,
                 margin_key: str = MARGIN_KEY, border_key: str = BORDER_KEY,
                 min_margin_key: str = MIN_MARGIN_KEY, flower_min_score: float = 0.0):
        """`flower_min_score`: a flower (label >= 34) below this score is no candidate at all, so
        the read is the one of the 34 tiles (12/16: flat tiles seen through an empty slot looked
        like 5f / 8f with 0.42-0.56; the real flowers turned by 180 deg read 0.93-0.97)."""
        self.flower_min_score = float(flower_min_score)
        cfg.require(MATCH_KEYS + [margin_key, border_key, min_margin_key]
                    + ([] if templates is not None else [templates_key]))
        self.face_size = cfg.get_vector("vision.match.face_size_px", 2)
        self.margin = cfg.get(margin_key, float)
        self.border = cfg.get(border_key, int)
        self.min_margin = cfg.get(min_margin_key, float)
        scales = cfg.get("vision.match.scales", list)
        if not 0 <= self.margin < 0.5 or self.border < 0 or self.min_margin < 0:
            raise ConfigError("vision.match: face_margin must be 0..0.5, border_px and "
                              "min_margin >= 0")
        self.source = "given" if templates is not None else cfg.get(templates_key, str)
        if templates is None:
            check_cut(self.source, self.margin, self.face_size, margin_key)
            templates = load_templates(self.source)
        self.clf = TemplateClassifier(self.border, color=True, scales=scales)
        fw, fh = int(self.face_size[0]), int(self.face_size[1])
        for label, face in templates.items():
            if face.shape[:2] != (fh, fw):
                face = cv2.resize(face, (fw, fh), interpolation=cv2.INTER_AREA)
            self.clf.add(label, face)
        self.labels = sorted(templates)

    def read_quad(self, img: np.ndarray, quad) -> Read:
        q = face_query(img, quad, self.face_size, self.margin, self.border)
        m: Match = self.clf.predict(q)
        if m.label >= N_TYPES and m.score < self.flower_min_score:
            m = self.clf.predict(q, list(range(N_TYPES)))
        return Read(m.label, m.score, m.margin, m.runner_up, m.margin >= self.min_margin)
