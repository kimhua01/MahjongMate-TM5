"""Webcam reader of the robot's hand row.

Input: one webcam image at the photo pose, the 17 image points of this session
(tools/session_setup.py columns -> config/session_layout.json "webcam"), and the
table distance between neighbouring positions (robot.positions, mm).
Occupancy (12/05: relative to the other tiles of the same image, no fixed brightness;
the fixed ivory_v_min 140 missed the darker box 1 of row_17_armpose, V 131):
  - face window k = the geometric front face of position k (vision/face_geometry.py),
    shrunk by INSET on every side; ivory level b_k = 80th percentile of V (the unprinted
    face, also for tiles with large prints such as 1p or P), s_k = median S.
  - row reference: the largest group of positions that agree with one position j
    (b_i / b_j within occ_rel_v_min..occ_rel_v_max and s_i / s_j within
    occ_rel_s_min..occ_rel_s_max) with >= occ_min_group members and the highest median
    ivory level (tiles are brighter than the dark table behind the row; the largest
    group failed with 2 tiles and 15 dark empty boxes). B, S = medians of that group.
    No such group -> nothing counts as standing (the game shows CHECK).
  - relative ivory pixels: B * occ_rel_v_min <= V <= B * occ_rel_v_max and
    S <= S * occ_rel_s_max, opened 3 x 3, holes (the printed symbols) filled.
  - standing if b_k / B and s_k / S are inside the same ranges, the relative ivory
    pixels cover >= occ_min_face_frac of the face window, and in the face rows (between
    the geometric top and bottom lines) the span from the first to the last column that
    is >= SPAN_COL_FRAC relative ivory, inside the window of point k (along the row half
    way to the neighbour points), is >= min_size_frac of the tile width.
  - and (12/15) in the upper band of the face (TOP_BAND of the face height, the middle
    60 % of a tile width around the face centre) >= occ_min_top_frac of the pixels are
    relative ivory. A tile pushed over lies flat (19.3 mm high, the face is 32.8 mm), so the
    band shows the dark table behind it; before 12/15 its white side alone covered 0.47-0.51
    of the face window (rule 0.30) and game_203228 counted the flat tiles 3 and 4 as
    standing 30 times. 12/07-12/14 images: flat 0.00-0.02, standing 0.20-1.00.
  - rim (12/16): share of relative-ivory pixels on the bottom rim of the face (RIM_BAND,
    middle 60 %, median over the rows). A standing tile has its unprinted bottom edge there; a
    flat tile seen THROUGH an empty slot lies behind the row, so its image ends higher and the
    rim shows the cloth. All 12/15 webcam images: 0.00 for every flat tile that passed the
    rules above (124 slots), >= 0.26 for standing tiles. Only reported here: perception uses
    it for a tile in a slot that the game knows as empty (occ_new_min_rim).
  - offset = centre of that span - point k, projected on the image direction 1 -> 17, in
    mm (mm per px from the position spacing). Same sign as robot.actions.centre_xy.
    Before 12/05 it was the centre of the largest ivory blob, which took in the guide
    paper and the window edges: -0.3..+0.3 mm at every position of every 12/02 / 12/03
    image, i.e. it did not measure the tile.
  - a read (template match) only at the positions the game asks for, on the FRONT FACE
    cut by geometry (vision/face_geometry.py, stored in the session file by
    tools/session_setup.py columns), not on the ivory blob box (12/04: the blob took in
    the guide paper, things behind the row and the side faces; row_17 7/17). The face is
    cut at the box centre; a tile standing off the centre is found by the template
    search of vision.hand_camera.read_border_px (output px, about 1 px per image px).
    face_margin = vision.hand_camera.face_margin (the webcam templates are cut with it).
The image scale comes from the point spacing: tile width px = spacing px x tile
width / spacing mm (the faces stand in one vertical plane facing the webcam).
Works on image files; nothing moves.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from common.config import Config, ConfigError
from mahjong.tiles import N_ALL, N_TYPES
from .face_geometry import FaceGeometry
from .row_points import N
from .tile_reader import Read, TileReader, face_query

OCC = "vision.hand_camera."
KEYS = [OCC + k for k in ("occ_rel_v_min", "occ_rel_v_max", "occ_rel_s_min", "occ_rel_s_max",
                          "occ_min_face_frac", "occ_min_group", "min_size_frac",
                          "occ_min_top_frac", "occ_new_min_rim")] + \
    ["tiles.width_mm", "tiles.height_mm"]
INSET = 0.12                     # face window = geometric face shrunk by 12 % per side
TOP_BAND = (0.08, 0.38)          # upper band of the face (from its top), 12/15
RIM_BAND = (0.84, 1.0)           # bottom rim of the face, 12/16
SPAN_COL_FRAC = 0.3              # a column belongs to the face span if >= 30 % of the face rows
                                 # are relative ivory (prints and the 12/02 ruler break columns)
MARGIN_KEY, BORDER_KEY = "vision.hand_camera.face_margin", "vision.hand_camera.read_border_px"
MIN_MARGIN_KEY = "vision.hand_camera.min_margin"


def hand_tile_reader(cfg: Config, templates=None) -> TileReader:
    """The template reader of the webcam (its own face_margin, shift search, min_margin)."""
    floor = 0.0
    if templates is None and cfg.get("game.flowers_enabled", bool):
        # extra goal: the 8 flowers beside the 34 tiles (tools/flower_templates.py)
        from .tile_reader import check_cut, load_templates
        folder = cfg.get("vision.hand_camera.flower_templates_dir", str)
        for f in (folder, cfg.get("vision.hand_camera.templates_dir", str)):
            check_cut(f, cfg.get(MARGIN_KEY, float),
                      cfg.get_vector("vision.match.face_size_px", 2), MARGIN_KEY)
        flowers = load_templates(folder, N_TYPES, N_ALL)
        if len(flowers) != N_ALL - N_TYPES:
            raise ConfigError("%s has %d of the 8 flower templates" % (folder, len(flowers)))
        templates = {**load_templates(cfg.get("vision.hand_camera.templates_dir", str)),
                     **flowers}
        floor = cfg.get("vision.hand_camera.flower_min_score", float)
    return TileReader(cfg, "vision.hand_camera.templates_dir", templates=templates,
                      margin_key=MARGIN_KEY, border_key=BORDER_KEY,
                      min_margin_key=MIN_MARGIN_KEY, flower_min_score=floor)


@dataclass
class RowResult:
    standing: List[int] = field(default_factory=list)
    offsets: Dict[int, float] = field(default_factory=dict)        # mm along 1 -> 17
    reads: Dict[int, Read] = field(default_factory=dict)
    boxes: Dict[int, Tuple[int, int, int, int]] = field(default_factory=dict)
    occupancy: Dict[str, object] = field(default_factory=dict)     # reference + per position
    rim: Dict[int, float] = field(default_factory=dict)            # per standing position


def filled(mask: np.ndarray) -> np.ndarray:
    """Mask with the holes of every outer blob filled."""
    found = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = found[0] if len(found) == 2 else found[1]
    out = np.zeros_like(mask)
    cv2.drawContours(out, contours, -1, 255, thickness=cv2.FILLED)
    return out


class HandRowReader:
    def __init__(self, cfg: Config, points_px: Sequence[Sequence[float]],
                 size_px: Sequence[int], spacing_mm: Sequence[float],
                 reader: Optional[TileReader] = None,
                 face_geometry: Optional[FaceGeometry] = None):
        """`spacing_mm[k]` = table distance between positions k+1 and k+2 (16 values).
        `reader` None: occupancy, offsets and boxes only (e.g. cutting templates).
        `face_geometry` is always required (occupancy and reads use the geometric face)."""
        cfg.require(KEYS)
        if face_geometry is None:
            raise ConfigError("the session has no webcam face geometry: run "
                              "tools/session_setup.py columns again (it stores it)")
        if tuple(face_geometry.size_px) != (int(size_px[0]), int(size_px[1])) or \
                len(face_geometry.centres) != N:
            raise ConfigError("the face geometry is for another image size or row: run "
                              "tools/session_setup.py columns again")
        if reader is not None:
            if abs(reader.margin - cfg.get(MARGIN_KEY, float)) > 1e-9 or \
                    reader.border != cfg.get(BORDER_KEY, int) or \
                    abs(reader.min_margin - cfg.get(MIN_MARGIN_KEY, float)) > 1e-9:
                raise ConfigError("the hand-row TileReader must use %s, %s and %s "
                                  "(vision.hand_row.hand_tile_reader)"
                                  % (MARGIN_KEY, BORDER_KEY, MIN_MARGIN_KEY))
        self.geo = face_geometry
        if len(points_px) != N or len(spacing_mm) != N - 1:
            raise ConfigError("need %d webcam points and %d spacings" % (N, N - 1))
        self.v_lo, self.v_hi = (cfg.get(OCC + "occ_rel_v_min", float),
                                cfg.get(OCC + "occ_rel_v_max", float))
        self.s_lo, self.s_hi = (cfg.get(OCC + "occ_rel_s_min", float),
                                cfg.get(OCC + "occ_rel_s_max", float))
        self.min_face = cfg.get(OCC + "occ_min_face_frac", float)
        self.min_group = cfg.get(OCC + "occ_min_group", int)
        self.min_frac = cfg.get(OCC + "min_size_frac", float)
        self.min_top = cfg.get(OCC + "occ_min_top_frac", float)
        self.new_min_rim = cfg.get(OCC + "occ_new_min_rim", float)
        if not 0 <= self.new_min_rim < 1:
            raise ConfigError("vision.hand_camera.occ_new_min_rim must be 0..1")
        if not 0 <= self.min_top < 1:
            raise ConfigError("vision.hand_camera.occ_min_top_frac must be 0..1")
        if not (0 < self.v_lo < 1 < self.v_hi and 0 < self.s_lo < 1 < self.s_hi
                and 0 < self.min_face <= 1 and 1 <= self.min_group <= N):
            raise ConfigError("vision.hand_camera.occ_*: need 0 < rel_min < 1 < rel_max, "
                              "0 < occ_min_face_frac <= 1, 1 <= occ_min_group <= 17")
        self.tile_w = cfg.get("tiles.width_mm", float)
        self.tile_h = cfg.get("tiles.height_mm", float)
        self.pts = np.asarray(points_px, np.float64)
        self.size = (int(size_px[0]), int(size_px[1]))
        self.reader = reader
        self.e, self.mm_per_px = [], []
        for k in range(N):           # local direction 1 -> 17 and scale at position k
            a, b = (k - 1, k + 1) if 0 < k < N - 1 else ((0, 1) if k == 0 else (N - 2, N - 1))
            d = self.pts[b] - self.pts[a]
            px = float(np.linalg.norm(d))
            mm = float(sum(spacing_mm[a:b]))
            if px <= 0:
                raise ConfigError("webcam points %d and %d are the same" % (a + 1, b + 1))
            self.e.append(d / px)
            self.mm_per_px.append(mm / px)

    def shifted(self, slots: float) -> "HandRowReader":
        """The same row seen `slots` tile widths further toward tile 17 (12/16: the whole
        row was pushed along its line): every box moves along the perspective of the row."""
        g = self.geo
        old = np.asarray(g.centres, np.float64)
        k = np.arange(N, dtype=np.float64)
        A = np.stack([k, np.ones(N), -k * old[:, 0]], axis=1)
        (a, b, c), *_ = np.linalg.lstsq(A, old[:, 0], rcond=None)
        bv, av = np.polyfit(old[:, 0], old[:, 1], 1)
        at = k + slots
        u = (a * at + b) / (c * at + 1.0)
        cen = np.stack([u, av + bv * u], axis=1)
        from .face_geometry import pitch_px
        wid = pitch_px(cen) * float(np.median(np.asarray(g.widths) / pitch_px(old)))
        new = copy.copy(self)
        new.geo = FaceGeometry([tuple(map(float, q)) for q in cen], [float(w) for w in wid],
                               g.top, g.bottom, g.size_px, dict(shifted_slots=slots))
        new.pts = cen
        new.e, new.mm_per_px = list(self.e), [
            s * float(w0 / w1) for s, w0, w1 in zip(self.mm_per_px, g.widths, wid)]
        return new

    def find_shift(self, img: np.ndarray, matches: Callable[["RowResult"], bool],
                   most: float = 6.0, step: float = 0.2) -> Optional[float]:
        """How many tile widths the whole row was pushed along its line: the middle of the only
        stretch of shifts for which `matches(read result)` holds; None = none or not unique."""
        at = np.arange(-round(most / step), round(most / step) + 1) * step
        ok = []
        for s in at:
            r = self.shifted(float(s))
            inside = all(0 <= u < self.size[0] for u, _ in r.geo.centres)
            ok.append(inside and bool(matches(r.read(img))))
        runs, start = [], None
        for i, o in enumerate(ok + [False]):
            if o and start is None:
                start = i
            elif not o and start is not None:
                runs.append((start, i - 1))
                start = None
        if len(runs) != 1 or runs[0][0] == 0 or runs[0][1] == len(at) - 1:
            return None
        return float(at[runs[0][0]] + at[runs[0][1]]) / 2.0

    def _window(self, k: int):
        """Window (x0, y0, x1, y1) around point k in px, and the expected tile size in px.

        Along the row: half the distance to the nearest neighbour point (= half way
        between the own tile edge and the neighbour's near edge), so a tile shifted by
        up to (spacing - tile width) / 2 stays whole inside and no neighbour enters.
        Up and down: 0.75 tile heights. The row runs roughly left-right in the image."""
        s = self.mm_per_px[k]
        tw, th = self.tile_w / s, self.tile_h / s
        near = min(float(np.linalg.norm(self.pts[j] - self.pts[k]))
                   for j in (k - 1, k + 1) if 0 <= j < N)
        half_along = near / 2.0 * abs(self.e[k][0])
        u, v = self.pts[k]
        W, H = self.size
        x0, x1 = max(0, int(math.ceil(u - half_along))), min(W, int(u + half_along))
        y0, y1 = max(0, int(v - 0.75 * th)), min(H, int(math.ceil(v + 0.75 * th)))
        return (x0, y0, x1, y1), tw, th

    def _face_windows(self, shape) -> List[Tuple[Tuple[int, int, int, int], np.ndarray]]:
        """Per position: ROI (x0, y0, x1, y1) and the face-window mask inside it."""
        out = []
        for k in range(N):
            q = np.asarray(self.geo.quad(k), np.float64)
            c = q.mean(axis=0)
            q = c + (q - c) * (1.0 - 2.0 * INSET)
            x0, y0 = np.maximum(np.floor(q.min(axis=0)).astype(int), 0)
            x1 = min(shape[1], int(np.ceil(q[:, 0].max())) + 1)
            y1 = min(shape[0], int(np.ceil(q[:, 1].max())) + 1)
            m = np.zeros((max(y1 - y0, 0), max(x1 - x0, 0)), np.uint8)
            cv2.fillConvexPoly(m, np.round(q - [x0, y0]).astype(np.int32), 1)
            out.append(((int(x0), int(y0), x1, y1), m.astype(bool)))
        return out

    def _ok(self, b: float, s: float, B: float, S: float) -> bool:
        return self.v_lo <= b / B <= self.v_hi and self.s_lo <= s / S <= self.s_hi

    def occupancy(self, hsv: np.ndarray):
        """(mask of relative ivory pixels or None, per-position info, reference info)."""
        wins = self._face_windows(hsv.shape)
        feats = []
        for (x0, y0, x1, y1), m in wins:
            sub = hsv[y0:y1, x0:x1]
            if not m.any():
                feats.append((0.0, 1.0))
                continue
            feats.append((float(np.percentile(sub[..., 2][m], 80)),
                          max(1.0, float(np.median(sub[..., 1][m])))))
        best = None
        for j, (bj, sj) in enumerate(feats):
            if bj <= 0:
                continue
            group = [i for i, (bi, si) in enumerate(feats) if bi > 0 and self._ok(bi, si, bj, sj)]
            key = (len(group) >= self.min_group, float(np.median([feats[i][0] for i in group])))
            if best is None or key > best[0]:
                best = (key, group)
        group = best[1] if best else []
        ref = dict(group=[i + 1 for i in group])
        if len(group) < self.min_group:
            ref["problem"] = ("only %d positions look alike (need %d): no tile reference"
                              % (len(group), self.min_group))
            return None, [], ref
        B = float(np.median([feats[i][0] for i in group]))
        S = float(np.median([feats[i][1] for i in group]))
        ref.update(B=round(B, 1), S=round(S, 1))
        V, Sat = hsv[..., 2].astype(np.float32), hsv[..., 1].astype(np.float32)
        px = ((V >= self.v_lo * B) & (V <= self.v_hi * B) & (Sat <= self.s_hi * S))
        px = cv2.morphologyEx(px.astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mask = filled(px)
        info = []
        for k, (((x0, y0, x1, y1), m), (b, s)) in enumerate(zip(wins, feats)):
            cover = float((mask[y0:y1, x0:x1][m] > 0).mean()) if m.any() else 0.0
            info.append(dict(pos=k + 1, b=round(b / B, 3), s=round(s / S, 3),
                             cover=round(cover, 3),
                             face=bool(b > 0 and self._ok(b, s, B, S) and cover >= self.min_face)))
        return mask, info, ref

    def _face_rows(self, k: int) -> Tuple[int, int]:
        """Image rows of the front face at position k (geometric top and bottom lines)."""
        u = self.geo.centres[k][0]
        t = self.geo.top[0] + self.geo.top[1] * u
        b = self.geo.bottom[0] + self.geo.bottom[1] * u
        return int(round(t)), int(round(b))

    def _face_run(self, mask: np.ndarray, k: int) -> Optional[Tuple[int, int]]:
        """Columns [r0, r1) of the tile face at position k, or None.

        Only the face rows (between the geometric top and bottom lines, 5 % in from each)
        are used, so the guide paper below and the things behind the row cannot join the
        face. A column is face if >= SPAN_COL_FRAC of those rows are relative ivory; the
        span from the first to the last face column inside the window of point k (half
        way to the neighbour points) is the face, so a print or a gap that splits the face
        does not shift it. The span must be >= min_size_frac of the tile width. A visible
        side face of the tile is inside the span (12/03: up to about +3 mm at the row
        ends)."""
        (x0, _, x1, _), tw, _ = self._window(k)
        t, b = self._face_rows(k)
        h = b - t
        y0, y1 = max(0, int(t + 0.05 * h)), min(mask.shape[0], int(b - 0.05 * h))
        if y1 <= y0 or x1 <= x0:
            return None
        idx = np.flatnonzero((mask[y0:y1, x0:x1] > 0).mean(axis=0) >= SPAN_COL_FRAC)
        if len(idx) == 0 or idx[-1] + 1 - idx[0] < self.min_frac * tw:
            return None
        return x0 + int(idx[0]), x0 + int(idx[-1]) + 1

    def top_cover(self, mask: np.ndarray, k: int) -> float:
        """Share of relative-ivory pixels in the upper band of the face at position k."""
        t, b = self._face_rows(k)
        h = b - t
        _, tw, _ = self._window(k)
        u = float(self.geo.centres[k][0])
        y0, y1 = max(0, int(t + TOP_BAND[0] * h)), min(mask.shape[0], int(t + TOP_BAND[1] * h))
        x0, x1 = max(0, int(u - 0.3 * tw)), min(mask.shape[1], int(u + 0.3 * tw))
        if y1 <= y0 or x1 <= x0:
            return 0.0
        return float((mask[y0:y1, x0:x1] > 0).mean())

    def rim_cover(self, mask: np.ndarray, k: int) -> float:
        """Median over the rows of RIM_BAND of the share of relative-ivory pixels."""
        t, b = self._face_rows(k)
        _, tw, _ = self._window(k)
        u = float(self.geo.centres[k][0])
        y0, y1 = max(0, int(t + RIM_BAND[0] * (b - t))), min(mask.shape[0],
                                                             int(t + RIM_BAND[1] * (b - t)))
        x0, x1 = max(0, int(u - 0.3 * tw)), min(mask.shape[1], int(u + 0.3 * tw))
        if y1 <= y0 or x1 <= x0:
            return 0.0
        return float(np.median((mask[y0:y1, x0:x1] > 0).mean(axis=1)))

    def face_quads(self) -> List[List[List[float]]]:
        """The 17 front-face quads this reader uses now (after any in-game re-find)."""
        return [[[round(float(x), 1), round(float(y), 1)] for x, y in self.geo.quad(k)]
                for k in range(N)]

    def asked_view(self, img: Optional[np.ndarray], positions: Sequence[int]) -> dict:
        """What live_view shows for a question (12/09 18:46): the current face quads
        and, per asked position, the exact face crop the reader matches (read_quad's
        face_query) of `img`, the image the question is about. No crop without an image or
        templates."""
        faces = self.face_quads()
        crops = {}
        if img is not None and self.reader is not None:
            for pos in positions:
                if 1 <= int(pos) <= N:
                    crops[int(pos)] = face_query(img, self.geo.quad(int(pos) - 1),
                                                 self.reader.face_size, self.reader.margin,
                                                 self.reader.border)
        return dict(faces=faces, crops=crops, source="game")

    def read(self, img: np.ndarray, read_positions: Sequence[int] = ()) -> RowResult:
        h, w = img.shape[:2]
        if (w, h) != self.size:
            raise ConfigError("webcam image is %d x %d, the session's webcam points are for "
                              "%d x %d: run tools/session_setup.py columns again"
                              % (w, h, self.size[0], self.size[1]))
        mask, info, ref = self.occupancy(cv2.cvtColor(img, cv2.COLOR_BGR2HSV))
        res = RowResult(occupancy=dict(reference=ref, positions=info))
        for k in range(N if mask is not None else 0):
            if not info[k]["face"]:
                continue
            run = self._face_run(mask, k)
            info[k]["run_px"] = None if run is None else run[1] - run[0]
            if run is None:
                continue
            top = self.top_cover(mask, k)
            info[k]["top"] = round(top, 3)
            if top < self.min_top:
                info[k]["flat"] = True          # white side of a tile lying flat
                continue
            pos = k + 1
            res.standing.append(pos)
            res.rim[pos] = round(self.rim_cover(mask, k), 3)
            (r0, r1), (t, b) = run, self._face_rows(k)
            d = np.array([(r0 + r1) / 2.0, (t + b) / 2.0]) - self.pts[k]
            res.offsets[pos] = round(float(d @ self.e[k]) * self.mm_per_px[k], 2)
            res.boxes[pos] = (r0, t, r1 - r0, b - t)
        if read_positions and self.reader is None:
            raise ConfigError("this HandRowReader has no templates: it cannot read tiles")
        for pos in read_positions:
            if pos in res.boxes:
                res.reads[pos] = self.reader.read_quad(img, self.geo.quad(pos - 1))
        return res
