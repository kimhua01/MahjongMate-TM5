"""TM-camera top view of the touching hand row. Image files only.

Frames
  image      pixels (x right, y down) of the TM camera at the fixed top pose.
  guide      (s, t) mm on the printed guide A (tools/make_placement_guide.py): s along the
             row from tile 1's centre toward tile 17, t across, + toward the FACE SIDE.
  robot      X, Y mm. Method B puts the guide under the arm: robot = tile1 + s u + t n,
             u = unit vector tile 1 -> tile 17, n = u turned -90 deg (the face side).

Table model (image -> guide, on the table plane)
  radial distortion about the image centre, u = c + (p - c) / (1 + k1 r^2) (r in units of
  half the image width), then a similarity s = a ux - b uy + tx, t = b ux + a uy + ty.
  Fitted on the dark guide lines: crosses (tiles 1, 9, 17; empty guide only), seam marks
  (back side), START / END lines, the row line beyond the row ends and the two 100 mm bars
  (their place on the sheet is printed, so s and t are known). Each line gives one number
  (its s or t) at the point where it is found; the 12/07 image fitted this way to <= 1.2 mm.

Tile tops (h = tiles.height_mm above the table)
  A point at height h whose ray hits the table at q (guide mm) lies above
  N + (q - N) / k, k = Zc / (Zc - h); N = the nadir (table point below the camera), Zc = the
  camera height above the table. Exact for a tilted camera too.

Calibration (`two_height`): the same empty guide snapped at the top pose and dz mm higher
(a pure vertical Line). The nadir is the guide point that has the same undistorted image
position in both images; Zc = dz / (rho - 1), rho = mm-per-px ratio high / low. No row
length, no tile placement and no guess of the nadir are needed (12/07 used all three).

Nothing moves; numpy + OpenCV only.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np


class TopError(Exception):
    """The top view could not be measured; the caller falls back to the coordinates."""


# ---- guide A features ----------------------------------------------------------------------
@dataclass(frozen=True)
class Feature:
    """A short dark guide line from a to b (guide mm). `coord` "s" = the line has a constant s
    (measured: its s), "t" = constant t. `kind` for reports and for hiding under tiles."""
    a: Tuple[float, float]
    b: Tuple[float, float]
    coord: str
    value: float
    kind: str
    group: str = ""          # features of one group share a free (s, t) offset (a bar on
                             # a sheet glued by hand: its place is +-1..3 mm)


def guide_a_features(pitch: float = 24.70, tile_t: float = 19.12, n: int = 17,
                     with_crosses: bool = True) -> List[Feature]:
    """The dark lines of placement_guide_A.pdf (layout of tools/make_placement_guide.py)."""
    from tools import make_placement_guide as g
    P, T = pitch, tile_t
    back = -T / 2                                   # back side = negative t (page up)
    f: List[Feature] = []
    if with_crosses:
        for k in (1, 9, n):
            c = (k - 1) * P
            f.append(Feature((c, -3.5), (c, 3.5), "s", c, "cross %d" % k))
            f.append(Feature((c - 3.5, 0.0), (c + 3.5, 0.0), "t", 0.0, "cross %d" % k))
    for j in range(1, n):                           # seam marks, 3 mm on the back side
        s = (j - 0.5) * P
        f.append(Feature((s, back - 0.6), (s, back - 2.6), "s", s, "seam mark %d" % j))
    start, end = -P / 2, (n - 1) * P + P / 2
    for s, name in ((start, "START"), (end, "END")):
        f.append(Feature((s, back - 9.0), (s, back - 1.0), "s", s, name + " back"))
        f.append(Feature((s, T / 2 + 2.0), (s, T / 2 + 9.0), "s", s, name + " face"))
    for s in (start - 12.0, start - 6.0, end + 6.0, end + 12.0):   # row line beyond the ends
        f.append(Feature((s - 2.5, 0.0), (s + 2.5, 0.0), "t", 0.0, "row line"))
    # 100 mm bars: page y 35 = 70 mm on the face side; sheet 1 page x 40 (s0 = start - 14,
    # page x0 14), sheet 2 page x 55 (s0 = cut, page x0 15)
    t_bar = g.ROW_Y - 35.0
    for s0 in (40.0 - 14.0 + start - 14.0, 55.0 - g.CUT_X + g.CUT_A):
        for k in range(11):
            h = 4.0 if k % 5 == 0 else 2.0
            f.append(Feature((s0 + 10 * k, t_bar - h + 0.4), (s0 + 10 * k, t_bar - 0.4), "s",
                             s0 + 10 * k, "bar tick", "bar@%.0f" % s0))
        for x in (25.0, 75.0):
            f.append(Feature((s0 + x - 3, t_bar), (s0 + x + 3, t_bar), "t", t_bar, "bar line",
                             "bar@%.0f" % s0))
    return f


def spaced_features(pitch: float = 35.80, boxes: Sequence[int] = (1, 2, 16, 17),
                    bars_s: Sequence[float] = (5.635, 272.7, 487.5)) -> List[Feature]:
    """The old spaced guide (11/26 - 12/07): crosses of the given boxes and the 3 bars.
    For the 12/07 image (data/lab_1207/camera/top_touch_45.png)."""
    f = []
    for k in boxes:
        c = (k - 1) * pitch
        f.append(Feature((c, -2.5), (c, 2.5), "s", c, "cross %d" % k))
        f.append(Feature((c - 2.5, 0.0), (c + 2.5, 0.0), "t", 0.0, "cross %d" % k))
    for s0 in bars_s:
        for k in range(11):
            h = 4.0 if k % 5 == 0 else 2.0
            f.append(Feature((s0 + 10 * k, 70.0 - h + 0.4), (s0 + 10 * k, 69.6), "s",
                             s0 + 10 * k, "bar tick", "bar@%.0f" % s0))
        for x in (25.0, 75.0):
            f.append(Feature((s0 + x - 3, 70.0), (s0 + x + 3, 70.0), "t", 70.0, "bar line",
                             "bar@%.0f" % s0))
    return f


# ---- the table model -------------------------------------------------------------------------
@dataclass
class TableModel:
    k1: float
    a: float
    b: float
    tx: float
    ty: float
    size: Tuple[int, int]                    # image (width, height)

    @property
    def c(self) -> np.ndarray:
        return np.array([self.size[0] / 2.0, self.size[1] / 2.0])

    @property
    def norm(self) -> float:
        return self.size[0] / 2.0

    def mm_per_px(self) -> float:
        return math.hypot(self.a, self.b)

    def rotation_deg(self) -> float:
        return math.degrees(math.atan2(self.b, self.a))

    def undist(self, p) -> np.ndarray:
        p = np.atleast_2d(np.asarray(p, np.float64))
        d = p - self.c
        r2 = (d ** 2).sum(axis=1, keepdims=True) / self.norm ** 2
        return self.c + d / (1.0 + self.k1 * r2)

    def to_guide(self, p) -> np.ndarray:
        u = self.undist(p)
        return np.stack([self.a * u[:, 0] - self.b * u[:, 1] + self.tx,
                         self.b * u[:, 0] + self.a * u[:, 1] + self.ty], axis=1)

    def undist_from_guide(self, st) -> np.ndarray:
        st = np.atleast_2d(np.asarray(st, np.float64)) - [self.tx, self.ty]
        det = self.a ** 2 + self.b ** 2
        return np.stack([(self.a * st[:, 0] + self.b * st[:, 1]) / det,
                         (-self.b * st[:, 0] + self.a * st[:, 1]) / det], axis=1)

    def to_image(self, st) -> np.ndarray:
        u = self.undist_from_guide(st)
        p = u.copy()
        for _ in range(20):                  # p = c + (u - c)(1 + k1 r(p)^2)
            r2 = ((p - self.c) ** 2).sum(axis=1, keepdims=True) / self.norm ** 2
            p = self.c + (u - self.c) * (1.0 + self.k1 * r2)
        return p

    def as_list(self) -> List[float]:
        return [self.k1, self.a, self.b, self.tx, self.ty]


def _sample(gray: np.ndarray, pts: np.ndarray) -> np.ndarray:
    m = pts.astype(np.float32).reshape(-1, 1, 2)
    return cv2.remap(gray, m[..., 0], m[..., 1], cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=float("nan"))[:, 0]


def find_line(gray: np.ndarray, model: TableModel, feat: Feature, window_px: float,
              min_contrast: float, shift=(0.0, 0.0)) -> Optional[np.ndarray]:
    """Image point on the dark line `feat` (moved by `shift` mm, its group offset) near its
    predicted place (None = not found)."""
    A, B = model.to_image([np.add(feat.a, shift), np.add(feat.b, shift)])
    d = B - A
    L = float(np.linalg.norm(d))
    if L < 3:
        return None
    d /= L
    nrm = np.array([-d[1], d[0]])
    along = A + np.outer(np.linspace(0.1, 0.9, 13) * L, d)            # (13, 2)
    offs = np.arange(-window_px, window_px + 0.01, 0.5)
    prof = np.array([np.nanmean(_sample(gray, along + o * nrm)) for o in offs])
    if not np.all(np.isfinite(prof)):
        return None
    prof = np.convolve(prof, np.ones(3) / 3.0, mode="same")
    prof[0], prof[-1] = prof[1], prof[-2]
    i = int(np.argmin(prof[2:-2])) + 2
    if float(np.median(prof)) - prof[i] < min_contrast:
        return None
    y0, y1, y2 = prof[i - 1], prof[i], prof[i + 1]
    den = y0 - 2 * y1 + y2
    o = offs[i] + (0.5 * 0.5 * (y0 - y2) / den if den > 0 else 0.0)
    return (A + B) / 2.0 + o * nrm


def fit_model(points: Sequence[Tuple[np.ndarray, Feature]], model: TableModel,
              fix_k1: bool = False):
    """Gauss-Newton on the 1-D residuals (found coordinate - printed coordinate), mm.
    Every feature group (a bar) gets its own free (s, t) offset.
    Returns (model, residuals, {group: (ds, dt)})."""
    groups = sorted({f.group for _, f in points if f.group})
    P = np.array([p for p, _ in points])
    idx = np.array([0 if f.coord == "s" else 1 for _, f in points])
    val = np.array([f.value for _, f in points])
    gi = np.array([groups.index(f.group) if f.group else -1 for _, f in points])
    v = np.r_[np.array(model.as_list(), np.float64), np.zeros(2 * len(groups))]
    free = ([] if fix_k1 else [0]) + [1, 2, 3, 4] + list(range(5, 5 + 2 * len(groups)))

    def resid(w):
        m = TableModel(*w[:5], size=model.size)
        g = m.to_guide(P)
        off = np.where(gi >= 0, w[5 + 2 * np.maximum(gi, 0) + idx], 0.0)
        return g[np.arange(len(P)), idx] - val - off

    for _ in range(30):
        r = resid(v)
        J = np.zeros((len(r), len(free)))
        for j, i in enumerate(free):
            e = np.zeros(len(v))
            e[i] = 1e-7 * max(1.0, abs(v[i]))
            J[:, j] = (resid(v + e) - r) / e[i]
        step = np.linalg.lstsq(J, -r, rcond=None)[0]
        v[free] += step
        if np.abs(step).max() < 1e-10:
            break
    offs = {g: (float(v[5 + 2 * k]), float(v[6 + 2 * k])) for k, g in enumerate(groups)}
    return TableModel(*v[:5], size=model.size), resid(v), offs


def initial_model(gray: np.ndarray, feats: Sequence[Feature], mm_per_px: float,
                  rotation_deg: float = 0.0, k1: float = 0.0) -> TableModel:
    """Translation of the guide in the image by template matching of the drawn guide lines
    (scale and rotation given: the fixed top pose); good to a few px for refine()."""
    h, w = gray.shape
    q = 4                                                      # work at 1 / 4 size
    a = mm_per_px * math.cos(math.radians(rotation_deg))
    b = mm_per_px * math.sin(math.radians(rotation_deg))
    Minv = np.linalg.inv(np.array([[a, -b], [b, a]]))
    pts = np.array([p for f in feats for p in (f.a, f.b)]) @ Minv.T   # px, guide (0,0) at 0
    lo = pts.min(axis=0) - 12
    size = pts.max(axis=0) - lo + 12
    tpl = np.zeros((int(size[1] / q) + 1, int(size[0] / q) + 1), np.float32)
    for k in range(0, len(pts), 2):
        pa, pb = (pts[k] - lo) / q, (pts[k + 1] - lo) / q
        cv2.line(tpl, tuple(int(round(v)) for v in pa), tuple(int(round(v)) for v in pb), 1.0, 1)
    small = cv2.resize(255.0 - gray.astype(np.float32), (w // q, h // q),
                       interpolation=cv2.INTER_AREA)
    small = np.maximum(small - cv2.blur(small, (9, 9)), 0).astype(np.float32)
    if tpl.shape[0] >= small.shape[0] or tpl.shape[1] >= small.shape[1]:
        raise TopError("the guide is larger than the image at %.3f mm/px" % mm_per_px)
    res = cv2.matchTemplate(small, tpl, cv2.TM_CCORR_NORMED)
    _, _, _, loc = cv2.minMaxLoc(res)
    p0 = np.array(loc, np.float64) * q - lo                    # image of guide (0, 0)
    m = TableModel(k1, a, b, 0.0, 0.0, (w, h))
    u0 = m.undist([p0])[0]
    return TableModel(k1, a, b, -(a * u0[0] - b * u0[1]), -(b * u0[0] + a * u0[1]), (w, h))


@dataclass
class TableFit:
    model: TableModel
    used: List[Tuple[np.ndarray, Feature]]
    resid_mm: np.ndarray
    missing: List[str] = field(default_factory=list)
    group_offsets: Dict[str, Tuple[float, float]] = field(default_factory=dict)

    def rms_mm(self) -> float:
        return float(np.sqrt(np.mean(self.resid_mm ** 2)))

    def max_mm(self) -> float:
        return float(np.abs(self.resid_mm).max())

    def report(self) -> dict:
        kinds: Dict[str, int] = {}
        for _, f in self.used:
            key = f.kind.split(" ")[0]
            kinds[key] = kinds.get(key, 0) + 1
        return dict(n=len(self.used), by_kind=kinds, rms_mm=round(self.rms_mm(), 3),
                    max_mm=round(self.max_mm(), 3), k1=round(self.model.k1, 5),
                    mm_per_px=round(self.model.mm_per_px(), 5),
                    rotation_deg=round(self.model.rotation_deg(), 3), missing=len(self.missing),
                    group_offsets_mm={g: [round(a, 2), round(b, 2)]
                                      for g, (a, b) in self.group_offsets.items()})


def refine(gray: np.ndarray, feats: Sequence[Feature], model: TableModel,
           windows=(20.0, 8.0, 5.0), min_contrast: float = 12.0, fix_k1: bool = False,
           min_points: int = 12, outlier_mm: float = 1.0) -> TableFit:
    """Find every feature near its predicted place, fit, repeat with a smaller window;
    features more than outlier_mm off the fit are dropped (the worst first)."""
    m, offs = model, {}
    for win in windows:
        found = []
        for f in feats:
            p = find_line(gray, m, f, win, min_contrast, offs.get(f.group, (0.0, 0.0)))
            if p is not None:
                found.append((p, f))
        if len(found) < min_points:
            raise TopError("only %d guide lines found (need %d): is the guide in view and lit?"
                           % (len(found), min_points))
        m, r, offs = fit_model(found, m, fix_k1)
        while np.abs(r).max() > outlier_mm and len(found) > min_points:
            found.pop(int(np.argmax(np.abs(r))))
            m, r, offs = fit_model(found, m, fix_k1)
    names = {id(f) for _, f in found}
    return TableFit(m, found, r, [f.kind for f in feats if id(f) not in names], offs)


# ---- two-height calibration ------------------------------------------------------------
def two_height(fit_lo: TableModel, fit_hi: TableModel, dz_mm: float) -> Tuple[np.ndarray, float]:
    """(nadir in guide mm, Zc above the table at the LOW image) from the same guide seen at
    two TCP heights dz_mm apart (pure vertical move, same orientation)."""
    rho = fit_hi.mm_per_px() / fit_lo.mm_per_px()
    if rho <= 1.0:
        raise TopError("the high image is not farther away (mm/px ratio %.4f)" % rho)
    zc = dz_mm / (rho - 1.0)

    # guide point X with the same undistorted image position u in both: X = M_i u + T_i
    def MT(m):
        return np.array([[m.a, -m.b], [m.b, m.a]]), np.array([m.tx, m.ty])
    M1, T1 = MT(fit_lo)
    M2, T2 = MT(fit_hi)
    u = np.linalg.solve(M1 - M2, T2 - T1)
    return M1 @ u + T1, float(zc)


def to_top(q_st: np.ndarray, nadir: np.ndarray, zc: float, h: float) -> np.ndarray:
    """Guide position of a point at height h whose ray meets the table at q_st."""
    k = zc / (zc - h)
    return nadir + (np.asarray(q_st, np.float64) - nadir) / k


def from_top(st: np.ndarray, nadir: np.ndarray, zc: float, h: float) -> np.ndarray:
    """Inverse of to_top: where the ray through a top point at guide st meets the table."""
    k = zc / (zc - h)
    return nadir + (np.asarray(st, np.float64) - nadir) * k


# ---- tile tops of the touching row ------------------------------------------------------
@dataclass
class RowTops:
    seams_s: List[float]                      # true s of the 16 seams (top plane, mm)
    centres_st: List[Tuple[float, float]]     # 17 tile centres (guide mm, top plane)
    widths_mm: List[float]                    # 15 inner tile widths
    across_t: float                           # centre line t of the tops (mm)
    problems: List[str]

    def width_sd(self) -> float:
        return float(np.std(self.widths_mm, ddof=1)) if len(self.widths_mm) > 1 else float("nan")


def measure_tops(gray: np.ndarray, model: TableModel, nadir: np.ndarray, zc: float,
                 pitch: float, tile_t: float, tile_h: float, n: int = 17,
                 search_mm: float = 6.0, min_depth: float = 6.0, origin_s: float = 0.0
                 ) -> RowTops:
    """Seams between the touching tops (dark lines in the ivory front part of the tops) and
    the front / back top edges, all corrected to their true place (height tile_h)."""
    problems: List[str] = []
    mpp = model.mm_per_px()

    def img_of_top(st):
        return model.to_image(from_top(np.atleast_2d(st), nadir, zc, tile_h))

    seams = []
    for j in range(1, n):
        s_exp = origin_s + (j - 0.5) * pitch
        ss = np.arange(s_exp - search_mm, s_exp + search_mm + 1e-9, mpp / 2)
        prof = []
        for s in ss:                     # ivory front part of the top: t 0 .. 0.35 T
            pts = img_of_top(np.stack([np.full(7, s), np.linspace(0.0, 0.35 * tile_t, 7)], 1))
            prof.append(np.nanmean(_sample(gray, pts)))
        prof = np.convolve(np.asarray(prof), np.ones(3) / 3.0, mode="same")
        prof[0], prof[-1] = prof[1], prof[-2]
        i = int(np.argmin(prof[2:-2])) + 2
        depth = float(np.percentile(prof, 80)) - prof[i]
        if depth < min_depth:
            problems.append("seam %d|%d not found (depth %.1f grey levels)" % (j, j + 1, depth))
            seams.append(float("nan"))
            continue
        y0, y1, y2 = prof[i - 1], prof[i], prof[i + 1]
        den = y0 - 2 * y1 + y2
        seams.append(float(ss[i] + (0.5 * (y0 - y2) / den * (ss[1] - ss[0]) if den > 0 else 0.0)))
    sm = np.asarray(seams)
    ok = np.isfinite(sm)
    if ok.sum() >= 2:
        j = np.arange(1, n)[ok]
        pitch_fit, b0 = np.polyfit(j, sm[ok], 1)
    else:
        pitch_fit, b0 = pitch, origin_s - 0.5 * pitch
    bounds = np.concatenate([[b0], np.where(ok, sm, pitch_fit * np.arange(1, n) + b0),
                             [b0 + n * pitch_fit]])
    cen_s = (bounds[:-1] + bounds[1:]) / 2.0
    widths = list(np.diff(sm)[np.isfinite(np.diff(sm))])

    # front / back top edges at every tile centre: profile along t through the top
    tt = np.arange(-tile_t / 2 - 5.0, tile_t / 2 + 5.0, mpp / 2)
    backs, fronts = [], []
    for s in cen_s:
        pts = img_of_top(np.stack([np.full(len(tt), s), tt], 1))
        pts2 = img_of_top(np.stack([np.full(len(tt), s + 4.0), tt], 1))
        pts3 = img_of_top(np.stack([np.full(len(tt), s - 4.0), tt], 1))
        prof = np.nanmean([_sample(gray, p) for p in (pts, pts2, pts3)], axis=0)
        step = np.full(len(prof), np.nan)
        for i in range(3, len(prof) - 3):
            step[i] = prof[i + 1:i + 4].mean() - prof[i - 3:i].mean()
        # back edge: back face -> green top; front edge: ivory top -> dark front (both
        # bright -> dark going toward the face side, as on 12/07), each within +-4 mm
        wb = np.abs(tt + tile_t / 2) <= 4.0
        wf = np.abs(tt - tile_t / 2) <= 4.0
        ib = np.flatnonzero(wb)[int(np.nanargmin(step[wb]))]
        jf = np.flatnonzero(wf)[int(np.nanargmin(step[wf]))]
        backs.append(float(tt[ib]))
        fronts.append(float(tt[jf]))
    mid = (np.asarray(backs) + np.asarray(fronts)) / 2.0
    depth = np.median(np.asarray(fronts) - np.asarray(backs))
    if abs(depth - tile_t) > 3.0:
        problems.append("tile-top depth %.1f mm, expected %.1f" % (depth, tile_t))
    t_line = float(np.median(mid))
    cen = [(float(s), t_line) for s in cen_s]
    return RowTops(list(map(float, sm)), cen, [float(x) for x in widths], t_line, problems)


# ---- guide <-> robot -------------------------------------------------------------------------
def guide_axes(tile1_xy, tile17_xy) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    p1, p17 = np.asarray(tile1_xy, np.float64), np.asarray(tile17_xy, np.float64)
    u = (p17 - p1) / np.linalg.norm(p17 - p1)
    nf = np.array([u[1], -u[0]])                  # u turned -90 deg = the face side
    return p1, u, nf


def guide_to_robot(st, tile1_xy, tile17_xy) -> np.ndarray:
    p1, u, nf = guide_axes(tile1_xy, tile17_xy)
    st = np.atleast_2d(np.asarray(st, np.float64))
    return p1 + np.outer(st[:, 0], u) + np.outer(st[:, 1], nf)


def robot_to_guide(xy, tile1_xy, tile17_xy) -> np.ndarray:
    p1, u, nf = guide_axes(tile1_xy, tile17_xy)
    d = np.atleast_2d(np.asarray(xy, np.float64)) - p1
    return np.stack([d @ u, d @ nf], axis=1)


def model_from_anchor(origin_px, size, mm_per_px: float, rotation_deg: float = 0.0,
                      k1: float = 0.0) -> TableModel:
    """Model with guide (0, 0) at image point origin_px (a start for refine())."""
    a = mm_per_px * math.cos(math.radians(rotation_deg))
    b = mm_per_px * math.sin(math.radians(rotation_deg))
    m = TableModel(k1, a, b, 0.0, 0.0, tuple(size))
    u0 = m.undist([origin_px])[0]
    return TableModel(k1, a, b, -(a * u0[0] - b * u0[1]), -(b * u0[0] + a * u0[1]), tuple(size))


def retarget(model: TableModel, old_row, new_row) -> TableModel:
    """The same camera model for another guide placement: old guide -> robot (method B
    points old_row = (tile1, tile17)) -> new guide (new_row). Both guides map to the robot
    frame with the same handedness, so the change is a rotation + shift."""
    pts = np.array([[0.0, 0.0], [100.0, 0.0], [0.0, 100.0]])
    new = robot_to_guide(guide_to_robot(pts, *old_row), *new_row)
    R = np.linalg.lstsq(np.c_[pts, np.ones(3)], new, rcond=None)[0]   # new = [s t 1] R
    A, T = R[:2].T, R[2]
    M = A @ np.array([[model.a, -model.b], [model.b, model.a]])
    t = A @ np.array([model.tx, model.ty]) + T
    return TableModel(model.k1, float(M[0, 0]), float(M[1, 0]), float(t[0]), float(t[1]),
                      model.size)


# ---- calibration and localization from the config --------------------------------------
def prior_model(top_cfg: dict, row) -> TableModel:
    """Start model for today's guide (method-B row `row` = (tile1, tile17)) from the prior."""
    p = top_cfg["prior"]
    m = TableModel(p["k1"], p["a"], p["b"], p["tx"], p["ty"], tuple(p["size"]))
    return retarget(m, p["old_row"], row)


def scaled(model: TableModel, factor: float) -> TableModel:
    """The model of an image taken farther away: mm per px x factor about the image centre."""
    c = model.c
    u = model.undist([c])[0]
    st = model.to_guide([c])[0]
    a, b = model.a * factor, model.b * factor
    return TableModel(model.k1, a, b, st[0] - (a * u[0] - b * u[1]),
                      st[1] - (b * u[0] + a * u[1]), model.size)


def calibrate(gray_lo: np.ndarray, gray_hi: np.ndarray, start: TableModel, dz_mm: float,
              zc_guess: float, feats: Sequence[Feature], min_contrast: float,
              hi_is_top: bool = False) -> dict:
    """Two-height calibration on the empty guide. Returns the fits, nadir (guide) and Zc.

    One of the two images is taken at the top pose; `start` and `zc_guess` are for that one.
    Normal: the top pose is the low image, the other one dz_mm higher. hi_is_top (backup when
    TMflow refuses the higher pose): the top pose is the high image, the other one dz_mm
    lower. Returned: lo, hi (fits), top (the fit at the top pose, = lo or hi), nadir (guide),
    zc (camera height above the table AT THE TOP POSE), zc_lo (at the low image)."""
    g_top, g_other = (gray_hi, gray_lo) if hi_is_top else (gray_lo, gray_hi)
    factor = (zc_guess - dz_mm) / zc_guess if hi_is_top else (zc_guess + dz_mm) / zc_guess
    top = refine(g_top, feats, start, windows=(30.0, 12.0, 5.0), min_contrast=min_contrast)
    oth = refine(g_other, feats, scaled(top.model, factor), windows=(30.0, 12.0, 5.0),
                 min_contrast=min_contrast)
    # one lens term for both images (same camera): refit the other image with the top k1
    m = TableModel(top.model.k1, oth.model.a, oth.model.b, oth.model.tx, oth.model.ty,
                   oth.model.size)
    oth2 = refine(g_other, feats, m, windows=(5.0,), min_contrast=min_contrast, fix_k1=True)
    lo, hi = (oth2, top) if hi_is_top else (top, oth2)
    nadir, zc_lo = two_height(lo.model, hi.model, dz_mm)
    return dict(lo=lo, hi=hi, top=top, nadir=nadir, zc_lo=zc_lo,
                zc=zc_lo + dz_mm if hi_is_top else zc_lo)


@dataclass
class Located:
    centres_xy: List[Tuple[float, float]]        # 17 tile centres, robot frame
    centres_st: List[Tuple[float, float]]        # guide frame
    tops: RowTops
    fit: TableFit
    problems: List[str]

    @property
    def ok(self) -> bool:
        return not self.problems


def locate(gray: np.ndarray, calib: dict, row, top_cfg: dict, pitch: float, tile_t: float,
           tile_h: float, coordinates_xy: Optional[Sequence[Sequence[float]]] = None,
           start: Optional[TableModel] = None) -> Located:
    """17 tile centres of the touching row from one image at the top pose.

    calib: the calibration JSON (k1, model, nadir_xy, zc_mm, row). The guide lines in view
    (seam marks, START / END, bars, row line ends) give today's table model with the
    calibrated k1; the nadir and Zc come from the calibration (same pose). Problems (any
    one = do not use the camera): table fit rms, seam count, width sd, difference to the
    coordinates row."""
    m0 = start or retarget(TableModel(calib["k1"], *calib["model"], size=tuple(calib["size"])),
                           calib["row"], row)
    feats = guide_a_features(pitch, tile_t, with_crosses=False)
    problems: List[str] = []
    fit = refine(gray, feats, m0, windows=(12.0, 5.0), min_contrast=top_cfg["min_contrast"],
                 fix_k1=True)
    if fit.rms_mm() > top_cfg["fit_max_rms_mm"]:
        problems.append("guide fit rms %.2f mm > %.2f" % (fit.rms_mm(), top_cfg["fit_max_rms_mm"]))
    nadir = robot_to_guide([calib["nadir_xy"]], *row)[0]
    tops = measure_tops(gray, fit.model, nadir, calib["zc_mm"], pitch, tile_t, tile_h)
    problems += tops.problems
    n_seams = int(np.isfinite(tops.seams_s).sum())
    if n_seams != 16:
        problems.append("%d seams found, need 16" % n_seams)
    if not tops.widths_mm or tops.width_sd() > top_cfg["max_width_sd_mm"]:
        problems.append("tile width sd %.2f mm > %.2f" % (tops.width_sd(),
                                                          top_cfg["max_width_sd_mm"]))
    xy = guide_to_robot(tops.centres_st, *row)
    if coordinates_xy is not None:
        d = np.linalg.norm(xy - np.asarray(coordinates_xy, np.float64), axis=1)
        if d.max() > top_cfg["max_diff_to_coordinates_mm"]:
            problems.append("position %d is %.1f mm from the coordinates row (max %.1f)"
                            % (int(np.argmax(d)) + 1, d.max(),
                               top_cfg["max_diff_to_coordinates_mm"]))
    return Located([tuple(map(float, p)) for p in xy], tops.centres_st, tops, fit, problems)


def exposure_problems(gray: np.ndarray, max_saturated: float, min_p99: float) -> List[str]:
    """One snap checks the shared job1 exposure. 12/03 (over-exposed): 13-93 % of the
    pixels >= 250; 12/07 (good): 0.0 %, 99th percentile 200."""
    sat = float((gray >= 250).mean())
    p99 = float(np.percentile(gray, 99))
    out = []
    if sat > max_saturated:
        out.append("over-exposed: %.1f %% of the pixels are white (max %.1f %%): job1 "
                   "exposure changed" % (100 * sat, 100 * max_saturated))
    if p99 < min_p99:
        out.append("too dark: 99th percentile %.0f < %.0f: job1 exposure or light changed"
                   % (p99, min_p99))
    return out
