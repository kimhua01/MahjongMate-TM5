"""Part C feasibility: where do the standing tiles stand, from a top-down TM image?

Images at one pose above position 9 (as in the lab procedure, row along the long side):
  row_top_guide  the taped guide without tiles: 17 box crosses with known table XY
                 (the taught row: tile 1 / tile 17 of that session's layout file)
  row_top_17     17 standing tiles
  row_top_gaps   positions 4, 9, 15 empty
Method:
 1. Crosses: dark guide lines (Otsu on gray) enclose two white half-boxes per box (the
    row line runs through every cross); box centre = midpoint of the pair's centroids.
    Exactly 17 boxes, else stop (give 17 points by hand with --crosses).
 2. Pixel -> table XY: the 17 crosses lie on ONE line, so a homography cannot be fitted
    (undetermined across the row). Fitted instead: a mirrored similarity
    X + iY = a * conj(u + iv) + b (scale, rotation, shift; a camera looking down maps the
    image mirrored onto the table, HW3 pixel_to_robot H has det < 0). Across-row scale
    and tilt are therefore ASSUMED; `guide_scales` checks them (report only): the box
    lines across (19.12 mm) and along (24.73 mm) the row, and the 100 mm bars.
 3. Height: the tops are tiles.height_mm (H = 32.8) above the table, so they look
    larger and farther from the nadir N (image point straight below the camera):
        p_top = N + (p_table - N) * k,  k = Zc / (Zc - H)
    Corrected about c (image centre, or the estimated nadir):
        p_table = c + (p_top - c) / k.
    Error of the image-centre approximation: |N - c| * H / Zc px.
    Zc and N (along the row) come from the images themselves: with the tiles on their
    crosses, (p_top - p_cross) = (k - 1) (p_cross - N); along the row this is a
    straight-line fit (pixels only), iterated with the tile positions it finds.
 4. Tile tops: the green back layer (our tiles have green backs; ivory on the white
    guide paper has too little contrast). Green pixels are measured per position, in the
    table frame after the height correction, in two windows:
      window  +-pitch/2 along and across (everything green near the position;
              its area vs position 9 shows back / end faces seen in perspective)
      clip    the expected top face +- vision.row_top.clip_margin_mm (12/01:
              cuts the green back / end faces seen in perspective)
      edge    the green region that holds the tile's top (connected pixels): its edge
              AWAY from the nadir is the top face's edge (the end face seen in
              perspective lies on the nadir side), so centre = far edge -/+ W/2; under
              the camera (no end face seen) the middle of both edges
    -> along / across difference to the taught position. Present if the clip area
    >= min_blob_frac of a tile top (W x T). "merged": the region also holds a
    neighbour's top (gap covered), the values are not usable.
 5. Seen from above, a tile's end face toward the nadir is visible; it covers the gap
    to the next tile once the gap is narrower than H * d / Zc (d = along distance to the
    nadir). Positions with d >= Zc * gap / H are marked "not separated": their green can
    run into the neighbour's (another pose above them is needed).
Across the row the green centre is not the tile centre (the green layer is the back
part of the thickness): across values have a common bias; reported raw and minus the
median. Works on image files; nothing moves.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from common.config import Config, ConfigError

KEYS = ["vision.row_top.green_h_range", "vision.row_top.green_s_min",
        "vision.row_top.green_v_min", "vision.row_top.min_blob_frac",
        "vision.row_top.clip_margin_mm",
        "tiles.width_mm", "tiles.thickness_mm", "tiles.height_mm"]
N = 17
BOX_W, BOX_T = 24.73, 19.12          # printed guide box (tools/make_placement_guide.py)


class RowTopError(Exception):
    """The image cannot be used (crosses or tiles not found as expected)."""


# ---- 1. crosses -------------------------------------------------------------------------
def find_crosses(guide: np.ndarray) -> List[Tuple[float, float]]:
    """Centres of the 17 guide boxes in the image, sorted by image u (left to right)."""
    gray = cv2.cvtColor(guide, cv2.COLOR_BGR2GRAY)
    _, white = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    n, lab, stats, cents = cv2.connectedComponentsWithStats(white, connectivity=4)
    cand = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if h == 0 or area < 30:
            continue
        if area / float(w * h) > 0.75 and 1.6 <= w / float(h) <= 4.5:
            cand.append((i, float(area), cents[i]))
    if len(cand) < 2 * N:
        raise RowTopError("guide image: found %d half-box regions, need %d (two per box). "
                          "Give the 17 cross points with --crosses" % (len(cand), 2 * N))
    med = float(np.median([a for _, a, _ in cand]))
    cand = [c for c in cand if 0.6 * med <= c[1] <= 1.6 * med]
    used, boxes = set(), []
    for i, a, c in sorted(cand, key=lambda t: (t[2][0], t[2][1])):
        if i in used:
            continue
        best, bd = None, None
        for j, b, d in cand:
            if j == i or j in used:
                continue
            du, dv = abs(d[0] - c[0]), abs(d[1] - c[1])
            if du < 0.25 * math.sqrt(med) and (bd is None or dv < bd):
                best, bd = (j, d), dv
        if best is None:
            continue
        used |= {i, best[0]}
        boxes.append(((c[0] + best[1][0]) / 2.0, (c[1] + best[1][1]) / 2.0))
    if len(boxes) != N:
        raise RowTopError("guide image: found %d boxes, need %d. Give the 17 cross points "
                          "with --crosses" % (len(boxes), N))
    return sorted(boxes)


# ---- 2. pixel -> table ---------------------------------------------------------------
@dataclass
class Similarity:
    """X + iY = a * conj(u + iv) + b (mirrored similarity)."""
    a: complex
    b: complex
    rms_mm: float
    max_mm: float

    @property
    def mm_per_px(self) -> float:
        return abs(self.a)

    def __call__(self, u: float, v: float) -> Tuple[float, float]:
        z = self.a * complex(u, -v) + self.b
        return z.real, z.imag

    def many(self, uv: np.ndarray) -> np.ndarray:
        z = self.a * (uv[:, 0] - 1j * uv[:, 1]) + self.b
        return np.stack([z.real, z.imag], axis=1)

    def inverse(self, x: float, y: float) -> Tuple[float, float]:
        z = np.conj((complex(x, y) - self.b) / self.a)
        return float(z.real), float(z.imag)


def fit_similarity(px: Sequence[Sequence[float]], xy: Sequence[Sequence[float]]) -> Similarity:
    zp = np.array([complex(u, -v) for u, v in px])
    zx = np.array([complex(x, y) for x, y in xy])
    A = np.vstack([zp, np.ones_like(zp)]).T
    (a, b), *_ = np.linalg.lstsq(A, zx, rcond=None)
    r = np.abs(A @ np.array([a, b]) - zx)
    return Similarity(complex(a), complex(b), float(np.sqrt(np.mean(r ** 2))), float(r.max()))


# ---- sub-pixel line positions (guide scale check) ---------------------------------------
def _sample(gray: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Bilinear gray values at float pixel points (N, 2); NaN outside the image."""
    h, w = gray.shape
    x, y = pts[:, 0], pts[:, 1]
    ok = (x >= 0) & (y >= 0) & (x < w - 1) & (y < h - 1)
    out = np.full(len(pts), np.nan)
    x0, y0 = np.floor(x[ok]).astype(int), np.floor(y[ok]).astype(int)
    fx, fy = x[ok] - x0, y[ok] - y0
    g = gray.astype(np.float64)
    out[ok] = (g[y0, x0] * (1 - fx) * (1 - fy) + g[y0, x0 + 1] * fx * (1 - fy)
               + g[y0 + 1, x0] * (1 - fx) * fy + g[y0 + 1, x0 + 1] * fx * fy)
    return out


def _line_centre(gray, origin, direction, t0, t1, step=0.2) -> Optional[float]:
    """Darkness-weighted centre (px along `direction` from `origin`) of the dark line
    between t0 and t1 px; None if the profile leaves the image or has no line."""
    t = np.arange(t0, t1, step)
    vals = _sample(gray, np.asarray(origin) + np.outer(t, direction))
    if np.isnan(vals).any():
        return None
    d = 255.0 - vals
    bg, peak = np.percentile(d, 20), d.max()
    if peak - bg < 40:
        return None
    wgt = np.clip(d - bg - 0.3 * (peak - bg), 0, None)
    return float((wgt * t).sum() / wgt.sum())


def _peaks(gray, origin, direction, t0, t1, step=0.2) -> Optional[List[float]]:
    """Centres of all dark lines crossing the profile (half-maximum runs)."""
    t = np.arange(t0, t1, step)
    vals = _sample(gray, np.asarray(origin) + np.outer(t, direction))
    if np.isnan(vals).any():
        return None
    d = 255.0 - vals
    bg, peak = np.percentile(d, 20), d.max()
    if peak - bg < 40:
        return []
    on = d > bg + 0.5 * (peak - bg)
    out, k = [], 0
    while k < len(t):
        if on[k]:
            j = k
            while j < len(t) and on[j]:
                j += 1
            w = d[k:j] - bg
            out.append(float((w * t[k:j]).sum() / w.sum()))
            k = j
        else:
            k += 1
    return out


# ---- the analysis ------------------------------------------------------------------------
@dataclass
class PosResult:
    present: bool
    merged: bool                      # its green region also holds a neighbour's top
    area_window_mm2: float
    area_clip_mm2: float
    along_window: Optional[float]     # centroid of all green within +-pitch/2
    along_clip: Optional[float]       # centroid inside the expected top face + margin
    along_edge: Optional[float]       # far edge - W/2 (both edges under the camera)
    across_clip: Optional[float]
    px_top: Optional[float] = None    # top centre along the image row line (edge method)


@dataclass
class RowTopResult:
    pos: Dict[int, PosResult]
    zc_mm: float
    center: Tuple[float, float]

    @property
    def found(self) -> List[int]:
        return [p for p, r in self.pos.items() if r.present]

    @property
    def empty(self) -> List[int]:
        return [p for p, r in self.pos.items() if not r.present]

    def across_minus_median(self) -> Dict[int, float]:
        vals = {p: r.across_clip for p, r in self.pos.items() if r.present}
        med = float(np.median(list(vals.values()))) if vals else 0.0
        return {p: round(v - med, 2) for p, v in vals.items()}


class RowTop:
    def __init__(self, cfg: Config, taught_xy: Sequence[Sequence[float]],
                 crosses_px: Sequence[Sequence[float]], image_size: Tuple[int, int],
                 pos1: str = "left"):
        """`crosses_px` sorted left to right; `pos1`: image side of position 1."""
        cfg.require(KEYS)
        if pos1 not in ("left", "right"):
            raise ValueError("pos1 must be 'left' or 'right'")
        if len(taught_xy) != N or len(crosses_px) != N:
            raise RowTopError("need %d taught positions and %d crosses" % (N, N))
        self.cfg = cfg
        self.h = cfg.get("tiles.height_mm", float)
        self.tile_w = cfg.get("tiles.width_mm", float)
        self.tile_t = cfg.get("tiles.thickness_mm", float)
        self.min_frac = cfg.get("vision.row_top.min_blob_frac", float)
        self.margin = cfg.get("vision.row_top.clip_margin_mm", float)
        self.taught = np.array([tuple(map(float, p)) for p in taught_xy])
        self.crosses = np.array([tuple(map(float, p)) for p in (
            crosses_px if pos1 == "left" else list(crosses_px)[::-1])])
        self.fit = fit_similarity(self.crosses, self.taught)
        self.c = (image_size[0] / 2.0, image_size[1] / 2.0)
        L = float(np.linalg.norm(self.taught[-1] - self.taught[0]))
        self.u = (self.taught[-1] - self.taught[0]) / L               # along the row, 1 -> 17
        self.n = np.array([-self.u[1], self.u[0]])
        self.pitch = L / (N - 1)
        self.gap = self.pitch - self.tile_w
        e = self.crosses[-1] - self.crosses[0]
        self.e = e / np.linalg.norm(e)                               # row direction in the image
        # table direction u seen in the image along e: +1 if position 17 is in +e
        self.ue = 1.0 if (self.crosses[-1] - self.crosses[0]) @ self.e > 0 else -1.0

    # ---- geometry --------------------------------------------------------------------
    def to_table(self, uv, zc: float, center=None) -> np.ndarray:
        """Table XY of image points on the tile tops (height correction about `center`)."""
        c = np.array(center or self.c)
        uv = np.atleast_2d(np.asarray(uv, float))
        return self.fit.many(c + (uv - c) * (zc - self.h) / zc)

    def center_from_nadir(self, nadir_along_px: float) -> Tuple[float, float]:
        return tuple(np.array(self.c) + nadir_along_px * self.e)

    def inverse_top(self, pos: int, r: "PosResult", zc: float) -> Tuple[float, float]:
        """Image point of a measured top (edge method), for marking the image."""
        xy = self.taught[pos - 1] + (r.along_edge or 0.0) * self.u + (r.across_clip or 0.0) * self.n
        u, v = self.fit.inverse(*xy)
        k = zc / (zc - self.h)
        return self.c[0] + (u - self.c[0]) * k, self.c[1] + (v - self.c[1]) * k

    def nadir_xy(self, nadir_along_px: float) -> np.ndarray:
        return np.array(self.fit(*self.center_from_nadir(nadir_along_px)))

    def separated(self, zc: float, nadir_along_px: float) -> List[int]:
        """Positions whose gap to the next tile toward the nadir is still seen (step 5)."""
        g = self.nadir_xy(nadir_along_px)
        limit = zc * self.gap / self.h
        return [k + 1 for k in range(N) if abs((self.taught[k] - g) @ self.u) < limit]

    def green_mask(self, img: np.ndarray) -> np.ndarray:
        lo, hi = self.cfg.get_vector("vision.row_top.green_h_range", 2)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        m = ((hsv[:, :, 0] >= lo) & (hsv[:, :, 0] <= hi)
             & (hsv[:, :, 1] >= self.cfg.get("vision.row_top.green_s_min", int))
             & (hsv[:, :, 2] >= self.cfg.get("vision.row_top.green_v_min", int)))
        return cv2.morphologyEx(m.astype(np.uint8) * 255, cv2.MORPH_OPEN,
                                np.ones((3, 3), np.uint8))

    # ---- 3. + 4. -------------------------------------------------------------------------
    def measure(self, img: np.ndarray, zc: float, nadir_along_px: Optional[float] = None
                ) -> RowTopResult:
        """Per position: window / clip centroids and the edge estimate (step 4).
        `nadir_along_px` None: height correction about the image centre."""
        center = None if nadir_along_px is None else self.center_from_nadir(nadir_along_px)
        nad = self.nadir_xy(nadir_along_px or 0.0)
        mask = self.green_mask(img)
        _, lab = cv2.connectedComponents(mask, connectivity=8)
        ys, xs = np.nonzero(mask)
        uv = np.stack([xs, ys], axis=1).astype(np.float64)
        labels = lab[ys, xs]
        xy = self.to_table(uv, zc, center) if len(uv) else np.zeros((0, 2))
        mm_top = self.fit.mm_per_px * (zc - self.h) / zc               # mm per px on the tops
        need = self.min_frac * self.tile_w * self.tile_t
        k_px = zc / (zc - self.h)
        w_px = self.tile_w / self.fit.mm_per_px * k_px                 # tile width on the tops
        comp, out = {}, {}
        for k in range(N):
            d = xy - self.taught[k]
            al, ac = d @ self.u, d @ self.n
            win = (np.abs(al) <= self.pitch / 2) & (np.abs(ac) <= self.pitch / 2)
            clip = ((np.abs(al) <= self.tile_w / 2 + self.margin)
                    & (np.abs(ac) <= self.tile_t / 2 + self.margin))
            a_clip = float(clip.sum()) * mm_top ** 2
            if a_clip < need:
                out[k + 1] = PosResult(False, False, 0.0, round(a_clip, 1), None, None, None,
                                       None)
                continue
            c = int(np.bincount(labels[clip]).argmax())                # its green region
            comp[k + 1] = c
            sel = labels == c
            a_sel, pe = al[sel], uv[sel] @ self.e
            lo = float(np.percentile(a_sel, 0.2)) - mm_top / 2
            hi = float(np.percentile(a_sel, 99.8)) + mm_top / 2
            plo = float(np.percentile(pe, 0.2)) - 0.5
            phi = float(np.percentile(pe, 99.8)) + 0.5
            dn = float((nad - self.taught[k]) @ self.u)                # nadir, along, from k
            if abs(dn) < self.tile_w / 2:                              # no end face seen
                edge, top_px = (lo + hi) / 2, (plo + phi) / 2
            elif dn < 0:                                               # far side is +u
                edge = hi - self.tile_w / 2
                top_px = (phi - w_px / 2) if self.ue > 0 else (plo + w_px / 2)
            else:
                edge = lo + self.tile_w / 2
                top_px = (plo + w_px / 2) if self.ue > 0 else (phi - w_px / 2)
            out[k + 1] = PosResult(
                True, False, round(float(win.sum()) * mm_top ** 2, 1), round(a_clip, 1),
                round(float(al[win].mean()), 2), round(float(al[clip].mean()), 2), round(float(edge), 2),
                round(float(ac[clip].mean()), 2), top_px)
        for p, c in comp.items():                                      # shared region = merged
            if sum(1 for q in comp.values() if q == c) > 1:
                out[p].merged, out[p].along_edge, out[p].px_top = True, None, None
        return RowTopResult(out, zc, tuple(center or self.c))

    def estimate(self, img: np.ndarray, zc0: float, rounds: int = 6) -> dict:
        """Zc and the nadir (along the image row line) from tops vs crosses, pixels only:
        (top - cross) = (k - 1) (cross - N) along the row, separated unmerged positions,
        iterated (the edge method needs k and N)."""
        zc, nadir, used, k = float(zc0), 0.0, [], None
        for _ in range(rounds):
            res = self.measure(img, zc, nadir)
            sep = set(self.separated(zc, nadir))
            ps = [p for p in res.found if p in sep and not res.pos[p].merged]
            if len(ps) < 5:
                return dict(k=None, zc_mm=None, nadir_along_px=None, used=ps)
            s = np.array([(self.crosses[p - 1] - self.c) @ self.e for p in ps])
            d = np.array([res.pos[p].px_top - self.crosses[p - 1] @ self.e for p in ps])
            (slope, icpt), cov = np.polyfit(s, d, 1, cov=True)
            if slope <= 0:
                return dict(k=float(1 + slope), zc_mm=None, nadir_along_px=None, used=ps)
            k = 1.0 + slope
            zc, nadir, used = self.h * k / (k - 1), float(-icpt / slope), ps
            sd_slope = float(np.sqrt(cov[0, 0]))
        # Zc = H k / (k - 1) = H (1 + 1 / slope): dZc = H / slope^2 * d(slope)
        return dict(k=round(float(k), 4), zc_mm=round(float(zc), 1),
                    nadir_along_px=round(float(nadir), 1),
                    zc_sd_mm=round(float(self.h / (k - 1) ** 2 * sd_slope), 1), used=used)

    # ---- guide scale check -----------------------------------------------------------
    def guide_scales(self, guide: np.ndarray, bars_s: Sequence[float] = (),
                     bar_across: float = -70.0) -> dict:
        """mm per px along and across the row from the box lines, and from the 100 mm bars."""
        gray = cv2.cvtColor(guide, cv2.COLOR_BGR2GRAY)
        s0 = self.fit.mm_per_px
        en = np.array([-self.e[1], self.e[0]])                      # image normal to the row
        along, across = [], []
        for c in self.crosses:
            for o in (-8.0, 8.0):                                   # across: box top / bottom
                p = c + (o / s0) * self.e
                t1 = _line_centre(gray, p, en, (-BOX_T / 2 - 3) / s0, (-BOX_T / 2 + 3) / s0)
                t2 = _line_centre(gray, p, en, (BOX_T / 2 - 3) / s0, (BOX_T / 2 + 3) / s0)
                if t1 is not None and t2 is not None:
                    across.append(BOX_T / (t2 - t1))
            for o in (-5.0, 5.0):                                   # along: box sides
                p = c + (o / s0) * en
                t1 = _line_centre(gray, p, self.e, (-BOX_W / 2 - 3) / s0, (-BOX_W / 2 + 3) / s0)
                t2 = _line_centre(gray, p, self.e, (BOX_W / 2 - 3) / s0, (BOX_W / 2 + 3) / s0)
                if t1 is not None and t2 is not None:
                    along.append(BOX_W / (t2 - t1))
        out = dict(fit_mm_per_px=round(s0, 5),
                   boxes_along_mm_per_px=round(float(np.median(along)), 5) if along else None,
                   boxes_across_mm_per_px=round(float(np.median(across)), 5) if across else None,
                   boxes_measured=dict(along=len(along), across=len(across)), bars=[])
        if along and across:
            out["across_over_along"] = round(float(np.median(across) / np.median(along)), 4)
        for i, s in enumerate(bars_s, 1):
            best = None
            for da in np.arange(0.3, 1.8, 0.3):                     # inside the ticks
                xy0 = self.taught[0] + s * self.u + (bar_across + da) * self.n
                p0 = np.array(self.fit.inverse(*xy0))
                pk = _peaks(gray, p0, self.e, -10.0 / s0, 110.0 / s0)
                if pk is None:
                    best = "outside the image"
                    break
                if len(pk) == 11:
                    best = pk
                    break
            if isinstance(best, list):
                idx = np.arange(11)
                slope, icpt = np.polyfit(idx, best, 1)
                resid = np.array(best) - (slope * idx + icpt)
                out["bars"].append(dict(sheet=i, mm_per_px=round(10.0 / slope, 5),
                                        tick_resid_px=round(float(np.abs(resid).max()), 2)))
            else:
                out["bars"].append(dict(sheet=i, mm_per_px=None,
                                        why=best or "11 ticks not found"))
        return out
