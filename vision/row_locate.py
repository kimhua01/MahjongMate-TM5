"""Guide-free locate of the touching hand row in the TM top view (12/08).

The teammates place 16 touching tiles by eye on the bare table (no guide paper) and hand
the 17th. One image at the fixed top pose (vision.top.pose) and a STORED calibration give
the 17 slot centres in robot X, Y. No guide line, no paper, no marks are used.

Calibration (`Calib`, the JSON in vision.top.calib_file)
  image -> table plane: the radial + similarity TableModel of vision/top_calib.py, in a fixed
  reference frame `frame` = (P1, P17) robot points (s along P1 -> P17, t across, + toward the
  tile faces = the webcam). The frame is only a coordinate system in robot X, Y; for
  "1207_single" it is the old method-B row, because that image was calibrated on the guide
  placed at those robot points.
  tile tops (height h): N + (q - N) / k, k = Zc / (Zc - h); N = nadir (table point below
  the camera), Zc = camera height above the table (vision/top_calib.to_top).

Locate (`locate_row`)
  1. rectify the view at the tile-top plane (0.5 mm / px);
  2. tile backs are green on both sides of the row: the row line = the angle and offset
     where the green pixels form the sharpest line (search +-max_angle around the frame s
     axis), refined by a robust fit of the green band per column; only a long thin green
     band can win (cameras recognise only tiles);
  3. a 0.2 mm / px strip along that line: per column the green band (occupancy), the front
     top edge (largest bright -> dark step toward the faces: ivory top -> table), the seam
     profile in the ivory front part of the tops (contrast-stretched when the exposure is
     mild);
  4. 17 slots: seams = dark minima; pitch and phase of a regular comb fitted to them; a slot
     is occupied when its back band is green; slot 1 = the occupied slot farthest along -s
     (tile 1 = far from the base) unless a reference slot-1 position is given (re-locate
     after a pick keeps the numbering);
  (12/11: the green band is followed along a parabola, not a straight line; a tile up to
     off_line_mm from it counts when it looks like a standing tile; flat tiles beyond slot 17 =
     the meld area are left out)
  (12/16: a tile with an empty slot on both sides has no seam; its centre comes from its
     own two outer edges, not from the comb: 12/15 looks, the comb was up to 3.4 mm off)
  5. per slot centre: along from its own seams (both found) or the comb, across = front edge
     - thickness / 2 (median over the slot); robot X, Y through the frame.
  Scale (`locate_with_scale`): the touching row is a ruler. measured pitch / layout.pitch_mm
  - 1 = scale error; within +-scale_max it rescales the calibration about the nadir,
  locates again and reports the factor; larger -> problem (stop and ask). After the
  accuracy test (fixed=True, 12/09) the scale is fixed: a pitch off by > 1 % first
  asks to push the tiles together (gaps look like a scale change); only if it stays off is
  the scale corrected and logged as a camera change.

Image files only; nothing moves; numpy + OpenCV.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from vision import top_calib as tc

N = 17


class LocateError(Exception):
    """The row could not be found in the image."""


# ---- calibration -----------------------------------------------------------------------------
@dataclass
class Calib:
    calib_id: str
    model: tc.TableModel                       # image -> frame (table plane)
    frame: Tuple[Tuple[float, float], Tuple[float, float]]   # (P1, P17) robot X, Y
    nadir_st: np.ndarray                       # frame mm (table plane)
    zc: float                                  # camera height above the table [mm]
    pose: List[float]
    scale: float = 1.0                         # factor applied by the scale self-correction
    data: dict = field(default_factory=dict)   # the JSON as loaded (report)
    post_d: Tuple[float, float] = (0.0, 0.0)   # accuracy-test correction (frame mm, top
    post_f: float = 1.0                        # plane): p -> N + d + f (p - N)

    @classmethod
    def from_json(cls, d: dict) -> "Calib":
        for k in ("k1", "model", "size", "row", "nadir_xy", "zc_mm", "pose"):
            if k not in d:
                raise LocateError("calibration file has no %r" % k)
        m = tc.TableModel(float(d["k1"]), *[float(v) for v in d["model"]],
                          size=tuple(int(v) for v in d["size"]))
        frame = (tuple(map(float, d["row"][0])), tuple(map(float, d["row"][1])))
        nad = tc.robot_to_guide([d["nadir_xy"]], *frame)[0]
        cid = d.get("calib_id") or "%s %s" % (d.get("date"), d.get("made_at"))
        post = d.get("post") or {}
        return cls(cid, m, frame, nad, float(d["zc_mm"]), list(d["pose"]), 1.0, dict(d),
                   tuple(float(v) for v in post.get("d_st", (0.0, 0.0))),
                   float(post.get("f", 1.0)))

    def _copy(self, **kw) -> "Calib":
        d = dict(calib_id=self.calib_id, model=self.model, frame=self.frame,
                 nadir_st=self.nadir_st.copy(), zc=self.zc, pose=self.pose, scale=self.scale,
                 data=self.data, post_d=self.post_d, post_f=self.post_f)
        d.update(kw)
        return Calib(**d)

    def post(self, st) -> np.ndarray:
        """The accuracy-test correction of located tile tops (identity before the test)."""
        st = np.atleast_2d(np.asarray(st, np.float64))
        n = self.nadir_st
        return n + np.asarray(self.post_d) + self.post_f * (st - n)

    def rescaled(self, factor: float) -> "Calib":
        """The same camera with every table distance from the nadir x factor (a focus or
        height change seen as a scale about the point below the camera)."""
        m = self.model
        n = self.nadir_st
        model = tc.TableModel(m.k1, m.a * factor, m.b * factor,
                              n[0] * (1 - factor) + factor * m.tx,
                              n[1] * (1 - factor) + factor * m.ty, m.size)
        return self._copy(model=model, scale=self.scale * factor)

    def shifted(self, d_st) -> "Calib":
        """Camera moved by d_st (frame mm, table plane): model and nadir move together."""
        m = self.model
        d = np.asarray(d_st, np.float64)
        model = tc.TableModel(m.k1, m.a, m.b, m.tx + d[0], m.ty + d[1], m.size)
        return self._copy(model=model, nadir_st=self.nadir_st + d)

    # frames
    def top_to_image(self, st, h: float) -> np.ndarray:
        return self.model.to_image(tc.from_top(np.atleast_2d(st), self.nadir_st, self.zc, h))

    def image_to_top(self, px, h: float) -> np.ndarray:
        return tc.to_top(self.model.to_guide(px), self.nadir_st, self.zc, h)

    def to_robot(self, st) -> np.ndarray:
        return tc.guide_to_robot(st, *self.frame)

    def to_frame(self, xy) -> np.ndarray:
        return tc.robot_to_guide(xy, *self.frame)

    def frame_deg(self) -> float:
        _, u, _ = tc.guide_axes(*self.frame)
        return math.degrees(math.atan2(u[1], u[0]))

    def as_json(self) -> dict:
        d = dict(self.data)
        m = self.model
        d.update(calib_id=self.calib_id, k1=m.k1, model=[m.a, m.b, m.tx, m.ty],
                 size=list(m.size), row=[list(self.frame[0]), list(self.frame[1])],
                 nadir_xy=[float(v) for v in self.to_robot([self.nadir_st])[0]],
                 zc_mm=self.zc, pose=self.pose,
                 post=dict(d_st=[float(v) for v in self.post_d], f=float(self.post_f)))
        return d


# ---- image helpers ---------------------------------------------------------------------------
def _remap(img: np.ndarray, px: np.ndarray, shape) -> np.ndarray:
    mx = px[:, 0].reshape(shape).astype(np.float32)
    my = px[:, 1].reshape(shape).astype(np.float32)
    return cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                     borderValue=0)


def green_mask(bgr: np.ndarray, p: dict) -> np.ndarray:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return ((h >= p["green_h"][0]) & (h <= p["green_h"][1]) & (s >= p["green_s_min"])
            & (v >= p["green_v_min"]))


DEFAULTS = dict(
    green_h=(30, 80),          # OpenCV hue 0..180; 12/07 tile backs 52..54
    green_s_min=50,            # 12/07 backs 88..111, paper 30..44; 12/15 lone tile 17 at the
                               # image edge 40..54 (130933): 60 -> 50 (12/15)
    green_v_min=40,
    coarse_mm_px=0.5,
    strip_mm_px=0.2,
    max_angle_deg=12.0,        # search around the frame s axis (gate: +-10 deg)
    green_to_centre_mm=7.5,    # tile centre - green band centre, across (12/07: 7.2)
    seam_min_depth=5.0,        # grey levels below the 80th percentile of the seam profile
    occupied_green=0.5,        # share of a slot's columns that show a green back
    green_min_mm=1.0,          # green across the band for a column to count (12/07: 2..4 mm)
    stretch_p=(1.0, 99.0),
    off_line_mm=10.0,          # a tile may stand this far off the row curve (12/10: 6 mm)
    own_width_tol_mm=0.8,      # isolated tile: own edges used only when they are tile_w +- this
    own_shift_max_mm=10.0,     # ... and at most this far from the comb position (half a slot: 12)
    own_min_step=20.0,         # grey levels of the bright -> dark step at an outer edge
    ivory_gb=1.10,             # ivory tops in the image centre, 12/15: G / B 1.10, G / R 1.09
    ivory_gr=1.09,
    min_curve_tiles=8,         # fewer tiles: straight line instead of a curve
)


def exposure_of(gray_band: np.ndarray) -> dict:
    """Exposure of the tile tops only (the band around the row; never the whole image, so a
    white thing elsewhere in view cannot change it). 12/03 (job1 over-exposed): the tile
    tops were white; 12/07 (good): tile tops 186..205, no pixel >= 250."""
    g = gray_band[np.isfinite(gray_band)]
    if g.size == 0:
        return dict(saturated=1.0, p5=0.0, p95=0.0, p99=0.0)
    return dict(saturated=round(float((g >= 250).mean()), 4),
                p5=float(np.percentile(g, 5)), p95=float(np.percentile(g, 95)),
                p99=float(np.percentile(g, 99)))


def exposure_verdict(e: dict, lim: dict) -> Tuple[str, str]:
    """("ok" | "mild" | "saturated", why). saturated -> stop (offer the guide);
    mild -> contrast stretch for the seam finder only."""
    if e["saturated"] > lim["row_max_saturated"]:
        return "saturated", ("%.0f %% of the tile-top pixels are white (max %.0f %%): job1 "
                             "exposure too high, as on 12/03"
                             % (100 * e["saturated"], 100 * lim["row_max_saturated"]))
    if e["p95"] - e["p5"] < lim["row_min_contrast"] or e["p95"] < lim["row_min_p95"]:
        return "mild", ("low contrast on the tile tops (p5 %.0f, p95 %.0f): contrast stretched "
                        "for the seam finder" % (e["p5"], e["p95"]))
    return "ok", ""


# ---- step 2: the row line from the green backs --------------------------------------------
def find_line(img: np.ndarray, cal: Calib, h: float, p: dict, region=None):
    """(angle_rad in the frame, t0, s_min, s_max, view): the green back band as a line
    t = t0 + tan(angle) * s at the tile-top plane (frame mm)."""
    H, W = img.shape[:2]
    if region is None:
        c = cal.image_to_top(np.array([[0, 0], [W, 0], [W, H], [0, H]], np.float64), h)
        region = (c[:, 0].min(), c[:, 0].max(), c[:, 1].min(), c[:, 1].max())
    r = p["coarse_mm_px"]
    ss = np.arange(region[0], region[1], r)
    tt = np.arange(region[2], region[3], r)
    S, T = np.meshgrid(ss, tt)
    view = _remap(img, cal.top_to_image(np.stack([S.ravel(), T.ravel()], 1), h), S.shape)
    m = green_mask(view, p)
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    ys, xs = np.nonzero(m)
    if len(xs) < 200:
        raise LocateError("no green tile backs in view (%d green pixels): are the tiles in "
                          "view with the green backs away from the webcam?" % len(xs))
    s, t = ss[xs], tt[ys]
    best = None
    for a in np.radians(np.arange(-p["max_angle_deg"], p["max_angle_deg"] + 1e-9, 0.25)):
        tp = -s * math.sin(a) + t * math.cos(a)
        hist, edges = np.histogram(tp, bins=np.arange(tp.min() - 1, tp.max() + 2, 1.0))
        k = int(np.argmax(hist))
        if best is None or hist[k] > best[0]:
            best = (hist[k], a, (edges[k] + edges[k + 1]) / 2)
    _, a, t0p = best
    # robust refinement: per 2 mm of s the median t of the green pixels near the line
    tp = -s * math.sin(a) + t * math.cos(a)
    sp = s * math.cos(a) + t * math.sin(a)
    near = np.abs(tp - t0p) <= 6.0
    if near.sum() < 200:
        raise LocateError("the green backs do not form a row (%d pixels on the best line)"
                          % near.sum())
    sp, tp = sp[near], tp[near]
    bins = np.arange(sp.min(), sp.max() + 2.0, 2.0)
    idx = np.digitize(sp, bins)
    cs, ct = [], []
    for k in np.unique(idx):
        sel = idx == k
        if sel.sum() >= 4:
            cs.append(float(np.median(sp[sel])))
            ct.append(float(np.median(tp[sel])))
    cs, ct = np.asarray(cs), np.asarray(ct)
    keep = np.ones(len(cs), bool)
    for _ in range(4):
        b, c0 = np.polyfit(cs[keep], ct[keep], 1)
        res = np.abs(ct - (c0 + b * cs))
        keep = res <= max(1.0, 3.0 * np.median(res[keep]))
    a2 = a + math.atan(b)
    # back in frame terms: a point (sp, c0 + b sp) of the rotated system
    p0 = np.array([-c0 * math.sin(a), c0 * math.cos(a)])            # sp = 0
    d = np.array([math.cos(a2), math.sin(a2)])
    span = (cs[keep].min(), cs[keep].max())
    s_lo = p0 + d * (span[0] / math.cos(math.atan(b)))
    s_hi = p0 + d * (span[1] / math.cos(math.atan(b)))
    return a2, s_lo, s_hi, view, m


# ---- result ------------------------------------------------------------------------------------
@dataclass
class RowResult:
    occupied: List[bool]                       # 17 slots
    centres_st: List[Tuple[float, float]]      # frame mm, tile-top plane (= true X, Y)
    centres_xy: List[Tuple[float, float]]      # robot
    row_deg: float                             # robot frame, direction slot 1 -> 17
    pitch_mm: float                            # comb pitch (top plane)
    widths_mm: List[float]                     # tile widths between two found seams
    n_seams: int                               # seams found between occupied neighbours
    n_seams_expected: int
    line_resid_mm: float                       # rms of the occupied centres about their line
    max_line_dev_mm: float
    exposure: dict
    exposure_state: str
    stretched: bool
    scale_factor: float = 1.0
    problems: List[str] = field(default_factory=list)
    info: dict = field(default_factory=dict)

    def width_sd(self) -> float:
        return float(np.std(self.widths_mm, ddof=1)) if len(self.widths_mm) > 1 else float("nan")

    def row_length_mm(self) -> float:
        return N * self.pitch_mm

    def count(self) -> int:
        return int(sum(self.occupied))

    def standing(self) -> List[int]:
        return [k + 1 for k, o in enumerate(self.occupied) if o]

    def summary(self) -> dict:
        return dict(standing=self.standing(), row_deg=round(self.row_deg, 2),
                    pitch_mm=round(self.pitch_mm, 3), row_length_mm=round(self.row_length_mm(), 1),
                    n_seams=self.n_seams, n_seams_expected=self.n_seams_expected,
                    width_sd_mm=round(self.width_sd(), 3) if len(self.widths_mm) > 1 else None,
                    line_resid_mm=round(self.line_resid_mm, 2),
                    max_line_dev_mm=round(self.max_line_dev_mm, 2),
                    exposure=self.exposure, exposure_state=self.exposure_state,
                    stretched=self.stretched, scale_factor=round(self.scale_factor, 5),
                    centres_xy=[[round(x, 2), round(y, 2)] for x, y in self.centres_xy],
                    problems=list(self.problems))


def _minima(prof: np.ndarray, min_depth: float, min_sep: int) -> List[Tuple[int, float]]:
    """Local minima of a smoothed profile deeper than min_depth below its 80th percentile."""
    ref = np.nanpercentile(prof, 80)
    out = []
    for i in range(2, len(prof) - 2):
        v = prof[i]
        if not np.isfinite(v) or v > prof[i - 1] or v > prof[i + 1]:
            continue
        if ref - v < min_depth:
            continue
        if out and i - out[-1][0] < min_sep:
            if v < prof[out[-1][0]]:
                out[-1] = (i, ref - v)
            continue
        out.append((i, ref - v))
    return out


def _comb(cands: np.ndarray, weights: np.ndarray, p0: float, rel: float = 0.06):
    """Pitch and phase of a regular comb through the candidate seam positions (mm)."""
    best = None
    for p in np.arange(p0 * (1 - rel), p0 * (1 + rel) + 1e-9, p0 * 0.002):
        ph = np.mod(cands, p)
        for phi in np.arange(0.0, p, 0.1):
            d = np.abs((ph - phi + p / 2) % p - p / 2)
            sc = float((weights * np.exp(-0.5 * (d / 0.8) ** 2)).sum())
            if best is None or sc > best[0]:
                best = (sc, p, phi)
    _, p, phi = best
    j = np.round((cands - phi) / p)
    d = cands - (phi + j * p)
    ok = np.abs(d) <= 0.2 * p
    if ok.sum() >= 3:
        A = np.stack([np.ones(ok.sum()), j[ok]], 1)
        phi, p = np.linalg.lstsq(A, cands[ok], rcond=None)[0]
    return float(p), float(phi), ok


def _curve(x: np.ndarray, y: np.ndarray, at: np.ndarray, trim: bool = True) -> np.ndarray:
    """Parabola (robust with `trim`) through (x, y), evaluated at `at`; outside the data it goes on
    straight (a parabola runs away there)."""
    x0, xs = float(np.mean(x)), max(float(np.ptp(x)) / 2, 1.0)
    u = (np.asarray(x, np.float64) - x0) / xs
    keep = np.ones(len(u), bool)
    for _ in range(4 if trim else 1):
        c = np.polyfit(u[keep], y[keep], 2)
        res = np.abs(y - np.polyval(c, u))
        keep = res <= max(1.0, 3.0 * np.median(res[keep]))
    ua = (np.asarray(at, np.float64) - x0) / xs
    lo, hi = float(u.min()), float(u.max())
    inside = np.clip(ua, lo, hi)
    return np.polyval(c, inside) + (ua - inside) * np.polyval(np.polyder(c), inside)


def _running_median(v: np.ndarray, half: int, fallback: np.ndarray) -> np.ndarray:
    out = np.array(fallback, np.float64)
    for j in range(len(v)):
        w = v[max(0, j - half):j + half + 1]
        w = w[np.isfinite(w)]
        if w.size:
            out[j] = np.median(w)
    return out


def _standing_column(col, green, tp, r, tile_t, ivory, p):
    """Across position [mm] of the green back when this column looks like a standing tile
    (dark cloth, green, ivory over the thickness, dark cloth), else None."""
    idx = np.flatnonzero(green)
    if idx.size * r < p["green_min_mm"]:
        return None
    g0 = float(np.median(tp[idx]))

    def level(lo, hi):
        sel = (tp >= g0 + lo) & (tp <= g0 + hi)
        return float(np.median(col[sel])) if sel.sum() >= 3 else None
    behind, body, front = level(-6.0, -3.5), level(4.0, tile_t - 6.0), level(tile_t + 1.0,
                                                                             tile_t + 4.0)
    if body is None or front is None or body < 0.7 * ivory or front > 0.6 * ivory:
        return None
    if behind is not None and behind > 0.6 * ivory:
        return None
    return g0


def _standing_share(gray, green, sp, tp, r, tile_t, a0, a1, curve, p, ivory) -> float:
    """Share of a slot's middle columns that look like a standing tile."""
    sel = np.flatnonzero((sp > a0 + 0.2 * (a1 - a0)) & (sp < a1 - 0.2 * (a1 - a0)))
    near = green & (np.abs(tp[:, None] - curve[None, :]) <= p["off_line_mm"])
    ok = sum(_standing_column(gray[:, j], near[:, j], tp, r, tile_t, ivory, p) is not None
             for j in sel)
    return ok / max(len(sel), 1)


def _ivory_balanced(strip: np.ndarray, green: np.ndarray, tp: np.ndarray, sp: np.ndarray,
                    tile_t: float, p: dict) -> np.ndarray:
    """The strip with the colour of the ivory tops made the same along the row (12/16).

    Near the left image border the light is redder: ivory BGR 158 163 165 instead of 158 174
    159, the backs get hue 28-32 and fall out of green_h (30..): 12/15 22:01-22:07, 1-3 tiles
    at the tile-1 end missed. Every tile brings its own reference: the G / B and G / R of its
    ivory, as a smooth curve along the row, are brought to ivory_gb / ivory_gr."""
    c = p["green_to_centre_mm"]
    rows = (tp >= c - 2.0) & (tp <= c + 4.0)
    body = np.median(strip[rows].astype(np.float64), axis=0)             # (columns, BGR)
    grey, low = body.mean(axis=1), body.min(axis=1)
    has = green.sum(axis=0) >= 3
    if has.sum() < 20:
        return strip
    level = float(np.median(grey[has]))
    ivory = (grey >= 0.7 * level) & (grey <= 1.4 * level) & (low >= 0.8 * grey)
    if ivory.sum() < 50:
        return strip
    out = strip.astype(np.float64)
    for ch, want in ((0, p["ivory_gb"]), (2, p["ivory_gr"])):
        ratio = body[ivory, 1] / np.maximum(body[ivory, ch], 1.0)
        gain = np.clip(_curve(sp[ivory], ratio, sp) / want, 0.85, 1.15)
        out[..., ch] *= gain[None, :]
    return np.clip(out, 0, 255).astype(np.uint8)


def _outer_edge(prof: np.ndarray, sp: np.ndarray, x: float, side: int, reach: float, r: float):
    """(position, step) of the largest bright -> dark step going outward (side -1 / +1) within
    `reach` mm of x in the profile of the ivory tops, or None."""
    n, best = int(round(1.0 / r)), None
    for i in np.flatnonzero(np.abs(sp - x) <= reach):
        if i < n or i + n + 1 > len(prof):
            continue
        step = (prof[i - n:i].mean() - prof[i + 1:i + 1 + n].mean()) * side
        if best is None or step > best[1]:
            best = (float(sp[i]), float(step))
    return best


def _edge_pair(prof: np.ndarray, sp: np.ndarray, x: float, width: float, p: dict, r: float):
    """Centre of a lone tile: its left and right outer edge searched TOGETHER, one tile width
    apart (single steps may belong to a flat tile beside it). None = no clear pair."""
    n = int(round(1.0 / r))
    c = np.concatenate([[0.0], np.cumsum(prof)])
    i = np.arange(n, len(prof) - n - 1)
    step = np.full(len(prof), 0.0)                         # > 0: darker to the right
    step[i] = (c[i] - c[i - n]) / n - (c[i + 1 + n] - c[i + 1]) / n
    best = None
    for k in np.flatnonzero(np.abs(sp - (x - width / 2)) <= p["own_shift_max_mm"]
                            + p["own_width_tol_mm"]):
        if -step[k] < p["own_min_step"]:
            continue
        w = sp - sp[k]
        js = np.flatnonzero((np.abs(w - width) <= p["own_width_tol_mm"])
                            & (np.abs((sp + sp[k]) / 2 - x) <= p["own_shift_max_mm"])
                            & (step >= p["own_min_step"]))
        for j in js:
            score = min(step[j], -step[k]) + 0.01 * (step[j] - step[k])
            if best is None or score > best[0]:
                best = (score, float((sp[j] + sp[k]) / 2))
    return None if best is None else best[1]


def _local_dev(xs: np.ndarray, ct: np.ndarray, occ: np.ndarray) -> Dict[int, float]:
    """{slot: distance [mm] from the line through its 4 nearest OTHER standing tiles}. The curve
    of the whole row bends toward a tile at its end (12/16: tile 17 moved 4.5 mm showed
    2.6 / 2.1 mm, so it passed the 3 mm rule); this line does not contain the tile itself."""
    out = {}
    for k in occ:
        near = sorted((j for j in occ if j != k), key=lambda j: abs(xs[j] - xs[k]))[:4]
        if len(near) == 4:
            out[int(k) + 1] = round(float(ct[k] - np.polyval(np.polyfit(xs[near], ct[near], 1),
                                                             xs[k])), 2)
    return out


def locate_row(img: np.ndarray, cal: Calib, pitch: float, tile_t: float, tile_h: float,
               lim: dict, params: Optional[dict] = None, ref_slot1_st=None,
               stretch: Optional[bool] = None, debug: Optional[dict] = None,
               ignore: Sequence[int] = ()) -> RowResult:
    """17 slots of the touching row from one top-view image (BGR) and the stored calibration.

    ref_slot1_st: frame (s, t) of slot 1 from an earlier locate of this session (keeps the
    slot numbers when the far-end tile is missing). stretch: force / forbid the contrast
    stretch (None = from the exposure verdict). ignore: slots that count as empty whatever is
    seen there (chow / pong positions with flat tiles, 12/16)."""
    p = dict(DEFAULTS, **(params or {}))
    a, end_a, end_b, _, _ = find_line(img, cal, tile_h, p)
    d = np.array([math.cos(a), math.sin(a)])
    if d[0] < 0:
        d = -d
    nrm = np.array([-d[1], d[0]])              # + toward the faces when d ~ +s
    origin = end_a if (end_a @ d) < (end_b @ d) else end_b
    length = abs((end_b - end_a) @ d)
    r = p["strip_mm_px"]
    # 12/15 fix (game_123930): a lone tile 17 whose pale green back find_line did not keep
    # lay 5 slots beyond the strip (end + 60 mm). The strip now always covers 17 slots from
    # the slot-1 end; tiles beyond slot 17 are still left out below (meld area).
    # 12/16: the same on the other side, the tiles missed on 12/15 22:01 stood at the
    # tile-1 end. At least 6 tiles more: flat meld tiles in line with the row (their green
    # print) make the line look long enough (place_fail_220322).
    more = max(6 * pitch, N * pitch - length)
    sp = np.arange(-(math.ceil(more) + 60.0), max(length, N * pitch) + 60.0, r)
    tp = np.arange(-22.0, 34.0, r)             # around the green band (+ = toward the faces)
    SP, TP = np.meshgrid(sp, tp)
    st = origin + SP.ravel()[:, None] * d + TP.ravel()[:, None] * nrm
    strip = _remap(img, cal.top_to_image(st, tile_h), SP.shape)
    gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY).astype(np.float64)
    green = green_mask(strip, p) | green_mask(_ivory_balanced(strip, green_mask(strip, p), tp,
                                                              sp, tile_t, p), p)
    if debug is not None:
        debug.update(strip=strip, green=green, sp=sp, tp=tp)

    # per column: green band centre, front edge
    gi = np.arange(len(tp))

    def centre_of(g):
        n = g.sum(axis=0)
        return n, np.where(n >= 3, (g * gi[:, None]).sum(axis=0) / np.maximum(n, 1), np.nan)
    # a row placed by eye is curved (12/10): the green band is followed along a smooth
    # curve (a parabola through the per-column centres), starting from the straight line
    curve = np.zeros(len(sp))
    for _ in range(3):
        green_near = green & (np.abs(tp[:, None] - curve[None, :]) <= 4.0)
        g_cnt, g_ctr = centre_of(green_near)
        # a column holds a tile back when >= green_min_mm of the band around the curve is green
        gfrac_line = (g_cnt * r >= p["green_min_mm"]).astype(float)
        use = (gfrac_line > 0) & np.isfinite(g_ctr)
        if use.sum() * r < p["min_curve_tiles"] * pitch:
            break
        curve = _curve(sp[use], tp[0] + g_ctr[use] * r, sp)
    # exposure on the tile tops (the expected ivory band)
    c_guess = p["green_to_centre_mm"]
    tops = (tp >= c_guess - tile_t / 2) & (tp <= c_guess + tile_t / 2)
    occ_cols = gfrac_line > 0.3
    ex = exposure_of(gray[np.ix_(tops, occ_cols)] if occ_cols.any() else gray[tops])
    state, why = exposure_verdict(ex, lim)
    problems: List[str] = []
    if state == "saturated":
        raise LocateError(why)
    # a tile farther off the curve (12/10: tile 17 stood 6 mm behind) still counts as standing
    # when the column looks like a standing tile: green back, dark behind it, ivory in front
    # over the tile thickness, dark in front of that (a flat tile is deeper and is not one)
    if occ_cols.any():
        ivory = float(np.median(gray[np.ix_(tops, occ_cols)]))
        far = green & (np.abs(tp[:, None] - curve[None, :]) <= p["off_line_mm"])
        for j in np.flatnonzero(~occ_cols):
            f = _standing_column(gray[:, j], far[:, j], tp, r, tile_t, ivory, p)
            if f is not None:
                gfrac_line[j], g_ctr[j] = 1.0, (f - tp[0]) / r
        occ_cols = gfrac_line > 0.3
    use_stretch = (state == "mild") if stretch is None else stretch
    gseam = gray
    if use_stretch:
        lo, hi = np.percentile(gray[np.ix_(tops, occ_cols)] if occ_cols.any() else gray,
                               p["stretch_p"])
        gseam = np.clip((gray - lo) * 255.0 / max(hi - lo, 1.0), 0, 255)

    # front edge per column: largest bright -> dark step toward the faces, searched from the
    # green band + (T - 6) to + (T + 9) mm
    front = np.full(len(sp), np.nan)
    fstr = np.zeros(len(sp))
    k3 = int(round(1.0 / r))
    for j in np.flatnonzero(occ_cols):
        g0 = g_ctr[j] if np.isfinite(g_ctr[j]) else np.argmin(np.abs(tp))
        lo_i = int(g0 + (tile_t - 6.0) / r)
        hi_i = min(len(tp) - k3 - 1, int(g0 + (tile_t + 9.0) / r))
        col = gray[:, j]
        best, bi = 0.0, None
        for i in range(max(lo_i, k3), hi_i):
            stp = col[i - k3:i].mean() - col[i:i + k3].mean()
            if stp > best:
                best, bi = stp, i
        if bi is not None:
            front[j], fstr[j] = tp[bi], best
    # centre line across: front edge - T/2 where the edge is clear, else green + offset
    centre_t = front - tile_t / 2
    gc_t = np.where(np.isfinite(g_ctr), tp[0] + g_ctr * r, np.nan) + p["green_to_centre_mm"]
    weak = ~(fstr >= 15.0)
    centre_t = np.where(weak, gc_t, centre_t)

    # seam profile: ivory front part of the tops (centre .. centre + 0.35 T), per column
    # (at each column's own place: the row may be curved)
    c_loc = _running_median(np.where(occ_cols, centre_t, np.nan), int(round(6.0 / r)),
                            c_guess + curve)
    rows = (tp[:, None] >= c_loc[None, :]) & (tp[:, None] <= c_loc[None, :] + 0.35 * tile_t)
    prof = (gseam * rows).sum(axis=0) / np.maximum(rows.sum(axis=0), 1)
    prof = np.convolve(prof, np.ones(5) / 5.0, mode="same")
    occ_s = np.convolve(occ_cols.astype(float), np.ones(25) / 25.0, mode="same") > 0.5
    cands = [(i, dep) for i, dep in _minima(prof, p["seam_min_depth"], int(pitch * 0.6 / r))
             if occ_s[i]]
    if len(cands) < 3:
        raise LocateError("only %d seams between the tile tops: is the row touching and "
                          "in view?" % len(cands))
    cs = sp[[i for i, _ in cands]]
    w = np.array([dep for _, dep in cands])
    pc, phi, ok = _comb(cs, w, pitch)
    # boundaries of all slots that hold green; slot index from the comb
    occ_idx = np.flatnonzero(occ_cols)

    def slots_of(pc, phi):
        out = []                                 # (j, left boundary, right boundary, occupied)
        j_lo = int(math.floor((sp[occ_idx[0]] - phi) / pc + 0.5))
        j_hi = int(math.floor((sp[occ_idx[-1]] - phi) / pc + 0.5))
        for j in range(j_lo - 1, j_hi + 1):
            a0, a1 = phi + j * pc, phi + (j + 1) * pc
            sel = (sp > a0 + 0.2 * pc) & (sp < a1 - 0.2 * pc)
            if sel.any():
                out.append((j, a0, a1, float(gfrac_line[sel].mean()) >= p["occupied_green"]))
        return out
    slots = slots_of(pc, phi)
    # 12/16: only seams between two standing tiles say where the comb is. The outer edges
    # of a moved lone tile (12/15 215333: tile 12 2 mm off) pulled pitch and phase.
    held = {j for j, _, _, o in slots if o}
    jc = np.round((cs - phi) / pc)
    inner = np.array([j in held and j - 1 in held for j in jc]) & ok
    if inner.sum() >= 4 and np.ptp(jc[inner]) >= 3 and not inner[ok].all():
        A = np.stack([np.ones(int(inner.sum())), jc[inner]], 1)
        phi2, pc2 = np.linalg.lstsq(A, cs[inner], rcond=None)[0]
        if abs(pc2 / pc - 1.0) <= 0.03:
            pc, phi = float(pc2), float(phi2)
            ok = np.abs(cs - (phi + np.round((cs - phi) / pc) * pc)) <= 0.2 * pc
            slots = slots_of(pc, phi)
    occ_j = [j for j, _, _, o in slots if o]
    if not occ_j:
        raise LocateError("no occupied slot found")
    body_ivory = float(np.median(gray[np.ix_(tops, occ_cols)]))
    share = {}

    def stands(j):
        if j not in share:
            a0, a1 = phi + j * pc, phi + (j + 1) * pc
            share[j] = _standing_share(gray, green, sp, tp, r, tile_t, a0, a1, curve, p, body_ivory)
        return share[j] >= 0.5
    # something green beyond the line find_line kept is slot 1 only when it stands like a tile
    while ref_slot1_st is None and phi + (min(occ_j) + 1) * pc < 5.0 and not stands(min(occ_j)):
        occ_j.remove(min(occ_j))
        if not occ_j:
            raise LocateError("no occupied slot found")
    if ref_slot1_st is not None:
        ref_sp = float((np.asarray(ref_slot1_st) - origin) @ d)
        j1 = int(round((ref_sp - phi) / pc - 0.5))
    else:
        j1 = min(occ_j)
    # tiles lying flat beyond slot 17 (the meld area) are not part of the row
    strict = {j: _standing_share(gray, green, sp, tp, r, tile_t, a0, a1, curve, p,
                                 float(np.median(gray[np.ix_(tops, occ_cols)])))
              for j, a0, a1, o in slots if o and not 0 <= j - j1 < N}
    occ_j = [j for j in occ_j if strict.get(j, 1.0) >= 0.5]
    if not occ_j:
        raise LocateError("no occupied slot found")
    if max(occ_j) - j1 + 1 > N or min(occ_j) < j1:
        raise LocateError("tiles found over %d slots from slot 1: more than %d, or a tile "
                          "before slot 1" % (max(occ_j) - j1 + 1, N))
    seam_pos = {int(round((c - phi) / pc)): c for c, o in zip(cs, ok) if o}
    by_j = {j: o for j, _, _, o in slots}
    ignored_seen = [k for k in sorted(ignore) if by_j.get(j1 + k - 1)]
    for k in ignored_seen:
        by_j[j1 + k - 1] = False
    if not any(by_j.get(j1 + k) for k in range(N)):
        raise LocateError("no occupied slot found")
    occupied, cen_sp, widths = [], [], []
    for k in range(N):
        j = j1 + k
        o = bool(by_j.get(j, False))
        occupied.append(o)
        # a seam counts only between two tiles: the outer edge of a tile is not a seam (12/10
        # 17:30: tile 1's outer edge taken as one moved its centre 1.3 mm and stopped the run)
        left = seam_pos.get(j) if by_j.get(j - 1) or not o else None
        right = seam_pos.get(j + 1) if by_j.get(j + 1) or not o else None
        if o and left is None and right is not None:
            left = right - pc
        elif o and right is None and left is not None:
            right = left + pc
        left = phi + j * pc if left is None else left
        right = phi + (j + 1) * pc if right is None else right
        cen_sp.append((left + right) / 2.0)
        if o and j in seam_pos and (j + 1) in seam_pos and by_j.get(j - 1) and by_j.get(j + 1):
            widths.append(seam_pos[j + 1] - seam_pos[j])
    # outer edges (12/16): an isolated tile's centre comes from its own two edges; a tile
    # with one seam keeps seam +- pitch / 2, its free edge only tells whether it touches
    own, edge_dev, unsure = {}, {}, []
    ep = (gray * rows).sum(axis=0) / np.maximum(rows.sum(axis=0), 1)
    ep = np.convolve(ep, np.ones(3) / 3.0, mode="same")
    for k in range(N):
        if not occupied[k]:
            continue
        free = [sd for sd in (-1, 1) if not by_j.get(j1 + k + sd)]
        if not free:
            continue
        if len(free) == 2:
            c = _edge_pair(ep, sp, cen_sp[k], pitch, p, r)
            if c is None:
                unsure.append(k + 1)
            else:
                own[k + 1] = round(c - cen_sp[k], 2)
                cen_sp[k] = c
            continue
        sd = free[0]
        e = _outer_edge(ep, sp, cen_sp[k] + sd * pc / 2, sd, 6.0, r)
        if e and e[1] >= p["own_min_step"]:
            edge_dev[k + 1] = round((e[0] - cen_sp[k] - sd * pc / 2) * sd, 2)
    n_exp = sum(1 for k in range(N - 1) if occupied[k] and occupied[k + 1])
    n_found = sum(1 for k in range(N - 1) if occupied[k] and occupied[k + 1]
                  and (j1 + k + 1) in seam_pos)
    # across per slot: median centre over the middle 60 % of its columns
    cen_tp = []
    for k in range(N):
        sel = np.abs(sp - cen_sp[k]) <= 0.3 * pc
        v = centre_t[sel]
        v = v[np.isfinite(v)]
        cen_tp.append(float(np.median(v)) if (occupied[k] and v.size) else np.nan)
    ct = np.asarray(cen_tp)
    occ = np.asarray(occupied)
    xs = np.asarray(cen_sp)
    if occ.sum() >= p["min_curve_tiles"]:
        line = _curve(xs[occ], ct[occ], xs, trim=False)      # distance to the curve of the row
    elif occ.sum() >= 2:
        line = np.polyval(np.polyfit(xs[occ], ct[occ], 1), xs)
    else:
        line = np.full(N, float(np.nanmedian(ct)))
    dev = ct[occ] - line[occ]
    resid, maxdev = float(np.sqrt(np.mean(dev ** 2))), float(np.abs(dev).max())
    k_worst = int(np.flatnonzero(occ)[int(np.argmax(np.abs(dev)))]) + 1
    chord = np.polyval(np.polyfit(xs[occ], ct[occ], 1), xs) if occ.sum() >= 2 else line
    bow = float(np.abs(line - chord)[occ].max())
    local = _local_dev(xs, ct, np.flatnonzero(occ))
    ct = np.where(occ, ct, line)                 # empty slots: on the curve of the row
    st_c = cal.post(origin + xs[:, None] * d + ct[:, None] * nrm)
    xy = cal.to_robot(st_c)
    v = xy[-1] - xy[0]
    row_deg = math.degrees(math.atan2(v[1], v[0]))
    info = dict(origin_st=[float(x) for x in origin], dir_st=[float(x) for x in d],
                comb_phase_mm=round(phi, 3), seams_sp=[round(float(c), 2) for c in cs],
                front_edge_cols=int(np.isfinite(front).sum()), weak_front_cols=int((weak & occ_cols).sum()),
                exposure_why=why, bow_mm=round(bow, 2), worst_tile=k_worst,
                slot1_st=[float(x) for x in st_c[0]], local_dev=local)
    if ignored_seen:
        info["ignored_seen"] = ignored_seen
    if own:
        info["own_edges"] = own                  # slot -> own centre - comb position [mm]
    if unsure:
        info["lone_unsure"] = unsure             # no neighbour and no clear edges: ask
    info["edge_dev"] = edge_dev                  # slot with one free side -> outer edge, + = out
    # pitch and widths in true mm: the accuracy-test scale (post_f) scales the centres too
    pf = float(cal.post_f)
    return RowResult(occupied, [tuple(map(float, q)) for q in st_c],
                     [tuple(map(float, q)) for q in xy], row_deg, pc * pf,
                     [float(x) * pf for x in widths],
                     n_found, n_exp, resid, maxdev, ex, state, use_stretch, cal.scale,
                     problems, info)


# ---- checks --------------------------------------------------------------------------------
def check_row(res: RowResult, lim: dict, pitch: float, nominal_deg: float, reach,
              expected: Optional[Sequence[int]] = None, tested_xy=None) -> List[str]:
    """Every check of one look. Thresholds in `lim` (vision.top.free)."""
    return (check_quality(res, lim, pitch)
            + check_position(res, lim, nominal_deg, reach, tested_xy)
            + check_expected(res, expected))


def check_quality(res: RowResult, lim: dict, pitch: float) -> List[str]:
    """Is the row itself well seen (seams, widths, straight, length)? Not where it stands."""
    out = []
    if res.n_seams < res.n_seams_expected:
        out.append("%d of %d seams found" % (res.n_seams, res.n_seams_expected))
    if len(res.widths_mm) > 1 and res.width_sd() > lim["max_width_sd_mm"]:
        out.append("tile width sd %.2f mm > %.2f" % (res.width_sd(), lim["max_width_sd_mm"]))
    if res.max_line_dev_mm > lim["max_line_dev_mm"]:
        out.append("tile %s is %.1f mm off the row (max %.1f): tile tilted or not touching?"
                   % (res.info.get("worst_tile", "?"), res.max_line_dev_mm,
                      lim["max_line_dev_mm"]))
    else:
        # 12/14 + 12/15 looks that passed: <= 2.95 mm. For a tile with no neighbour the line is
        # extrapolated over empty slots: a bent row can hide or add 2-3 mm there
        off = {k: abs(v) for k, v in (res.info.get("local_dev") or {}).items()
               if abs(v) > lim["max_line_dev_mm"]}
        if off:
            k = max(off, key=off.get)
            out.append("tile %d is %.1f mm off the row (max %.1f): tile tilted or not touching?"
                       % (k, off[k], lim["max_line_dev_mm"]))
    if res.info.get("bow_mm", 0.0) > lim["max_row_bow_mm"]:
        out.append("the row is bent by %.1f mm (max %.1f): push it straighter"
                   % (res.info["bow_mm"], lim["max_row_bow_mm"]))
    L = res.row_length_mm()
    # fixed scale (after the accuracy test): the 1 % pitch rule of locate_with_scale
    # replaces the length check when no correction was applied (1 % = 4.2 mm > 3 mm)
    by_pitch = res.info.get("scale_mode") == "fixed" and not res.info.get("camera_change")
    if not by_pitch and abs(L - N * pitch) > lim["row_length_tol_mm"]:
        out.append("row length %.1f mm, expected %.1f +- %.1f" % (L, N * pitch,
                                                                 lim["row_length_tol_mm"]))
    return out


def check_position(res: RowResult, lim: dict, nominal_deg: float, reach,
                   tested_xy=None) -> List[str]:
    """Where the row stands: angle to the guide line, arm reach, distance to the tested tiles."""
    out = []
    dang = (res.row_deg - nominal_deg + 180.0) % 360.0 - 180.0
    if abs(dang) > lim["max_row_angle_deg"]:
        out.append("row turned %.1f deg from the guide line (max %.0f): place it straighter"
                   % (dang, lim["max_row_angle_deg"]))
    from robot.actions import row_reach_problems
    out += row_reach_problems(res.centres_xy, reach)
    if tested_xy is not None and len(tested_xy) >= 2:
        far = max(_dist_to_polyline(q, tested_xy) for q in res.centres_xy)
        if far > lim["max_from_tested_mm"]:
            out.append("a slot is %.0f mm from the area of the accuracy test (max %.0f): "
                       "move the row back" % (far, lim["max_from_tested_mm"]))
    return out


def check_expected(res: RowResult, expected: Optional[Sequence[int]] = None) -> List[str]:
    out = []
    if expected is not None and sorted(expected) != res.standing():
        out.append("TM camera sees tiles at %s, expected %s" % (_ranges(res.standing()),
                                                                 _ranges(sorted(expected))))
    return out


def pair_tolerance(tile_w: float, finger_w: float, along_err: float,
                   width_spread: float = 0.5) -> float:
    """How far the distance of two neighbouring standing tiles may be from one tile width
    (12/16). The fingers stand in front of and behind the tile (grip_axis "faces") and
    are finger_w wide along the row, so on each side (tile_w - finger_w) / 2 is left before a
    fingertip reaches the neighbour. From that the along error of the located centre (the
    passed accuracy test) and the spread of the measured widths (3 sd: 12/14 + 12/15 looks, 743
    pairs, sd 0.16 mm) are taken off. 24.7, 18, 0.58 -> 3.35 - 0.58 - 0.5 = 2.27 mm. The 3 mm
    shift toward a free side (pick.free_side_shift_mm) goes away from the neighbour, so it
    never uses up this margin."""
    return max(0.5, (tile_w - finger_w) / 2.0 - abs(along_err) - width_spread)


def pair_problems(res: RowResult, tile_w: float, tol: float) -> List[Tuple[int, str]]:
    """[(slot, text)]: neighbouring STANDING tiles that do not stand tile_w +- tol apart, or a
    tile at the end of a block whose free edge shows a gap. Empty slots are never compared
    (12/15 game_161540: the estimated centres of slots 10 and 11 stopped the program)."""
    st, c = set(res.standing()), [np.asarray(q, np.float64) for q in res.centres_xy]
    out = []
    for k in sorted(st):
        if k + 1 in st:
            d = float(np.linalg.norm(c[k] - c[k - 1]))
            if abs(d - tile_w) > tol:
                out.append((k + 1, "slots %d and %d are %.1f mm apart (tile %.1f +- %.1f)"
                            % (k, k + 1, d, tile_w, tol)))
    for k in res.info.get("lone_unsure") or []:
        out.append((k, "slot %d: the edges of the lone tile are not clear" % k))
    for k, e in sorted((res.info.get("edge_dev") or {}).items()):
        if e > tol and k in st:
            out.append((k, "slot %d: gap of %.1f mm to its neighbour (max %.1f)" % (k, e, tol)))
    return out


def _dist_to_polyline(q, pts) -> float:
    q = np.asarray(q, np.float64)
    best = float("inf")
    for a, b in zip(pts, pts[1:]):
        a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
        v = b - a
        t = np.clip((q - a) @ v / max(v @ v, 1e-9), 0.0, 1.0)
        best = min(best, float(np.linalg.norm(q - (a + t * v))))
    return best


def _ranges(ks: Sequence[int]) -> str:
    ks = list(ks)
    if not ks:
        return "none"
    out, a = [], ks[0]
    for x, y in zip(ks, ks[1:] + [None]):
        if y != x + 1:
            out.append(str(a) if a == x else "%d-%d" % (a, x))
            a = y
    return ", ".join(out)


PUSH_TOGETHER = "請把牌推緊"


def locate_with_scale(img: np.ndarray, cal: Calib, pitch: float, tile_t: float, tile_h: float,
                      lim: dict, params: Optional[dict] = None, ref_slot1_st=None,
                      fixed: bool = False, allow_scale: bool = True,
                      ignore: Sequence[int] = ()) -> Tuple[RowResult, Calib]:
    """Locate, then the scale rule. The measured pitch vs layout.pitch_mm cannot tell small
    gaps between the tiles from a camera scale change (both make the pitch longer).

    fixed False (before the accuracy test): if the pitch is off by more than scale_deadband
    and at most scale_max, rescale the calibration about the nadir and locate again.
    fixed True (12/09: the accuracy test fixed the true scale): no correction
    while the raw pitch is within loose_row_error (1 %). Longer than that and allow_scale
    False -> problem PUSH_TOGETHER, info["loose"] (the caller looks again after the
    teammates pushed the tiles together); allow_scale True (still off after that) -> rescale
    (<= scale_max) and info["camera_change"]. Shorter than that: gaps cannot make the row
    shorter, so it is rescaled at once (<= scale_max) as a camera change (12/09).
    Larger than scale_max: a problem (stop and ask), never corrected."""
    res = locate_row(img, cal, pitch, tile_t, tile_h, lim, params, ref_slot1_st,
                     ignore=ignore)
    n_pairs = res.n_seams
    res.info["scale_mode"] = "fixed" if fixed else "per_look"
    if n_pairs < lim["scale_min_seams"]:
        if fixed:
            # 12/15 (game_125406): after chows / discards fewer tiles touch, so fewer seams.
            # The accuracy test fixed the scale: keep the calibration, only warn (logged).
            res.info["scale_unchecked"] = True
            res.info["scale_warning"] = ("only %d seams (scale check needs %d): scale not "
                                         "checked, the fixed calibration is kept"
                                         % (n_pairs, lim["scale_min_seams"]))
            res.info["raw_pitch_mm"] = round(res.pitch_mm, 3)
            return res, cal
        res.problems.append("only %d seams: the scale cannot be checked (need %d)"
                            % (n_pairs, lim["scale_min_seams"]))
        return res, cal
    err = res.pitch_mm / pitch - 1.0
    res.info["scale_error_pct"] = round(100 * err, 3)
    res.info["raw_pitch_mm"] = round(res.pitch_mm, 3)
    if fixed:
        if abs(err) <= lim["loose_row_error"]:
            return res, cal
        # only a LONG pitch can come from gaps between the tiles; a short one is always the
        # camera (12/09): corrected at once below, never 請把牌推緊
        if not allow_scale and err > 0:
            res.info["loose"] = True
            res.problems.append(
                "%s (push the tiles together): tile pitch %.2f mm, expected %.2f (%+.1f %%, "
                "more than %.0f %%): small gaps between the tiles, or the camera changed"
                % (PUSH_TOGETHER, res.pitch_mm, pitch, 100 * err, 100 * lim["loose_row_error"]))
            return res, cal
    elif abs(err) <= lim["scale_deadband"]:
        return res, cal
    if abs(err) > lim["scale_max"]:
        res.problems.append("scale error %+.1f %% (measured pitch %.2f mm vs %.2f): more than "
                            "+-%.0f %%, the calibration does not fit this image"
                            % (100 * err, res.pitch_mm, pitch, 100 * lim["scale_max"]))
        return res, cal
    cal2 = cal.rescaled(1.0 / (1.0 + err))
    res2 = locate_row(img, cal2, pitch, tile_t, tile_h, lim, params, ref_slot1_st,
                     ignore=ignore)
    res2.info["scale_mode"] = res.info["scale_mode"]
    res2.info["scale_error_pct"] = round(100 * err, 3)
    res2.info["raw_pitch_mm"] = res.info["raw_pitch_mm"]
    res2.info["scale_error_after_pct"] = round(100 * (res2.pitch_mm / pitch - 1.0), 3)
    if fixed:
        res2.info["camera_change"] = True
    return res2, cal2


def draw(img: np.ndarray, cal: Calib, res: RowResult, tile_w: float, tile_t: float,
         tile_h: float, ok: bool) -> np.ndarray:
    """The 17 slots outlined on the TM image (green = tile, grey = empty slot)."""
    out = img.copy()
    d = np.asarray(res.info["dir_st"])
    nrm = np.array([-d[1], d[0]])
    for k, (c, o) in enumerate(zip(res.centres_st, res.occupied), 1):
        c = np.asarray(c)
        q = [c + sa * tile_w / 2 * d + sb * tile_t / 2 * nrm
             for sa, sb in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        px = cal.top_to_image(np.array(q), tile_h).astype(np.int32)
        cv2.polylines(out, [px.reshape(-1, 1, 2)], True, (0, 200, 0) if o else (160, 160, 160), 3)
        cpx = cal.top_to_image([c], tile_h)[0]
        cv2.putText(out, str(k), (int(cpx[0]) - 12, int(cpx[1]) - 60), cv2.FONT_HERSHEY_SIMPLEX,
                    1.2, (0, 0, 255), 3)
    cv2.putText(out, "PASS" if ok else "FAIL", (40, 80), cv2.FONT_HERSHEY_SIMPLEX, 2.5,
                (0, 180, 0) if ok else (0, 0, 255), 6)
    return out


# ---- accuracy test: refine the calibration with arm-measured tile centres ------------------
def fit_correction(cam_st, true_st, nadir_st, allow_scale: bool = True,
                   min_resid_mm: float = 1.0, min_gain: float = 0.5) -> dict:
    """true = N + d + f (cam - N). Offset first (f = 1); the scale f only if the data supports
    it: the offset-only fit leaves > min_resid_mm and the scale removes > min_gain of the rms.
    With tiles on one line the nadir cannot be told apart from the offset, so only an offset
    and one scale about the (estimated) nadir are fitted."""
    cam = np.atleast_2d(np.asarray(cam_st, np.float64))
    tru = np.atleast_2d(np.asarray(true_st, np.float64))
    n = np.asarray(nadir_st, np.float64)
    d0 = (tru - cam).mean(axis=0)
    r0 = tru - (cam + d0)
    rms0 = float(np.sqrt((r0 ** 2).sum(axis=1).mean()))
    out = dict(offset_only=dict(d_st=[float(v) for v in d0], f=1.0, rms_mm=round(rms0, 3),
                                resid_st=np.round(r0, 2).tolist()))
    use = out["offset_only"]
    if allow_scale and len(cam) >= 3:
        A = np.zeros((2 * len(cam), 3))
        A[0::2, 0], A[1::2, 1] = 1.0, 1.0
        A[:, 2] = (cam - n).ravel()
        y = (tru - n).ravel()
        dx, dy, f = np.linalg.lstsq(A, y, rcond=None)[0]
        r1 = tru - (n + [dx, dy] + f * (cam - n))
        rms1 = float(np.sqrt((r1 ** 2).sum(axis=1).mean()))
        out["with_scale"] = dict(d_st=[float(dx), float(dy)], f=float(f), rms_mm=round(rms1, 3),
                                 resid_st=np.round(r1, 2).tolist())
        if np.abs(r0).max() > min_resid_mm and rms1 < (1 - min_gain) * rms0:
            use = out["with_scale"]
    out["used"] = "with_scale" if use is out.get("with_scale") else "offset_only"
    # the correction is applied on top of the existing post correction: cam already includes it
    return out


def corrected(cal: Calib, corr: dict, new_id: str) -> Calib:
    """cal with the fitted correction composed onto its post correction."""
    u = corr[corr["used"]]
    d, f = np.asarray(u["d_st"]), float(u["f"])
    # p -> N + d0 + f0 (p - N), then q -> N + d + f (q - N):  N + d + f d0 + f f0 (p - N)
    d_new = d + f * np.asarray(cal.post_d)
    return cal._copy(calib_id=new_id, post_d=(float(d_new[0]), float(d_new[1])),
                     post_f=float(f * cal.post_f))


def along_across(err_st, frame_deg_row: float = 0.0) -> Tuple[float, float]:
    """A frame error vector (s, t) as (along the row, across) for a row turned frame_deg_row
    against the frame s axis."""
    a = math.radians(frame_deg_row)
    e = np.asarray(err_st, np.float64)
    return (float(e[0] * math.cos(a) + e[1] * math.sin(a)),
            float(-e[0] * math.sin(a) + e[1] * math.cos(a)))
