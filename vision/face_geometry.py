"""Front face of every standing hand tile from the known row geometry (12/04).

Replaces the ivory-blob box of vision/hand_row.py for READING a tile (the blob box
took in the white guide paper, white things behind the row, the tile side faces and
the 排尺). Inputs: the 17 webcam points of the session (clicked tile
centres, session_layout "webcam") and one or more images of the full row taken
from the same webcam place (the row image used for the clicks, the label images).

  centres  u(k) = (a k + b) / (c k + 1), k = 0..16: the image of 17 equally spaced
           points on a straight line under a pinhole camera; v = line through the
           clicked v against u. Removes the click noise (about +-5 px).
  width    w(k) = pitch_px(k) * tile_width_mm / pitch_mm (face and pitch are
           foreshortened alike, both lie along the row).
  top /    measured per position in every given image (vertical grey profile in a
  bottom   narrow strip at the centre: top = largest dark -> bright step in
           [v - 0.65 p, v - 0.35 p]; bottom = largest step up to the paper in
           [v + 0.35 p, v + 0.62 p], p = face width x EDGE_SCALE, the window unit
           tuned on the 12/03 spaced row where p was the 35.8 mm pitch; 12/08: scaled by
           the face, not the pitch, so the touching row (pitch = tile width) works too),
           median over the images, then one robust
           straight line y = a + b u each (positions more than `tol_px` off the
           line are dropped and the line refitted; at least 12 of 17 must agree).
           So the face height changes linearly along the row, as it does for a
           straight row of equal tiles.
           Bottom edge, both table kinds (12/08): on the white guide paper the
           face -> paper step is dark -> bright ("up"); on the bare black cloth the face
           -> cloth step is bright -> dark ("down"). `bottom` "auto" picks per image and
           position from the grey level just below the face window vs the face.
  checks   face height / width between 1.15 and 1.8 (upright face 32.76 / 24.73 =
           1.32; the width shrinks when the row is turned away from the camera),
           else GeometryError.
  quad(k)  the 4 corners of the front face of position k (tile placed at its box
           centre); a tile shifted along the row is found by the template search.

Works on image files; nothing moves.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

N = 17
RATIO_RANGE = (1.15, 1.8)        # face height / width in the image
MIN_AGREE = 12                   # positions on each edge line (12/03: top 16, bottom 15)
EDGE_SCALE = 35.80 / 24.70       # edge-window unit / face width (the 12/03 spaced row)


class GeometryError(Exception):
    """The face geometry could not be measured. Nothing was written."""


def fit_u(us: Sequence[float]) -> np.ndarray:
    """Least-squares fit u(k) = (a k + b) / (c k + 1) to the 17 clicked u values."""
    us = np.asarray(us, np.float64)
    k = np.arange(len(us), dtype=np.float64)
    A = np.stack([k, np.ones_like(k), -k * us], axis=1)        # u = a k + b - c k u
    (a, b, c), *_ = np.linalg.lstsq(A, us, rcond=None)
    return (a * k + b) / (c * k + 1.0)


def pitch_px(centres: np.ndarray) -> np.ndarray:
    """Image distance to the neighbouring positions (central differences)."""
    n = len(centres)
    out = np.zeros(n)
    for k in range(n):
        a, b = (k - 1, k + 1) if 0 < k < n - 1 else ((0, 1) if k == 0 else (n - 2, n - 1))
        out[k] = float(np.linalg.norm(centres[b] - centres[a])) / (b - a)
    return out


def robust_line(x: Sequence[float], y: Sequence[float], tol_px: float, min_points: int = 6
                ) -> Tuple[float, float, List[int]]:
    """y = a + b x, refitted without points more than tol_px off. Returns (a, b, kept)."""
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    ok = [i for i in range(len(x)) if np.isfinite(y[i])]
    best: List[int] = []                       # start: the pair line with most inliers
    for i in ok:
        for j in ok:
            if j <= i or x[j] == x[i]:
                continue
            b = (y[j] - y[i]) / (x[j] - x[i])
            inl = [m for m in ok if abs(y[m] - (y[i] + b * (x[m] - x[i]))) <= tol_px]
            if len(inl) > len(best):
                best = inl
    keep = best
    for _ in range(5):
        if len(keep) < min_points:
            raise GeometryError("only %d of %d positions agree on a straight face edge "
                                "(need %d)" % (len(keep), len(x), min_points))
        b, a = np.polyfit(x[keep], y[keep], 1)
        res = np.abs(y - (a + b * x))
        new = [i for i in ok if res[i] <= tol_px]
        if new == keep:
            break
        keep = new
    return float(a), float(b), keep


BOTTOM_MODES = ("auto", "up", "down")
PAPER_GREY = 120.0           # 75th percentile just below the faces: paper ~200+, cloth < 80


def table_kind(g: np.ndarray, centres, widths) -> str:
    """"up" (white paper under the faces) or "down" (black cloth), one vote per position
    from the band just below the expected face bottom (v + 0.50 p .. v + 0.62 p)."""
    h, w = g.shape
    votes = []
    for (u, v), p in zip(centres, np.asarray(widths, np.float64) * EDGE_SCALE):
        hw = max(2, int(0.22 * p))
        y0, y1 = int(v + 0.50 * p), int(v + 0.62 * p) + 1
        x0, x1 = max(0, int(u) - hw), min(w, int(u) + hw)
        if y0 >= h or y1 <= y0:
            continue
        votes.append(float(np.percentile(g[y0:min(h, y1), x0:x1], 75)) > PAPER_GREY)
    return "up" if votes and sum(votes) * 2 >= len(votes) else "down"


def measure_edges(img: np.ndarray, centres: np.ndarray, widths: np.ndarray,
                  bottom: str = "auto") -> List[Tuple[float, float]]:
    """(top, bottom) image row of the front face at every position (one image).
    `widths` = front-face width in px per position; the search windows scale with it.
    `bottom`: "up" = dark -> bright below the face (paper), "down" = bright -> dark (black
    cloth), "auto" = from the grey level below the window vs the face."""
    if bottom not in BOTTOM_MODES:
        raise GeometryError("bottom must be one of %s" % (BOTTOM_MODES,))
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float64)
    h, w = g.shape
    out = []
    if bottom == "auto":
        bottom = table_kind(g, centres, widths)
    for (u, v), p in zip(centres, np.asarray(widths, np.float64) * EDGE_SCALE):
        hw = max(2, int(0.22 * p))
        y0, y1 = max(0, int(v - 0.75 * p)), min(h, int(v + 0.75 * p))
        x0, x1 = max(0, int(u) - hw), min(w, int(u) + hw)
        prof = np.convolve(np.median(g[y0:y1, x0:x1], axis=1), np.ones(3) / 3.0, mode="same")
        step = np.full(len(prof), np.nan)
        for i in range(3, len(prof) - 4):
            step[i] = prof[i + 1:i + 4].mean() - prof[i - 3:i].mean()   # > 0: bright below

        def best(lo_f, hi_f, sign):
            lo, hi = int(v + lo_f * p) - y0, int(v + hi_f * p) - y0
            lo, hi = max(lo, 3), min(hi, len(prof) - 4)
            if hi <= lo:
                return float("nan")
            seg = sign * step[lo:hi]
            return y0 + lo + int(np.nanargmax(seg))

        mode = bottom
        out.append((float(best(-0.65, -0.35, 1.0)),
                    float(best(0.35, 0.62, 1.0 if mode == "up" else -1.0))))
    return out


@dataclass
class FaceGeometry:
    centres: List[Tuple[float, float]]       # fitted box centres in the image (px)
    widths: List[float]                       # front-face width per position (px)
    top: Tuple[float, float]                  # y = a + b u of the face top edge
    bottom: Tuple[float, float]               # y = a + b u of the face bottom edge
    size_px: Tuple[int, int]
    info: Optional[dict] = None               # measurement details (report only)

    def height(self, k: int) -> float:
        u = self.centres[k][0]
        return (self.bottom[0] + self.bottom[1] * u) - (self.top[0] + self.top[1] * u)

    def quad(self, k: int, du: float = 0.0) -> List[List[float]]:
        """Front face of position k (0-based), shifted du px along the image x axis."""
        u = self.centres[k][0] + du
        hw = self.widths[k] / 2.0
        xl, xr = u - hw, u + hw
        t = lambda x: self.top[0] + self.top[1] * x          # noqa: E731
        b = lambda x: self.bottom[0] + self.bottom[1] * x    # noqa: E731
        return [[xl, t(xl)], [xr, t(xr)], [xr, b(xr)], [xl, b(xl)]]

    def as_dict(self) -> dict:
        return dict(centres=[[round(u, 2), round(v, 2)] for u, v in self.centres],
                    widths=[round(x, 2) for x in self.widths],
                    top=[round(self.top[0], 4), round(self.top[1], 6)],
                    bottom=[round(self.bottom[0], 4), round(self.bottom[1], 6)],
                    size_px=list(self.size_px), info=self.info)

    @classmethod
    def from_dict(cls, d: dict) -> "FaceGeometry":
        return cls([tuple(c) for c in d["centres"]], list(d["widths"]), tuple(d["top"]),
                   tuple(d["bottom"]), tuple(d["size_px"]), d.get("info"))


def build(images: Sequence[np.ndarray], points_px: Sequence[Sequence[float]],
          tile_w_mm: float, pitch_mm: float, tol_px: float = 3.0,
          bottom_from: Optional[Tuple[float, float]] = None,
          bottom: str = "auto") -> FaceGeometry:
    """Face geometry of one webcam placement from its clicked points and >= 1 row images.

    `bottom_from` = (a, b) of a face-height line H(u) = a + b u, used instead of the
    measured bottom edge when the bottoms are hidden (e.g. the 12/02 排尺)."""
    if len(points_px) != N:
        raise GeometryError("need %d webcam points, got %d" % (N, len(points_px)))
    if not images:
        raise GeometryError("need at least one row image")
    size = (images[0].shape[1], images[0].shape[0])
    if any((im.shape[1], im.shape[0]) != size for im in images):
        raise GeometryError("the row images differ in size")
    pts = np.asarray(points_px, np.float64)
    u = fit_u(pts[:, 0])
    bv, av = np.polyfit(pts[:, 0], pts[:, 1], 1)
    centres = np.stack([u, av + bv * u], axis=1)
    pitch = pitch_px(centres)
    widths = pitch * tile_w_mm / pitch_mm
    per_img = np.array([measure_edges(im, centres, widths, bottom)
                        for im in images])                                    # (n, 17, 2)
    med = np.nanmedian(per_img, axis=0)
    ta, tb, tkeep = robust_line(u, med[:, 0], tol_px, MIN_AGREE)
    if bottom_from is None:
        ba, bb, bkeep = robust_line(u, med[:, 1], tol_px, MIN_AGREE)
    else:
        ba, bb, bkeep = ta + bottom_from[0], tb + bottom_from[1], []
    info = dict(n_images=len(images), tol_px=tol_px,
                top_measured=[round(float(x), 1) for x in med[:, 0]],
                bottom_measured=[round(float(x), 1) for x in med[:, 1]],
                top_used=[k + 1 for k in tkeep],
                bottom_used=[k + 1 for k in bkeep] if bottom_from is None else "height line given",
                click_residual_px=[round(float(np.linalg.norm(c - p)), 1)
                                   for c, p in zip(centres, pts)])
    geo = FaceGeometry([tuple(map(float, c)) for c in centres], [float(x) for x in widths],
                       (ta, tb), (ba, bb), size, info)
    ratio = [geo.height(k) / geo.widths[k] for k in range(N)]
    if min(ratio) < RATIO_RANGE[0] or max(ratio) > RATIO_RANGE[1]:
        raise GeometryError("face height / width %.2f..%.2f outside %.2f..%.2f: the edges found "
                            "are not the tile faces" % (min(ratio), max(ratio), *RATIO_RANGE))
    return geo
