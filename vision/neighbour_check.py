"""Did a neighbour tile move during a pick? (12/08)

Webcam image before the pick (the snapshot the discard was decided on) vs the next one: the
faces of the picked box's neighbours (k - 1, k + 1, standing in both) are compared by
normalised cross-correlation, the 'after' patch searched +- `search_px` (webcam shake,
re-focus). A neighbour that moved, fell or turned gives a low best score.
Box = the webcam point of the position, width = distance to the next point, height 1.2 x
width (the face of a standing tile). Threshold `min_ncc` is PROPOSED (12/08), from the
12/07 images only: same row, two images: >= 0.97; row changed: <= 0.6 (tests).
Image files only; nothing moves.
"""
from __future__ import annotations

from typing import Dict, List, Sequence

import cv2
import numpy as np


def _box(points, k: int, shape):
    pts = np.asarray(points, np.float64)
    i = k - 1
    j = i + 1 if i + 1 < len(pts) else i - 1
    w = float(np.linalg.norm(pts[j] - pts[i]))
    u, v = pts[i]
    x0, x1 = int(round(u - 0.4 * w)), int(round(u + 0.4 * w))
    y0, y1 = int(round(v - 0.55 * w)), int(round(v + 0.55 * w))
    h, wid = shape[:2]
    return max(0, x0), max(0, y0), min(wid, x1), min(h, y1)


def neighbour_scores(before: np.ndarray, after: np.ndarray, points: Sequence[Sequence[float]],
                     positions: Sequence[int], search_px: int = 6) -> Dict[int, float]:
    """Best NCC of each position's face patch (before) inside the after image (+- search)."""
    gb = cv2.cvtColor(before, cv2.COLOR_BGR2GRAY) if before.ndim == 3 else before
    ga = cv2.cvtColor(after, cv2.COLOR_BGR2GRAY) if after.ndim == 3 else after
    out = {}
    for k in positions:
        x0, y0, x1, y1 = _box(points, k, gb.shape)
        if x1 - x0 < 8 or y1 - y0 < 8:
            continue
        tpl = gb[y0:y1, x0:x1]
        a0, b0 = max(0, x0 - search_px), max(0, y0 - search_px)
        a1, b1 = min(ga.shape[1], x1 + search_px), min(ga.shape[0], y1 + search_px)
        win = ga[b0:b1, a0:a1]
        if win.shape[0] < tpl.shape[0] or win.shape[1] < tpl.shape[1] or tpl.std() < 1.0:
            continue
        out[k] = round(float(cv2.matchTemplate(win, tpl, cv2.TM_CCOEFF_NORMED).max()), 3)
    return out


def moved_neighbours(before, after, points, picked: int, standing: Sequence[int],
                     min_ncc: float, search_px: int = 6) -> List[int]:
    """Neighbours of `picked` (standing in the game before and after) whose face changed."""
    nb = [k for k in (picked - 1, picked + 1) if k in standing]
    sc = neighbour_scores(before, after, points, nb, search_px)
    return [k for k, s in sc.items() if s < min_ncc]
