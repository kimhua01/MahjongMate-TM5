"""Are the teammates' hands away from the hand row? (12/16)

Webcam frames are compared on the FACES of the tiles that stand (the 17 session points): the
people behind the row always move, so the rest of the image says nothing. Per tile the share
of pixels whose grey level changed by more than PIXEL_STEP; the largest share counts.

12/15 webcam images, 0.7-0.9 s apart: hands at the row (game_105028, 150-160 s) 0.047-0.94
in every interval; nobody at the row 0.000-0.039 (80 intervals). Limit still_max_frac 0.045.
Image files or live frames; nothing moves.
"""
from __future__ import annotations

from typing import Callable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

PIXEL_STEP = 20
CELL = (0.45, 0.75, 0.6)         # of the point spacing: half width, up, down


def _grey(img: np.ndarray) -> np.ndarray:
    g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(g, (5, 5), 0).astype(np.int16)


def face_change(a: np.ndarray, b: np.ndarray, points: Sequence[Sequence[float]],
                slots: Optional[Sequence[int]] = None) -> Tuple[float, int]:
    """(largest changed share, its slot) over the faces of `slots` (None = all 17)."""
    pts = np.asarray(points, np.float64)
    sp = float(np.median(np.linalg.norm(np.diff(pts, axis=0), axis=1)))
    ga, gb = _grey(a), _grey(b)
    best = (0.0, 0)
    for k in slots or range(1, len(pts) + 1):
        u, v = pts[k - 1]
        x0, x1 = max(0, int(u - CELL[0] * sp)), int(u + CELL[0] * sp)
        y0, y1 = max(0, int(v - CELL[1] * sp)), int(v + CELL[2] * sp)
        d = np.abs(ga[y0:y1, x0:x1] - gb[y0:y1, x0:x1])
        if d.size:
            best = max(best, (float((d > PIXEL_STEP).mean()), int(k)))
    return best


class StillWatch:
    """Fed by `tick()`: is the row still, and since when? A frame is compared with the one
    before AND with the first frame of the still period (a slow hand changes little per
    frame). `grab` -> webcam image (raises = no image, counts as moving)."""

    def __init__(self, grab: Callable[[], np.ndarray], points: Callable[[], Optional[list]],
                 still_s: float, max_frac: float, clock: Callable[[], float],
                 log: Callable[[dict], None] = lambda e: None):
        self.grab, self.points, self.clock, self.log = grab, points, clock, log
        self.still_s, self.max_frac = still_s, max_frac
        self.slots: Optional[List[int]] = None
        self.reset()

    def reset(self) -> None:
        self.prev = self.first = None
        self.since: Optional[float] = None
        self.moved = False                    # motion seen since reset()
        self.last = (0.0, 0)
        self.error: Optional[str] = None

    def sample(self) -> Optional[np.ndarray]:
        """One webcam frame, or None (logged once per reset)."""
        try:
            return self.grab()
        except Exception as exc:
            if self.error is None:
                self.log(dict(source="vision", event="still_no_image", error=repr(exc)))
            self.error = repr(exc)
            return None

    def change(self, a, b) -> Tuple[float, int]:
        pts = self.points()
        return (0.0, 0) if pts is None else face_change(a, b, pts, self.slots)

    def tick(self) -> bool:
        """True = no motion for still_s seconds."""
        img, now = self.sample(), self.clock()
        if img is None:
            self.prev = self.first = self.since = None
            return False
        if self.prev is None:
            self.prev = self.first = img
            self.since = now
            return False
        self.last = max(self.change(self.prev, img), self.change(self.first, img))
        self.prev = img
        if self.last[0] > self.max_frac:
            self.moved = True
            self.first, self.since = img, now
            return False
        return now - self.since >= self.still_s
