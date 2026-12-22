"""Where are the 17 hand-row positions in the webcam image? (once per session)

The webcam is put back on the table every session, so the image point of each
position (1..17) is found again in the first full-row image (17 standing tiles):

  auto   ivory tile faces (low saturation, high value in HSV) -> outer contours ->
         tile-sized blobs in one horizontal band. Accepted only if exactly 17 blobs
         are found and their spacing is regular; otherwise use click.
  click  a teammate clicks the 17 tile centres once, in order 1..17.

Position 1 is the tile farthest from the robot base; which image side that is
depends on where the webcam stands, so the caller says it (pos1 "left"/"right").
Works on image files; nothing moves.
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

N = 17
Point = Tuple[float, float]
Box = Tuple[int, int, int, int]


class RowPointsError(Exception):
    """The 17 positions could not be found in the image."""


def ivory_mask(img: np.ndarray, s_max: int, v_min: int) -> np.ndarray:
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = ((hsv[:, :, 1] <= s_max) & (hsv[:, :, 2] >= v_min)).astype(np.uint8) * 255
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


def tile_boxes(img: np.ndarray, s_max: int, v_min: int, min_area_frac: float = 2e-4
               ) -> List[Box]:
    """Bounding boxes of tile-like ivory blobs that lie in the main horizontal band."""
    mask = ivory_mask(img, s_max, v_min)
    found = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = found[0] if len(found) == 2 else found[1]      # OpenCV 4 / 3
    min_area = min_area_frac * img.shape[0] * img.shape[1]
    boxes = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w * h >= min_area and 0.8 <= h / max(w, 1) <= 3.0:
            boxes.append((x, y, w, h))
    if not boxes:
        return []
    mid = float(np.median([y + h / 2 for x, y, w, h in boxes]))
    return [b for b in boxes if b[1] <= mid <= b[1] + b[3]]


def find_row_points(img: np.ndarray, pos1: str, s_max: int, v_min: int) -> List[Point]:
    """Centres of positions 1..17, or RowPointsError (then use click)."""
    if pos1 not in ("left", "right"):
        raise ValueError("pos1 must be 'left' or 'right'")
    boxes = sorted(tile_boxes(img, s_max, v_min), key=lambda b: b[0])
    if len(boxes) != N:
        raise RowPointsError("found %d tile-like blobs, need %d (all 17 tiles standing, "
                             "nothing else white in view?). Use --click" % (len(boxes), N))
    pts = [(x + w / 2.0, y + h / 2.0) for x, y, w, h in boxes]
    steps = np.diff([p[0] for p in pts])
    if steps.min() <= 0 or steps.min() < 0.5 * steps.max():
        raise RowPointsError("spacing between the found tiles is irregular (%.0f..%.0f px). "
                             "Use --click" % (steps.min(), steps.max()))
    widths = [b[2] for b in boxes]
    if min(widths) < 0.5 * max(widths):
        raise RowPointsError("found tiles differ in width (%d..%d px): blobs merged or cut. "
                             "Use --click" % (min(widths), max(widths)))
    return pts if pos1 == "left" else pts[::-1]


def check_points(points: Sequence[Sequence[float]], size: Tuple[int, int]) -> List[Point]:
    """17 clicked points inside the image, in order along the row (u strictly monotonic)."""
    if len(points) != N:
        raise RowPointsError("need %d points, got %d" % (N, len(points)))
    w, h = size
    pts = [(float(u), float(v)) for u, v in points]
    if not all(0 <= u < w and 0 <= v < h for u, v in pts):
        raise RowPointsError("a point lies outside the %d x %d image" % (w, h))
    d = np.diff([p[0] for p in pts])
    if not (np.all(d > 0) or np.all(d < 0)):
        raise RowPointsError("points are not in order 1..17 along the row")
    return pts


class ClickCollector:
    """State of the click window (kept apart from the GUI so it can be tested)."""

    def __init__(self, size: Tuple[int, int]):
        self.size = size
        self.points: List[Point] = []

    def click(self, u: float, v: float) -> None:
        if len(self.points) < N:
            self.points.append((float(u), float(v)))

    def undo(self) -> None:
        if self.points:
            self.points.pop()

    @property
    def done(self) -> bool:
        return len(self.points) == N

    def result(self) -> List[Point]:
        return check_points(self.points, self.size)


def draw(img: np.ndarray, points: Sequence[Point]) -> np.ndarray:
    out = img.copy()
    r = max(4, img.shape[1] // 200)
    for k, (u, v) in enumerate(points, 1):
        cv2.circle(out, (int(round(u)), int(round(v))), r, (0, 0, 255), -1)
        cv2.putText(out, str(k), (int(u) - r, int(v) - 3 * r), cv2.FONT_HERSHEY_SIMPLEX,
                    r / 6.0, (0, 0, 255), max(1, r // 3))
    return out


def click_points(img: np.ndarray, max_width: int = 1600) -> Optional[List[Point]]:  # pragma: no cover (GUI)
    """Window: left click = next centre (1..17), u = undo, Enter = done, Esc = cancel."""
    scale = min(1.0, max_width / img.shape[1])
    col = ClickCollector((img.shape[1], img.shape[0]))
    name = "click tile centres 1..17 (u = undo, Enter = done, Esc = cancel)"

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            col.click(x / scale, y / scale)

    cv2.namedWindow(name)
    cv2.setMouseCallback(name, on_mouse)
    try:
        while True:
            view = draw(img, col.points)
            if scale < 1.0:
                view = cv2.resize(view, None, fx=scale, fy=scale)
            cv2.imshow(name, view)
            key = cv2.waitKey(30) & 0xFF
            if key == 27:
                return None
            if key == ord("u"):
                col.undo()
            if key in (10, 13) and col.done:
                return col.result()
    finally:
        cv2.destroyWindow(name)
