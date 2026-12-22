"""Where are the 17 hand-row positions on the table? One interface for every source.

The game logic only knows position numbers 1..17; the arm needs their table XY.
Everything that needs the XY (robot/actions.py, vision/hand_row.py) gets it from a
`TilePositions` object, so the source can change without touching the game logic:

  SessionLayoutPositions  now: tile 1 and tile 17 taught this session
                          (config/session_layout.json), 17 points evenly in between.
  FixedPositions          any list of 17 measured points; the TM-camera
                          localization of the standing tiles will hand its result
                          over in this form.

A source gives `xy()` = 17 (x, y) in the robot base frame [mm], position 1 first,
and `source` = a short text for the log. Nothing moves on import.
"""
from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

from common import session_layout as sl

Point = Tuple[float, float]
N_POSITIONS = sl.N_POSITIONS


class PositionError(ValueError):
    """The positions are unusable (wrong count, not finite, out of order). Nothing moved."""


class TilePositions:
    """Base class: 17 table points, position 1 first."""
    source = "?"

    def xy(self) -> List[Point]:
        raise NotImplementedError

    # helpers shared by every source
    def pitch_mm(self) -> float:
        """Mean distance between neighbouring positions."""
        p = self.xy()
        return math.dist(p[0], p[-1]) / (len(p) - 1)

    def min_spacing_mm(self) -> float:
        p = self.xy()
        return min(math.dist(a, b) for a, b in zip(p, p[1:]))


def check_points(points: Sequence[Sequence[float]], n: int = N_POSITIONS) -> List[Point]:
    """n finite (x, y) points, all different, in order along a line (position 1 first)."""
    if len(points) != n:
        raise PositionError("need %d positions, got %d" % (n, len(points)))
    pts = []
    for k, p in enumerate(points, 1):
        if (len(p) != 2 or not all(isinstance(v, (int, float)) and not isinstance(v, bool)
                                   and math.isfinite(v) for v in p)):
            raise PositionError("position %d must be (x, y), got %r" % (k, p))
        pts.append((float(p[0]), float(p[1])))
    # order: every point is farther from position 1 than the one before it
    d = [math.dist(pts[0], q) for q in pts]
    if any(b <= a for a, b in zip(d, d[1:])):
        raise PositionError("positions are not in order 1..%d along the row" % n)
    return pts


class FixedPositions(TilePositions):
    def __init__(self, points: Sequence[Sequence[float]], source: str = "fixed"):
        self._pts = check_points(points)
        self.source = source

    def xy(self) -> List[Point]:
        return list(self._pts)


class SessionLayoutPositions(TilePositions):
    """Today's taught row (config/session_layout.json). `require_today` for real runs."""

    def __init__(self, path: str = sl.SESSION_PATH, require_today: bool = True,
                 data: Optional[dict] = None):
        self.data = data if data is not None else sl.load(path, require_today=require_today)
        self._pts = check_points(sl.positions(self.data))
        self.source = "session %s (tile 1 / tile 17 taught)" % self.data["date"]

    def xy(self) -> List[Point]:
        return list(self._pts)

    def webcam_points(self) -> Optional[dict]:
        """The 17 webcam image points of this session (tools/session_setup.py columns)."""
        return self.data.get("webcam")


# ---- camera / coordinates switch --------------------------------------------------------
SOURCES = ("camera", "coordinates")
GATE_KEYS = ["vision.top.calib_file", "vision.top.check_file", "vision.top.positions_file",
             "vision.top.accuracy_file", "vision.top.max_diff_to_coordinates_mm"]


class CameraPositions(FixedPositions):
    """The 17 tile centres measured by the TM camera top view (tools/top_calib.py locate);
    the webcam points stay those of today's session file (reads matched by order)."""

    def __init__(self, points, session: dict, source: str):
        super().__init__(points, source)
        self.data = session

    def webcam_points(self) -> Optional[dict]:
        return self.data.get("webcam")


def _path(p: str) -> str:
    import os
    return p if os.path.isabs(p) else os.path.join(sl.ROOT, p)


def _json(path: str) -> Optional[dict]:
    import json
    import os
    if not os.path.exists(path):
        return None
    try:
        with open(path, encoding="utf-8") as fp:
            return json.load(fp)
    except (OSError, ValueError):
        return None


def calib_id(cal: Optional[dict]) -> Optional[str]:
    return None if not cal else "%s %s" % (cal.get("date"), cal.get("made_at"))


def camera_gate(cfg, session: dict, today: str) -> Tuple[Optional[List[Point]], str]:
    """(17 camera points or None, why). 12/08: camera-guided picks only after the
    lab B accuracy test passed (along +-3.4, across +-6 mm) with the calibration in use,
    and only if today's checks passed: empty-guide snap (exposure, crosses vs the
    calibration) and the row locate (16 seams, widths, distance to the coordinates,
    exposure). Anything missing or failed -> None and the reason."""
    import math as _m
    cfg.require(GATE_KEYS)
    cal = _json(_path(cfg.get("vision.top.calib_file", str)))
    if cal is None:
        return None, "no TM top-view calibration (tools/top_calib.py fit)"
    acc = _json(_path(cfg.get("vision.top.accuracy_file", str)))
    if acc is None or not acc.get("passed"):
        return None, ("the lab B accuracy test has not passed yet%s"
                      % ("" if acc is None else " (%s)" % acc.get("why")))
    if acc.get("calib_id") != calib_id(cal):
        return None, ("the accuracy test was made with calibration %s, the calibration in use "
                      "is %s: repeat the accuracy test" % (acc.get("calib_id"), calib_id(cal)))
    chk = _json(_path(cfg.get("vision.top.check_file", str)))
    if chk is None or chk.get("date") != today:
        return None, "no top-view check today (tools/top_calib.py check on the empty guide)"
    if not chk.get("ok"):
        return None, "today's top-view check failed: %s" % chk.get("why")
    loc = _json(_path(cfg.get("vision.top.positions_file", str)))
    if loc is None or loc.get("date") != today:
        return None, "no row locate today (tools/top_calib.py locate)"
    if loc.get("problems"):
        return None, "today's row locate failed: %s" % "; ".join(loc["problems"])
    if loc.get("calib_id") != calib_id(cal):
        return None, "the row locate used another calibration"
    row = [list(session["tile1_xy"]), list(session["tile17_xy"])]
    if any(_m.dist(a, b) > 0.01 for a, b in zip(row, loc.get("row", []))) or len(loc.get("row", [])) != 2:
        return None, "the row locate was made for another guide row than today's session file"
    try:
        pts = check_points(loc["centres_xy"])
    except (PositionError, KeyError) as exc:
        return None, "row locate result unusable: %s" % exc
    coords = sl.positions(session)
    worst = max(_m.dist(a, b) for a, b in zip(pts, coords))
    lim = cfg.get("vision.top.max_diff_to_coordinates_mm", float)
    if worst > lim:
        return None, "a camera position is %.1f mm from the coordinates row (max %.1f)" % (worst,
                                                                                         lim)
    from robot.actions import row_reach_problems
    reach = row_reach_problems(pts, cfg.get_vector("robot.row_reach_mm", 2))
    if reach:
        return None, reach[0]
    return pts, ("camera: accuracy test passed %s (along max %.1f, across max %.1f mm), check "
                 "%s, locate %s" % (acc.get("date"), acc.get("along_max_mm", float("nan")),
                                    acc.get("across_max_mm", float("nan")), chk.get("at"),
                                    loc.get("at")))


def guide_calib_positions(cfg, session_path: str = sl.SESSION_PATH, require_today: bool = True,
                          session: Optional[dict] = None) -> Tuple[TilePositions, str]:
    """BACKUP CODE (12/08 two-height guide calibration, tools/top_calib.py): camera points
    when camera_gate allows, else the coordinates. Not used by the programs since the
    guide-free main mode."""
    cfg.require(["layout.source"])
    if cfg.get("layout.source", str) not in SOURCES:
        from common.config import ConfigError
        raise ConfigError('layout.source must be "camera" or "coordinates", got %r'
                          % cfg.get("layout.source", str))
    coords = SessionLayoutPositions(session_path, require_today, data=session)
    if cfg.get("layout.source", str) == "coordinates":
        return coords, "coordinates (layout.source = coordinates)"
    today = sl.today() if require_today else coords.data["date"]
    pts, why = camera_gate(cfg, coords.data, today)
    if pts is None:
        return coords, "coordinates: camera not used because %s" % why
    return CameraPositions(pts, coords.data, "TM camera top view %s" % today), why


SWITCH_TO_GUIDE = "python3 tools/row_cam.py mode guide"


def choose_positions(cfg, session_path: str = sl.SESSION_PATH, require_today: bool = True,
                     session: Optional[dict] = None, camera=None) -> Tuple[TilePositions, str]:
    """The positions to use and why (printed and logged by the caller).

    layout.source "coordinates": guide A, today's session file (the backup).
    layout.source "camera" (guide-free main mode): `camera(session_data)` gives the
    positions from a TM-camera look (app/row_camera.camera_positions; it raises CameraStop
    with the reason and the switch command). There is NO fallback to the coordinates by
    itself: without the guide the tiles are not at the coordinates."""
    cfg.require(["layout.source"])
    want = cfg.get("layout.source", str)
    if want not in SOURCES:
        from common.config import ConfigError
        raise ConfigError('layout.source must be "camera" or "coordinates", got %r' % want)
    coords = SessionLayoutPositions(session_path, require_today, data=session)
    if want == "coordinates":
        return coords, "coordinates (layout.source = coordinates, guide A)"
    if camera is None:
        raise PositionError("layout.source is \"camera\" (guide-free): this command needs a "
                            "TM-camera look first (in a dry run: --top-image FILE). Backup with "
                            "guide A: %s" % SWITCH_TO_GUIDE)
    return camera(coords.data)
