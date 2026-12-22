"""Per-session hand-row layout (11/30): config/session_layout.json.

The teammates pack the tiles away after every session, so the hand row is
re-taught at the start of every session:
  - tile 1 and tile 17 X, Y (jogged over the placement guide, tools/session_setup.py teach)
  - the 17 position points in the webcam image (the webcam is re-placed too)
  - jog checks at positions 5, 9 and 13 (difference to the interpolated point)
The file carries its date. Anything that MOVES the arm refuses a file that is
missing or not from today; dry runs on a laptop may use an old file.

Config order for a run (later wins, only the listed keys):
  config/mahjongmate.json  <-  config/lab_values.json (LAB_KEYS, measured at the
  robot during a session)  <-  session layout (layout.tile1_xy, layout.tile17_xy)
Stdlib only; nothing moves on import.
"""
from __future__ import annotations

import copy
import datetime as _dt
import json
import math
import os
import time
from typing import Dict, List, Optional, Sequence, Tuple

from common.config import Config, ConfigError

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SESSION_PATH = os.path.join(ROOT, "config", "session_layout.json")
LAB_VALUES_PATH = os.path.join(ROOT, "config", "lab_values.json")
DATA_ROOT = os.path.join(ROOT, "data")     # copies go to DATA_ROOT/lab_MMDD/ (tests change it)
N_POSITIONS = 17
SPACED_PITCH_MM = 35.80         # the old spaced box guide (11/26 - 12/07); tests use it
PITCH_KEY = "layout.pitch_mm"   # nominal pitch of today's row (12/08: touching,
                                # = measured tile width 24.71 mm); the teach check uses it
TEACH_TOLERANCE_MM = 5.0        # |tile 1 .. tile 17 distance - 16 x pitch| allowed at teach
CHECK_POSITIONS = (5, 9, 13)
REUSE_TOLERANCE_MM = 2.0        # reuse (12/01): one jog check must be this close
C_STAYS_MM = 2.0                # 1C rule (11/30)
C_MOVES_MM = 3.0

# values the teammates may set at the robot (tools/pick_test.py set): key -> length (1 = number)
LAB_KEYS = {
    "robot.photo_pose": 6,
    "robot.finger_length_mm": 1,
    "robot.finger_thickness_mm": 1,
    "pick.grip_rz": 1,
    "pick.grip_height_mm": 1,
    "pick.release_z": 1,
    "pick.tilt_flip": 0,            # 0 = a switch: set it with 0 or 1, stored as false / true
    # push values for the reveal (12/04: measured / checked in lab A, last step)
    "robot.push_rz": 1,
    "push.direction_deg": 1,
    "push.approach_mm": 1,
    "push.through_mm": 1,
    "push.hover_clearance_mm": 1,
    "push.low_path": 0,
    "push.reveal_level": 1,         # 12/16, with tools/pick_test.py reveal-level
    "push.reveal_failures": 1,
    # TMflow project speed the waits are made for (12/08: 60 % in lab B,
    # then one Minimum run at 100 %); checked against the driver at every start
    "robot.project_speed_pct": 1,
    "nod.dz_mm": 1,
    "game.claims_enabled": 0,       # 0 = Minimum (no claims), 1 = Target
}
# Speed values: only as a whole step from config speed_steps (tools/pick_test.py speed N),
# never one by one with `set`.
SPEED_KEYS = ("robot.speed_pct", "robot.line_speed_mm_s", "robot.push_speed_mm_s",
              "robot.t_ptp_s", "robot.t_settle_s", "robot.t_grip_s", "pick.t_tilt_s",
              "robot.near_speed_mm_s", "robot.blend_mm", "robot.ptp_blend_pct")
LAB_KEYS.update({k: 1 for k in SPEED_KEYS})
INT_KEYS = ("push.reveal_level", "push.reveal_failures", "robot.speed_pct", "robot.project_speed_pct", "robot.ptp_blend_pct")


class SessionError(Exception):
    """config/session_layout.json is missing, broken or not from today. Nothing moved."""


def today() -> str:
    return _dt.date.today().isoformat()


def data_dir(date_iso: Optional[str] = None) -> str:
    """data/lab_MMDD/ for the given ISO date (default today)."""
    d = _dt.date.fromisoformat(date_iso) if date_iso else _dt.date.today()
    return os.path.join(DATA_ROOT, "lab_%02d%02d" % (d.month, d.day))


def _xy(value, what) -> Tuple[float, float]:
    if (not isinstance(value, (list, tuple)) or len(value) != 2 or not all(
            isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
            for v in value)):
        raise SessionError("%s must be [x, y] (two numbers), got %r" % (what, value))
    return float(value[0]), float(value[1])


# ---- the file -------------------------------------------------------------------
def validate(data: dict) -> dict:
    if not isinstance(data, dict):
        raise SessionError("session layout must be a JSON object")
    date = data.get("date")
    try:
        _dt.date.fromisoformat(date)
    except (TypeError, ValueError):
        raise SessionError("session layout 'date' must be YYYY-MM-DD, got %r" % (date,))
    _xy(data.get("tile1_xy"), "tile1_xy")
    _xy(data.get("tile17_xy"), "tile17_xy")
    for pos, chk in (data.get("checks") or {}).items():
        if not (pos.isdigit() and 1 <= int(pos) <= N_POSITIONS):
            raise SessionError("checks: position %r is not 1..%d" % (pos, N_POSITIONS))
        _xy(chk.get("jog_xy"), "checks[%s].jog_xy" % pos)
    cam = data.get("webcam")
    if cam is not None:
        pts = cam.get("points_px")
        if not isinstance(pts, list) or len(pts) != N_POSITIONS:
            raise SessionError("webcam.points_px must list %d [u, v] points" % N_POSITIONS)
        for k, p in enumerate(pts):
            _xy(p, "webcam.points_px[%d]" % k)
        _xy(cam.get("size_px"), "webcam.size_px")
        geo = cam.get("face_geometry")
        if geo is not None:
            _check_face_geometry(geo, cam.get("size_px"))
        if "date" in cam and cam["date"] != date:
            raise SessionError("webcam points are from %s, the row from %s: run "
                               "tools/session_setup.py columns again" % (cam["date"], date))
    return data


def _check_face_geometry(geo, size_px) -> None:
    """Shape check of webcam.face_geometry (written by session_setup.py columns, read by
    vision/face_geometry.FaceGeometry.from_dict)."""
    if not isinstance(geo, dict):
        raise SessionError("webcam.face_geometry must be a JSON object")
    cen, wid = geo.get("centres"), geo.get("widths")
    if not isinstance(cen, list) or len(cen) != N_POSITIONS:
        raise SessionError("webcam.face_geometry.centres must list %d [u, v] points"
                           % N_POSITIONS)
    for k, p in enumerate(cen):
        _xy(p, "webcam.face_geometry.centres[%d]" % k)
    if not isinstance(wid, list) or len(wid) != N_POSITIONS or \
            not all(isinstance(w, (int, float)) and w > 0 for w in wid):
        raise SessionError("webcam.face_geometry.widths must list %d positive numbers"
                           % N_POSITIONS)
    for key in ("top", "bottom"):
        _xy(geo.get(key), "webcam.face_geometry.%s" % key)
    if list(geo.get("size_px") or []) != list(size_px or []):
        raise SessionError("webcam.face_geometry.size_px %s differs from webcam.size_px %s"
                           % (geo.get("size_px"), size_px))


def load(path: str = SESSION_PATH, require_today: bool = True,
         on_date: Optional[str] = None) -> dict:
    """Read and check the session layout. `require_today`: refuse an old file (real runs)."""
    if not os.path.exists(path):
        raise SessionError("%s not found: run python3 tools/session_setup.py columns first "
                           "(or auto / teach)" % path)
    with open(path, encoding="utf-8") as fp:
        try:
            data = json.load(fp)
        except json.JSONDecodeError as exc:
            raise SessionError("%s: invalid JSON (%s)" % (path, exc)) from exc
    validate(data)
    want = on_date or today()
    if require_today and data["date"] != want:
        raise SessionError("%s is from %s, not from today (%s): the tiles were moved since. "
                           "Run tools/session_setup.py columns again (it writes today's row "
                           "from the method-B numbers and the webcam points)"
                           % (path, data["date"], want))
    return data


def save(data: dict, path: str = SESSION_PATH, keep_copy: bool = True) -> Optional[str]:
    """Write the session file; also a new timestamped copy in data/lab_MMDD/ (never overwritten)."""
    validate(data)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fp:
        json.dump(data, fp, indent=1, ensure_ascii=False)
        fp.write("\n")
    os.replace(tmp, path)
    if not keep_copy:
        return None
    return write_new(os.path.join(data_dir(data["date"]), "session_layout"), data)


def write_new(stem: str, data: dict) -> str:
    """Write JSON to stem_HHMMSS.json, never over an existing file."""
    os.makedirs(os.path.dirname(stem), exist_ok=True)
    base = "%s_%s" % (stem, time.strftime("%H%M%S"))
    path, k = base + ".json", 1
    while os.path.exists(path):
        k += 1
        path = "%s_%d.json" % (base, k)
    with open(path, "x", encoding="utf-8") as fp:
        json.dump(data, fp, indent=1, ensure_ascii=False)
        fp.write("\n")
    return path


METHOD_B_KEYS = ("layout.method_b_tile1_xy", "layout.method_b_tile17_xy")


def method_b_layout(cfg, date: Optional[str] = None) -> dict:
    """Today's layout from the fixed method-B row in the config (12/04): the guide is
    placed under the arm at these coordinates every session, so nothing is jogged."""
    cfg.require(list(METHOD_B_KEYS) + [PITCH_KEY])
    data = new_layout(cfg.get(METHOD_B_KEYS[0], list), cfg.get(METHOD_B_KEYS[1], list),
                      cfg.get(PITCH_KEY, float), date)
    data["taught_by"] = "method B: fixed row from config %s / %s" % METHOD_B_KEYS
    return data


def new_layout(tile1, tile17, pitch_mm: float, date: Optional[str] = None) -> dict:
    """A fresh session layout after the teach step; refuses a row whose length is not
    16 x `pitch_mm` (config layout.pitch_mm: 24.71 for the touching row)."""
    p1, p17 = _xy(tile1, "tile 1"), _xy(tile17, "tile 17")
    if not (isinstance(pitch_mm, (int, float)) and math.isfinite(pitch_mm) and pitch_mm > 0):
        raise SessionError("layout.pitch_mm must be a positive number, got %r" % (pitch_mm,))
    dist = math.dist(p1, p17)
    want = (N_POSITIONS - 1) * pitch_mm
    if abs(dist - want) > TEACH_TOLERANCE_MM:
        raise SessionError("tile 1 to tile 17 is %.1f mm, 16 x layout.pitch_mm %.2f = %.1f mm "
                           "(difference %.1f mm, allowed %.1f): jog both again, check the "
                           "guide's 100 mm scale bar and layout.pitch_mm"
                           % (dist, pitch_mm, want, dist - want, TEACH_TOLERANCE_MM))
    return {"_comment": "Hand row of ONE session. Written by tools/session_setup.py; "
                        "do not edit by hand.",
            "date": date or today(), "tile1_xy": list(p1), "tile17_xy": list(p17),
            "pitch_mm": float(pitch_mm),
            "taught_at": time.strftime("%H:%M:%S"), "checks": {}, "webcam": None}


# ---- geometry -------------------------------------------------------------------
def positions(data: dict, n: int = N_POSITIONS) -> List[Tuple[float, float]]:
    """Centres of positions 1..n, evenly spaced from tile 1 to tile 17."""
    (x1, y1), (x2, y2) = _xy(data["tile1_xy"], "tile1_xy"), _xy(data["tile17_xy"], "tile17_xy")
    return [(x1 + (x2 - x1) * k / (n - 1), y1 + (y2 - y1) * k / (n - 1)) for k in range(n)]


def pitch(data: dict, n: int = N_POSITIONS) -> float:
    return math.dist(data["tile1_xy"], data["tile17_xy"]) / (n - 1)


def add_check(data: dict, pos: int, jog_xy: Sequence[float]) -> dict:
    """Record a jog at `pos`; return the check entry (difference to the interpolated point)."""
    if not 1 <= pos <= N_POSITIONS:
        raise SessionError("position must be 1..%d" % N_POSITIONS)
    jx, jy = _xy(list(jog_xy), "jog")
    px, py = positions(data)[pos - 1]
    (x1, y1), (x2, y2) = data["tile1_xy"], data["tile17_xy"]
    L = math.dist((x1, y1), (x2, y2))
    u = ((x2 - x1) / L, (y2 - y1) / L)
    dx, dy = jx - px, jy - py
    entry = {"jog_xy": [jx, jy], "expected_xy": [round(px, 2), round(py, 2)],
             "diff_mm": round(math.hypot(dx, dy), 2),
             "along_row_mm": round(dx * u[0] + dy * u[1], 2),
             "across_row_mm": round(-dx * u[1] + dy * u[0], 2)}
    data.setdefault("checks", {})[str(pos)] = entry
    return entry


def reuse_layout(old: dict, pos: int, jog_xy: Sequence[float],
                 date: Optional[str] = None) -> Tuple[dict, dict]:
    """Reuse (12/01): the guide stayed taped on the table since an earlier
    session. One jog over box `pos` must match the old row within REUSE_TOLERANCE_MM; then
    the old tile 1 / tile 17 are used again with today's date. The webcam points are
    cleared (the webcam is placed again every session). Returns (new layout, check entry)."""
    validate(old)
    want = date or today()
    if old["date"] == want:
        raise SessionError("the session file is already from today (%s); nothing to reuse. "
                           "Use check instead" % want)
    new = {"_comment": "Hand row of ONE session. Written by tools/session_setup.py; "
                       "do not edit by hand.",
           "date": want, "tile1_xy": list(_xy(old["tile1_xy"], "tile1_xy")),
           "tile17_xy": list(_xy(old["tile17_xy"], "tile17_xy")),
           "taught_at": old.get("taught_at"), "reused_from": old["date"],
           "reused_at": time.strftime("%H:%M:%S"), "checks": {}, "webcam": None}
    entry = add_check(new, pos, jog_xy)
    if entry["diff_mm"] > REUSE_TOLERANCE_MM:
        raise SessionError("box %d is %.1f mm from the %s row (allowed %.1f mm): the guide "
                           "moved. Teach tile 1 and tile 17 again (tools/session_setup.py "
                           "teach)" % (pos, entry["diff_mm"], old["date"], REUSE_TOLERANCE_MM))
    return new, entry


def c_decision(data: dict) -> str:
    """Rule 1C (11/30) from the checks at positions 5, 9, 13."""
    checks = data.get("checks") or {}
    missing = [p for p in CHECK_POSITIONS if str(p) not in checks]
    if missing:
        return "not decided: no jog check at position(s) %s yet" % ", ".join(map(str, missing))
    worst = max(checks[str(p)]["diff_mm"] for p in CHECK_POSITIONS)
    if worst <= C_STAYS_MM:
        return "max difference %.1f mm <= %.0f mm: C (TM-camera localization) stays after " \
               "Minimum" % (worst, C_STAYS_MM)
    if worst > C_MOVES_MM:
        return "max difference %.1f mm > %.0f mm: C moves before the 12/18 code freeze" \
               % (worst, C_MOVES_MM)
    return "max difference %.1f mm is between %.0f and %.0f mm: the team decides" \
           % (worst, C_STAYS_MM, C_MOVES_MM)


# ---- config overlay -------------------------------------------------------------
def _set(d: dict, key: str, value) -> None:
    node = d
    parts = key.split(".")
    for p in parts[:-1]:
        node = node.setdefault(p, {})
    node[parts[-1]] = value


# text values the programs set at the robot (not tools/pick_test.py set): key -> allowed values.
# layout.source: "camera" = guide-free main mode, "coordinates" = guide A backup; only
# tools/row_cam.py mode writes it (and logs the switch).
CHOICE_KEYS = {"layout.source": ("camera", "coordinates")}


def check_lab_value(key: str, value):
    """Type check of one LAB_KEYS value; returns it as float / list of floats / bool."""
    if key in CHOICE_KEYS:
        if value not in CHOICE_KEYS[key]:
            raise ConfigError("%s must be one of %s, got %r" % (key, CHOICE_KEYS[key], value))
        return value
    if key not in LAB_KEYS:
        raise ConfigError("%s cannot be set at the robot; allowed: %s"
                          % (key, ", ".join(sorted(LAB_KEYS))))
    n = LAB_KEYS[key]
    if n == 0:                                       # switch
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)) and value in (0, 1):
            return bool(value)
        raise ConfigError("%s is a switch: give 0 (false) or 1 (true), got %r" % (key, value))
    vals = value if isinstance(value, list) else [value]
    if len(vals) != n or not all(isinstance(v, (int, float)) and not isinstance(v, bool)
                                 and math.isfinite(v) for v in vals):
        raise ConfigError("%s needs %d number(s), got %r" % (key, n, value))
    vals = [float(v) for v in vals]
    if key in INT_KEYS:
        if not vals[0].is_integer():
            raise ConfigError("%s must be a whole number, got %r" % (key, value))
        return int(vals[0])
    return vals if n > 1 else vals[0]


def load_lab_values(path: str = LAB_VALUES_PATH) -> Dict[str, object]:
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as fp:
        data = json.load(fp)
    values = data.get("values", {})
    return {k: check_lab_value(k, v) for k, v in values.items()}


def merged_config(base: Config, session: Optional[dict] = None,
                  lab_values: Optional[Dict[str, object]] = None) -> Config:
    """base <- lab values <- session layout (tile 1 / tile 17)."""
    d = copy.deepcopy(base._data)
    sources = [base.source]
    for key, value in (lab_values or {}).items():
        _set(d, key, check_lab_value(key, value))
    if lab_values:
        sources.append("lab_values")
    if session is not None:
        _set(d, "layout.tile1_xy", list(_xy(session["tile1_xy"], "tile1_xy")))
        _set(d, "layout.tile17_xy", list(_xy(session["tile17_xy"], "tile17_xy")))
        sources.append("session %s" % session["date"])
    return Config(d, " + ".join(sources))
