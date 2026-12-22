"""Robot actions built from Arm motions: pick-and-tilt discard, push, nod, reveal.

Hand row: 17 fixed positions 1..17 on a straight line from layout.tile1_xy to
layout.tile17_xy (pitch = distance / 16). A position can be shifted along the
row by the webcam's left-right offset; an offset above push.max_offset_mm
stops with CheckNeeded before anything moves.
layout.touching (set 12/08): the 17 tiles stand touching (pitch = tile
width). A single tile cannot shift along the row, and the webcam cannot measure it
(its offsets are about 0, 12/08 test), so offsets are only checked against
push.max_offset_mm (a large one still means CHECK) and not added to the target;
the pitch must equal the tile width within TOUCH_TOL_MM, and the fingers cannot go
into gaps (pick.grip_axis "faces" only).

Discard in wait mode "arrive" (12/11: no stop-and-go; `_pick_blended`):
  open -> PTP above the tile at safe_z -> Line down to grip_z (last pick.near_mm slow) ->
  close -> Line up (slow until lift_z) -> one Line to above the release spot at carry_z that
  tilts on the way -> Line down to release_z -> open -> Line up -> PTP photo pose. The corners
  are blended with robot.blend_mm; stops only at grip, release and photo pose. Blend check
  (`_blend_problems`): a corner may cut up to its radius in any direction; the held tile and
  the fingers must still clear the highest obstacle by pick.carry_margin_mm.
  Grip shift (12/11): with exactly one free side, the grip moves
  pick.free_side_shift_mm toward it (the tile beside the other side is not touched).

Discard in the fallback wait modes, robot.discard_mode "pick" (the robot carries only
its own discard):
  0. open the gripper                         (at the photo pose)
  1. PTP above the tile at safe_z             (grip orientation [rx, ry, pick.grip_rz])
     Line down to hover_z                     (fingertips above the tile tops)
     Line down to grip_z                      (grip_z = table_z + pick.grip_height_mm)
  2. close the gripper
  3. Line up to lift_z                        (the hanging tile clears the tile tops)
     Line up to carry_z                       (checked: above the walls + hanging tile)
     Line sideways at carry_z to above the release spot
     Line that only tilts into pick.release_orientation (in the air)
     Line down to release_z                   (checked: tilted tile above the table)
  4. open the gripper                         (the tile falls face-up)
  5. Line up to safe_z, PTP to the photo pose
  Release spots (pick.release_spots_xy) are in the robot's own zone of the
  center area. The TM camera (photo pose) says which spots are free;
  `release_spot()` takes the first free one, none free -> CheckNeeded.

Push (chow / pong, reveal, and discard_mode "push"), per tile:
  PTP to the approach point at safe_z  -> Line down to push_z -> Line through the
  tile -> Line back -> Line up to hover_z; sideways between tiles at hover_z;
  then Line up to safe_z and PTP to the photo pose. Gripper closed.
  Wait mode "arrive" (12/15): one motion per arrival check, no blends, the photo pose its own group
  (`_push_grouped`).

Gripper body rule (11/30): while the fingers hold a standing tile, the
gripper body (grip height + finger length above the table) stays at least
pick.body_clearance_mm above the tile tops, so it cannot touch the neighbours.
Release spots must lie inside the robot's own zone (layout.center_zones +
layout.zone_seats).

`Actions(arm, cfg, need_push=False)` loads only the pick part (tools/pick_test.py):
no push / nod values needed, push() and nod() refuse.

Every action ends at the photo pose. Each group of motions is one
`arm.sequence()`: every point is checked before the first motion is sent
(the gripper is switched between sequences, set_io is not queued).
Near the table the arm only moves vertically, or along the push direction;
sideways moves and tilts happen at carry_z or higher. Nothing moves on import.
"""
from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from common.config import Config, ConfigError
from .arm import Arm, SafetyError, convex_polygon, inside_polygon
from .feedback import rot_zyx as _rot_zyx

DISCARD_MODES = ("pick", "push")
GRIP_AXES = ("sides", "faces")

COMMON_KEYS = [
    "robot.photo_pose", "robot.tool_rx_ry", "robot.finger_width_mm", "robot.table_z",
    "robot.row_reach_mm",
    "robot.push_speed_mm_s", "robot.near_speed_mm_s", "robot.blend_mm",
    "robot.ptp_blend_pct", "robot.discard_mode",
    "layout.tile1_xy", "layout.tile17_xy", "layout.n_positions", "layout.touching",
    "tiles.width_mm", "tiles.height_mm", "tiles.thickness_mm",
    "push.max_offset_mm",
]
PUSH_KEYS = [
    "robot.push_rz", "push.direction_deg", "push.height_mm", "push.approach_mm",
    "push.through_mm", "push.hover_clearance_mm", "push.low_path",
    "push.reveal_level", "push.reveal_levels",
    "robot.finger_thickness_mm", "robot.finger_length_mm", "pick.grip_rz",
    "pick.body_clearance_mm",
]
PUSH_TURN_TOL_DEG = 10.0     # robot.push_rz must be pick.grip_rz or grip_rz +- 90
NOD_KEYS = ["nod.dz_mm", "nod.count"]
PICK_KEYS = [
    "robot.gripper_max_open_mm", "robot.finger_length_mm",
    "pick.grip_axis", "pick.grip_rz", "pick.grip_height_mm", "pick.clearance_mm",
    "pick.body_clearance_mm",
    "pick.carry_z", "pick.carry_margin_mm", "pick.wall_layers", "pick.release_orientation",
    "pick.min_tilt_margin_deg", "pick.t_tilt_s", "pick.release_spots_xy", "pick.release_z",
    "pick.tilt_flip", "pick.free_side_shift_mm", "pick.near_mm", "pick.release_vertical_mm",
    "layout.center_zones", "layout.zone_seats",
]
SEG_FRAC = 0.45              # a blend radius is at most this part of each Line beside it
PUSH_GAP_MM = 5.0            # blended push corners stay this far from the standing faces
FINGER_ACROSS_MM = 9.0       # finger thickness in the closing direction (lab 12/02)
MAX_PTP_BLEND_PCT = 50
ROBOT_SEAT = "robot"
MAX_REVEAL_SPEED = 80             # mm/s, the highest level allowed (12/16)
TOUCH_TOL_MM = 1.0           # touching row: |pitch - tile width| allowed (12/07: 24.71 vs 24.7;
                             # camera seams 12/08: single widths 24.48..24.94)


def up_far(pose):
    """A point far above `pose`: the PTP after an upward Line does not limit its radius."""
    return [pose[0], pose[1], pose[2] + 1000.0]


class CheckNeeded(Exception):
    """The action cannot run safely as planned. Nothing was sent; show CHECK to the teammate."""


def tool_tilt_deg(rx: float, ry: float) -> float:
    """Angle between the tool axis and straight down, for a tool that points down at RX 180.

    The Z component of the tool axis is cos(RX) * cos(RY) for both X-Y-Z
    rotation orders, so the result does not depend on the Euler convention.
    """
    c = -math.cos(math.radians(rx)) * math.cos(math.radians(ry))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def tip_angle_deg(thickness: float, height: float) -> float:
    """A standing tile tilted past atan(t / H) falls over by itself."""
    return math.degrees(math.atan2(thickness, height))


# ---- tilt direction (pick.tilt_flip) ------------------------------------------------
# TM pose orientation: R = Rz(RZ) Ry(RY) Rx(RX) (TM Expression Editor manual p.150,
# as in reference/hw3 geometry.py). Column 3 of R is the tool axis (flange -> fingertips).
def _euler_zyx(m: List[List[float]]) -> List[float]:
    ry = math.atan2(-m[2][0], math.hypot(m[0][0], m[1][0]))
    rx = math.atan2(m[2][1], m[2][2])
    rz = math.atan2(m[1][0], m[0][0])
    return [round(math.degrees(v), 2) for v in (rx, ry, rz)]


def _axis_rot(k: Sequence[float], ang: float) -> List[List[float]]:
    """Rotation by `ang` rad about the unit axis k (Rodrigues)."""
    x, y, z = k
    c, s, v = math.cos(ang), math.sin(ang), 1.0 - math.cos(ang)
    return [[c + x * x * v, x * y * v - z * s, x * z * v + y * s],
            [y * x * v + z * s, c + y * y * v, y * z * v - x * s],
            [z * x * v - y * s, z * y * v + x * s, c + z * z * v]]


def _matmul(p, q):
    return [[sum(p[i][k] * q[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def tile_lean_deg(rx: float, ry: float, rz: float) -> Optional[float]:
    """Direction (deg, robot frame XY) in which the top of the held tile leans at this
    orientation: the opposite of the tool axis' horizontal part. It need not fall this way:
    in the 11/26 video the tile landed on its bottom end and fell back onto its back.
    None when the tool points straight down."""
    m = _rot_zyx(rx, ry, rz)
    hx, hy = -m[0][2], -m[1][2]
    if math.hypot(hx, hy) < 1e-9:
        return None
    return math.degrees(math.atan2(hy, hx)) % 360.0


def flip_tilt(rx: float, ry: float, rz: float) -> List[float]:
    """The same tilt angle the other way: the tool axis is mirrored through the vertical
    about the horizontal axis it was tilted around. The tile keeps its turn about the
    vertical, so it falls onto its other side. With RX = 180 this is RY -> -RY."""
    m = _rot_zyx(rx, ry, rz)
    zt = (m[0][2], m[1][2], m[2][2])
    kx, ky = zt[1], -zt[0]                    # down x tool axis, down = (0, 0, -1)
    n = math.hypot(kx, ky)
    if n < 1e-9:
        raise ConfigError("pick.tilt_flip: the release orientation does not tilt the tool")
    theta = math.acos(max(-1.0, min(1.0, -zt[2])))
    return _euler_zyx(_matmul(_axis_rot((kx / n, ky / n, 0.0), -2.0 * theta), m))


MAX_ROW_TURN_DEG = 10.0      # 12/08: measured row within +-10 deg of guide A
MAX_GRIP_TURN_DEG = 20.0     # 12/01: more = the wrong one of the two face grips


def grip_turn_deg(rx: float, ry: float, grip_rz: float, release_rot: Sequence[float]) -> float:
    """How far the held tile turns about the vertical between the grip (rx, ry, grip_rz)
    and the release orientation: the tool x axis at the release with the tilt undone
    (rotation about the horizontal tilt axis) vs. at the grip, in -180..180 deg."""
    m = _rot_zyx(*release_rot)
    zt = (m[0][2], m[1][2], m[2][2])
    kx, ky = zt[1], -zt[0]
    n = math.hypot(kx, ky)
    if n > 1e-9:
        theta = math.acos(max(-1.0, min(1.0, -zt[2])))
        m = _matmul(_axis_rot((kx / n, ky / n, 0.0), -theta), m)
    g = _rot_zyx(rx, ry, grip_rz)
    turn = math.degrees(math.atan2(m[1][0], m[0][0]) - math.atan2(g[1][0], g[0][0]))
    return (turn + 180.0) % 360.0 - 180.0


def grip_turn_problem(rx: float, ry: float, grip_rz: float,
                      release_rot: Sequence[float]) -> Optional[str]:
    """None if the grip RZ fits the release RZ; otherwise the message with the RZ to use.

    The fingers close on the tile faces at two RZ values 180 deg apart. Only the one near
    the release RZ is right (TM camera toward 上家, as tested on 11/26); the other turns
    the tile about 180 deg during the tilt Line, and it lands face-down."""
    turn = grip_turn_deg(rx, ry, grip_rz, release_rot)
    if abs(turn) <= MAX_GRIP_TURN_DEG:
        return None
    use = (grip_rz + turn + 180.0) % 360.0 - 180.0
    return ("pick.grip_rz %.1f turns the tile %.1f deg about the vertical between grip and "
            "release (allowed %.0f): it would land face-down. The fingers are on the faces "
            "the wrong way round: turn the gripper 180 deg and read RZ again; RZ to use about "
            "%.1f (= grip_rz + turn)" % (grip_rz, turn, MAX_GRIP_TURN_DEG, use))


FACE_OFFSET_CUTOFF = "2026-12-15"   # accuracy tests from this date on measure real points


def face_offset_conflict(cfg: Config, offset: float) -> Optional[str]:
    """Why pick.face_offset_mm must be 0 now, or None (12/14: the 2 mm face offset and
    the accuracy-test correction must never stack). A passed accuracy test of 12/15 or later
    already moves the camera points to where the tiles really are, also toward the faces."""
    if offset == 0.0:
        return None
    if not math.isfinite(offset) or abs(offset) > 5.0:
        return "pick.face_offset_mm %r: must be between -5 and 5 mm" % offset
    if not cfg.has("vision.top.accuracy_file"):
        return None
    import json
    import os
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = cfg.get("vision.top.accuracy_file", str)
    path = path if os.path.isabs(path) else os.path.join(root, path)
    try:
        with open(path, encoding="utf-8") as fp:
            acc = json.load(fp)
    except (OSError, ValueError):
        return None
    if (acc.get("passed") and not acc.get("dry_run")
            and str(acc.get("date", "")) >= FACE_OFFSET_CUTOFF):
        return ("pick.face_offset_mm is %.1f, but the accuracy test of %s (%s) already corrects "
                "the camera points: the two would stack. Use config/mahjongmate.json "
                "(face_offset_mm 0), not mahjongmate_face2.json."
                % (offset, acc.get("date"), acc.get("calib_id")))
    return None


def robot_zone(cfg: Config) -> List[Tuple[float, float]]:
    """Polygon of the zone that layout.zone_seats gives to the robot."""
    zones = cfg.get("layout.center_zones", dict)
    seats = cfg.get("layout.zone_seats", dict)
    names = [z for z, seat in seats.items() if seat == ROBOT_SEAT]
    if len(names) != 1 or names[0] not in zones:
        raise ConfigError("layout.zone_seats must give exactly one zone of layout.center_zones "
                          "to \"robot\", got %r" % (seats,))
    return convex_polygon(zones[names[0]], "layout.center_zones.%s" % names[0])


ROW_KEYS = ["layout.tile1_xy", "layout.tile17_xy"]


def row_reach_problems(points, reach) -> List[str]:
    """Hand-row positions closer to the base than robot.row_reach_mm[0] or farther than [1]
    (box 17 at 282 mm could not reach the grip height, 12/07)."""
    lo, hi = reach
    if not 0 <= lo < hi:
        return ["robot.row_reach_mm must be [min, max] with 0 <= min < max, got %r" % (reach,)]
    out = []
    for k, (x, y) in enumerate(points, 1):
        r = math.hypot(x, y)
        if not lo <= r <= hi:
            out.append("position %d (%.1f, %.1f) is %.1f mm from the base, outside "
                       "robot.row_reach_mm %.0f..%.0f (%s)"
                       % (k, x, y, r, lo, hi, "too close: the arm stops above the grip height"
                          if r < lo else "beyond the tested reach"))
    return out


class Actions:
    fast_running = False              # True while (and after a fault in) a level 1 / 2 reveal

    def __init__(self, arm: Arm, cfg: Config, need_push: bool = True, positions=None,
                 need_nod: Optional[bool] = None):
        """`positions`: a robot.positions.TilePositions (the 17 table points). None = the
        straight row from layout.tile1_xy to layout.tile17_xy in `cfg` (old callers).
        `need_nod`: the nod values are required too (default: same as need_push); the
        push / reveal tests at the robot (tools/pick_test.py push / reveal) do not nod."""
        self.need_push = need_push
        self.need_nod = need_push if need_nod is None else need_nod
        # report every missing value at once (pick values only in pick mode)
        pick_mode = cfg.has("robot.discard_mode") and cfg.get("robot.discard_mode") == "pick"
        common = [k for k in COMMON_KEYS if positions is None or k not in ROW_KEYS]
        cfg.require(common + (PUSH_KEYS if need_push else [])
                    + (NOD_KEYS if self.need_nod else [])
                    + (PICK_KEYS if pick_mode else []))
        self.arm = arm
        self.photo_pose = cfg.get_vector("robot.photo_pose", 6)
        self.rx, self.ry = cfg.get_vector("robot.tool_rx_ry", 2)
        self.finger_w = cfg.get("robot.finger_width_mm", float)
        self.table_z = cfg.get("robot.table_z", float)
        self.slow = cfg.get("robot.push_speed_mm_s", float)
        self.near = cfg.get("robot.near_speed_mm_s", float)
        self.blend = cfg.get("robot.blend_mm", float)
        self.ptp_blend = cfg.get("robot.ptp_blend_pct", int)
        if self.near <= 0 or self.blend < 0 or not 0 <= self.ptp_blend <= MAX_PTP_BLEND_PCT:
            raise ConfigError("robot.near_speed_mm_s must be > 0, robot.blend_mm >= 0, "
                              "robot.ptp_blend_pct 0..%d" % MAX_PTP_BLEND_PCT)
        # 12/16: a row measured by the TM camera names the slots where a tile stands and
        # how far neighbours may be from one tile width (vision/row_locate.pair_tolerance)
        self.standing = getattr(positions, "standing", None)
        self.pair_tol = getattr(positions, "pair_tol", None) or TOUCH_TOL_MM
        self.measured = bool(getattr(positions, "measured", False))
        self.mode = cfg.get("robot.discard_mode", str)
        self.n_pos = cfg.get("layout.n_positions", int)
        self.touching = cfg.get("layout.touching", bool)
        self.reach = cfg.get_vector("robot.row_reach_mm", 2)
        if positions is None:
            self.p1 = cfg.get_vector("layout.tile1_xy", 2)
            self.p17 = cfg.get_vector("layout.tile17_xy", 2)
            self.positions_source = "config layout.tile1_xy / tile17_xy"
            self.row_xy = None
        else:
            self.row_xy = [tuple(p) for p in positions.xy()]
            if len(self.row_xy) != self.n_pos:
                raise ConfigError("positions source %s gives %d points, layout.n_positions is %d"
                                  % (positions.source, len(self.row_xy), self.n_pos))
            self.p1, self.p17 = list(self.row_xy[0]), list(self.row_xy[-1])
            self.positions_source = positions.source
        self.tile_w = cfg.get("tiles.width_mm", float)
        self.tile_h = cfg.get("tiles.height_mm", float)
        self.tile_t = cfg.get("tiles.thickness_mm", float)
        self.max_offset = cfg.get("push.max_offset_mm", float)
        if self.need_nod:
            self.nod_dz = cfg.get("nod.dz_mm", float)
            self.nod_count = cfg.get("nod.count", int)
        if need_push:
            # true = between tiles the fingertip stays at the push height on the approach
            # line; false = up to hover_z and down again (old path)
            self.low_path = cfg.get("push.low_path", bool)
            self.push_rz = cfg.get("robot.push_rz", float)
            self.push_deg = cfg.get("push.direction_deg", float)
            self.push_h = cfg.get("push.height_mm", float)
            self.approach = cfg.get("push.approach_mm", float)
            self.through = cfg.get("push.through_mm", float)
            self.hover_clear = cfg.get("push.hover_clearance_mm", float)
            # Reveal levels (12/16): reveal only. Level 0 = the 12/15 motion; 1, 2 = faster
            self.reveal_level = cfg.get("push.reveal_level", int)
            levels = cfg.get("push.reveal_levels", list)
            if not 0 <= self.reveal_level <= len(levels):
                raise ConfigError("push.reveal_level must be 0..%d, got %r"
                                  % (len(levels), self.reveal_level))
            self.fast = dict(levels[self.reveal_level - 1]) if self.reveal_level else None
            self.push_finger_t = cfg.get("robot.finger_thickness_mm", float)
            self.push_finger_len = cfg.get("robot.finger_length_mm", float)
            self.push_grip_rz = cfg.get("pick.grip_rz", float)
            self.push_body_clear = cfg.get("pick.body_clearance_mm", float)

        if self.mode not in DISCARD_MODES:
            raise ConfigError("robot.discard_mode must be one of %s, got %r"
                              % (DISCARD_MODES, self.mode))
        if self.n_pos < 2:
            raise ConfigError("layout.n_positions must be >= 2")
        self._row_geometry(self.row_xy is None)
        if need_push:
            self.push_z = self.table_z + self.push_h
            self.hover_z = self.table_z + self.tile_h + self.hover_clear

        self.pick_cfg = self.mode == "pick"
        if not need_push and not self.pick_cfg:
            raise ConfigError("need_push=False only works with robot.discard_mode \"pick\"")
        if self.pick_cfg:
            cfg.require(PICK_KEYS)
            self._load_pick(cfg)
        # pick.grip_rz, robot.push_rz and push.direction_deg were set for the
        # guide-A row; for a row measured by the TM camera they turn with the measured row
        self._rot0 = {k: getattr(self, k, None)
                      for k in ("grip_rz", "push_rz", "push_deg", "push_grip_rz")}
        if cfg.has("layout.method_b_tile1_xy") and cfg.has("layout.method_b_tile17_xy"):
            a = cfg.get_vector("layout.method_b_tile1_xy", 2)
            b = cfg.get_vector("layout.method_b_tile17_xy", 2)
            self.nominal_row_deg = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
        else:
            self.nominal_row_deg = self.row_deg
        self._turn_with_row(bool(getattr(positions, "measured", False)))
        self._check_geometry()

    def _row_geometry(self, straight: bool) -> None:
        dx, dy = self.p17[0] - self.p1[0], self.p17[1] - self.p1[1]
        self.row_len = math.hypot(dx, dy)
        if self.row_len <= 0:
            raise ConfigError("layout.tile1_xy and layout.tile17_xy are the same point")
        self.u = (dx / self.row_len, dy / self.row_len)            # along the row, 1 -> 17
        if straight:
            self.pitch = self.row_len / (self.n_pos - 1)
            self.row_xy = [(self.p1[0] + k * self.pitch * self.u[0],
                            self.p1[1] + k * self.pitch * self.u[1]) for k in range(self.n_pos)]
        else:            # measured points: the checks use the smallest neighbour distance
            self.pitch = min(math.dist(a, b) for a, b in zip(self.row_xy, self.row_xy[1:]))
            if self.standing is not None:      # only tiles that stand side by side
                self.pitch = min([math.dist(self.row_xy[k - 1], self.row_xy[k])
                                  for k in self.standing if k + 1 in self.standing]
                                 or [self.tile_w])
        self.row_deg = math.degrees(math.atan2(dy, dx))

    def _turn_with_row(self, measured: bool) -> None:
        """Turn the grip / push orientation and the push direction by the measured row angle
        minus the guide-A row angle (0 for coordinates). |turn| > MAX_ROW_TURN_DEG stops."""
        turn = ((self.row_deg - self.nominal_row_deg + 180.0) % 360.0 - 180.0) if measured else 0.0
        if abs(turn) > MAX_ROW_TURN_DEG:
            raise ConfigError("the measured row is turned %.1f deg from the guide-A row (max "
                              "%.0f): place the row straighter" % (turn, MAX_ROW_TURN_DEG))
        self.row_turn_deg = turn
        for k, v in self._rot0.items():
            if v is not None:
                setattr(self, k, v + turn)
        if self.need_push:
            self.p = (math.cos(math.radians(self.push_deg)),
                      math.sin(math.radians(self.push_deg)))

    def set_positions(self, positions) -> None:
        """New 17 table points (a re-locate before a pick or push). Every check
        runs again before anything moves; a failed check raises and nothing is changed."""
        old = {k: getattr(self, k) for k in ("standing", "pair_tol", "measured", "row_xy",
                                             "p1", "p17", "positions_source",
                                             "row_len", "u", "pitch", "row_deg",
                                             "row_turn_deg", "grip_rz", "push_rz", "push_deg",
                                             "push_grip_rz", "p") if hasattr(self, k)}
        try:
            xy = [tuple(p) for p in positions.xy()]
            if len(xy) != self.n_pos:
                raise ConfigError("positions source %s gives %d points, need %d"
                                  % (positions.source, len(xy), self.n_pos))
            self.row_xy = xy
            self.p1, self.p17 = list(xy[0]), list(xy[-1])
            self.positions_source = positions.source
            self.standing = getattr(positions, "standing", None)
            self.pair_tol = getattr(positions, "pair_tol", None) or TOUCH_TOL_MM
            self.measured = bool(getattr(positions, "measured", False))
            self._row_geometry(False)
            self._turn_with_row(bool(getattr(positions, "measured", False)))
            self._check_geometry()
        except Exception:
            for k, v in old.items():
                setattr(self, k, v)
            raise

    def _load_pick(self, cfg: Config):
        self.open_mm = cfg.get("robot.gripper_max_open_mm", float)
        self.finger_len = cfg.get("robot.finger_length_mm", float)
        self.body_clear = cfg.get("pick.body_clearance_mm", float)
        self.grip_axis = cfg.get("pick.grip_axis", str)
        # finger thickness matters only when the fingers go into the gaps beside the tile
        self.finger_t = (cfg.get("robot.finger_thickness_mm", float)
                         if self.grip_axis == "sides" else None)
        self.grip_rz = cfg.get("pick.grip_rz", float)
        self.grip_h = cfg.get("pick.grip_height_mm", float)
        self.clearance = cfg.get("pick.clearance_mm", float)
        self.carry_z = cfg.get("pick.carry_z", float)
        self.carry_margin = cfg.get("pick.carry_margin_mm", float)
        self.wall_layers = cfg.get("pick.wall_layers", int)
        self.release_rot_cfg = cfg.get_vector("pick.release_orientation", 3)
        self.tilt_flip = cfg.get("pick.tilt_flip", bool)
        self.release_rot = (flip_tilt(*self.release_rot_cfg) if self.tilt_flip
                            else list(self.release_rot_cfg))
        self.tilt_margin = cfg.get("pick.min_tilt_margin_deg", float)
        self.t_tilt = cfg.get("pick.t_tilt_s", float)
        spots = cfg.get("pick.release_spots_xy", list)
        if not spots or not all(isinstance(s, list) and len(s) == 2 for s in spots):
            raise ConfigError("pick.release_spots_xy must be a list of [x, y], got %r" % (spots,))
        self.spots = [(float(s[0]), float(s[1])) for s in spots]
        self.release_z = cfg.get("pick.release_z", float)
        self.shift_mm = cfg.get("pick.free_side_shift_mm", float)
        # teammates 12/14: grip shifted toward the tile faces (12/15: required key, 0 = off)
        self.face_offset_mm = cfg.get("pick.face_offset_mm", float)
        conflict = face_offset_conflict(cfg, self.face_offset_mm)
        if conflict:
            raise ConfigError(conflict)
        self.near_mm = cfg.get("pick.near_mm", float)
        self.release_vertical = cfg.get("pick.release_vertical_mm", float)
        self.zone = robot_zone(cfg)
        self.grip_z = self.table_z + self.grip_h
        self.lift_z = self.table_z + self.tile_h + self.clearance + self.grip_h
        self.tilt = tool_tilt_deg(self.release_rot[0], self.release_rot[1])

    # ---- derived heights (pick) -------------------------------------------------
    def hang_reach(self) -> float:
        """Largest distance from the TCP to any point of the held tile (any tilt, and gripped
        off its centre by the free-side shift)."""
        up_down = max(self.grip_h, self.tile_h - self.grip_h)
        return math.sqrt(up_down ** 2 + (self.tile_w / 2 + self.shift_mm) ** 2
                         + (self.tile_t / 2) ** 2)

    def finger_reach(self) -> float:
        """Largest distance from the TCP to any point of the open fingertips (any tilt)."""
        return math.hypot(self.open_mm / 2 + FINGER_ACROSS_MM, self.finger_w / 2)

    def obstacle_top(self) -> float:
        """Highest thing the carried tile passes over: the walls or a standing tile."""
        return self.table_z + max(self.wall_layers * self.tile_t, self.tile_h)

    def release_drop(self) -> float:
        """How far the tilted tile reaches below the TCP (conservative)."""
        th = math.radians(self.tilt)
        half = max(self.tile_w, self.tile_t) / 2
        return self.grip_h * math.cos(th) + half * math.sin(th)

    def release_low_point(self) -> float:
        """Lowest point of the tilted tile at release_z (conservative)."""
        return self.release_z - self.release_drop()

    def min_release_z(self) -> float:
        """Lowest release_z the check accepts (the "safety table")."""
        return self.table_z + self.release_drop()

    def min_carry_z(self) -> float:
        return self.obstacle_top() + self.carry_margin + self.hang_reach()

    def tilt_info(self) -> Dict[str, object]:
        """How the tile is tilted at the release (for the dry-run printout and the JSON):
        lean_deg = direction its top leans, side = that direction seen from the
        hand row, turn_deg = how far the tile turns about the vertical from grip to release."""
        lean = tile_lean_deg(*self.release_rot)
        sx, sy = self.spots[0]
        vx, vy = sx - self.p1[0], sy - self.p1[1]
        along = vx * self.u[0] + vy * self.u[1]
        nx, ny = vx - along * self.u[0], vy - along * self.u[1]   # row -> center area
        side = None
        if lean is not None:
            d = math.cos(math.radians(lean)) * nx + math.sin(math.radians(lean)) * ny
            side = ("away from the hand row (toward the center area)" if d > 0
                    else "toward the hand row")
        turn = grip_turn_deg(self.rx, self.ry, self.grip_rz, self.release_rot)
        return dict(tilt_flip=self.tilt_flip, release_orientation=list(self.release_rot),
                    lean_deg=None if lean is None else round(lean, 1), side=side,
                    turn_deg=round(turn, 1))

    def tilt_text(self) -> str:
        t = self.tilt_info()
        return ("tilt %.1f deg, pick.tilt_flip %s: release RX RY RZ %s; the tile top leans "
                "toward %s deg = %s; the tile turns %.1f deg about the vertical "
                "between grip and release"
                % (self.tilt, "true" if t["tilt_flip"] else "false",
                   " ".join("%.2f" % v for v in t["release_orientation"]),
                   t["lean_deg"], t["side"], t["turn_deg"]))

    def body_gap(self) -> float:
        """Gripper body height above the tile tops while gripping (needs >= body_clearance)."""
        return self.grip_h + self.finger_len - self.tile_h

    # ---- geometry checks (stop before anything moves) ---------------------------
    def _check_geometry(self):
        problems = []
        if self.touching:
            if abs(self.pitch - self.tile_w) > self.pair_tol:
                problems.append("layout.touching: row pitch %.2f (smallest neighbour distance) "
                                "must equal the tile width %.2f within %.1f mm"
                                % (self.pitch, self.tile_w, self.pair_tol))
            if self.max_offset < 0:
                problems.append("push.max_offset_mm must be >= 0")
        else:
            if self.pitch < self.tile_w:
                problems.append("row pitch %.1f (tile 1 to tile 17 / 16) is smaller than the "
                                "tile width %.1f" % (self.pitch, self.tile_w))
            half_gap = (self.pitch - self.tile_w) / 2
            if not 0 <= self.max_offset < half_gap:
                problems.append("push.max_offset_mm %.1f must be >= 0 and below half the gap "
                                "between tiles (%.1f)" % (self.max_offset, half_gap))
        problems += row_reach_problems(self.row_xy, self.reach)
        if self.slow <= 0:
            problems.append("robot.push_speed_mm_s must be > 0")
        if self.need_push:
            problems += self._push_problems()
        if self.pick_cfg:
            problems += self._pick_problems()
        if problems:
            raise ConfigError("geometry check failed:\n  " + "\n  ".join(problems))
        # every point any action can visit (at zero offset) must pass the workspace check
        for pos in range(1, self.n_pos + 1):
            if self.need_push:
                for pose in self._push_points(pos, 0.0):
                    self.arm.check_target(pose)
            if self.pick_cfg:
                for pose in self._pick_points(pos, 0.0):
                    self.arm.check_target(pose)
        if self.pick_cfg:
            for k in range(len(self.spots)):
                for pose in self._release_points(k):
                    self.arm.check_target(pose)
        self.arm.check_target(self.photo_pose)

    def push_turn_deg(self) -> float:
        """robot.push_rz - pick.grip_rz folded to 0..90 deg (the fingers are symmetric)."""
        d = abs((self.push_rz - self.push_grip_rz) % 180.0)
        return min(d, 180.0 - d)

    def push_footprint(self) -> Tuple[float, float]:
        """(along the row, along the push) size of the closed fingertips at robot.push_rz.

        At pick.grip_rz the fingers close across the row (grip "faces"): the finger width
        (robot.finger_width_mm) lies along the row, the two finger thicknesses along the
        push. Turned 90 deg (12/07) the two swap."""
        if self.push_turn_deg() <= PUSH_TURN_TOL_DEG:
            return self.finger_w, 2.0 * self.push_finger_t
        return 2.0 * self.push_finger_t, self.finger_w

    def _push_problems(self) -> List[str]:
        problems = []
        turn = self.push_turn_deg()
        if PUSH_TURN_TOL_DEG < turn < 90.0 - PUSH_TURN_TOL_DEG:
            problems.append("robot.push_rz %.2f is %.1f deg from pick.grip_rz %.2f: use grip_rz "
                            "(fingers across the row) or grip_rz +- 90 (fingers along the row)"
                            % (self.push_rz, turn, self.push_grip_rz))
        along_row, along_push = self.push_footprint()
        if along_row > self.tile_w:
            problems.append("the closed fingertips are %.1f mm wide along the row at push_rz "
                            "%.2f, wider than a tile (%.1f): the push would hit the neighbours"
                            % (along_row, self.push_rz, self.tile_w))
        if self.push_h + self.push_finger_len < self.tile_h + self.push_body_clear:
            problems.append("at push.height_mm %.1f the gripper body (finger length %.1f) is "
                            "only %.1f mm above the table, the tile tops are at %.1f + %.1f "
                            "clearance" % (self.push_h, self.push_finger_len,
                                           self.push_h + self.push_finger_len, self.tile_h,
                                           self.push_body_clear))
        angle = abs((self.push_deg - self.row_deg + 180.0) % 360.0 - 180.0)
        if abs(angle - 90.0) > 10.0:
            problems.append("push.direction_deg must be about 90 deg from the row "
                            "(now %.1f deg)" % angle)
        if not self.tile_t < self.push_h < self.tile_h:
            problems.append("push.height_mm %.1f must be above the tile thickness %.1f (the "
                            "fingertip ends over the fallen tile) and below the tile height %.1f"
                            % (self.push_h, self.tile_t, self.tile_h))
        if self.approach <= self.tile_t / 2 + along_push / 2:
            problems.append("push.approach_mm %.1f must exceed half the tile thickness plus "
                            "half the fingertip size along the push (%.1f)"
                            % (self.approach, self.tile_t / 2 + along_push / 2))
        if self.fast is not None:
            v, a = self.fast.get("push_speed_mm_s"), self.fast.get("approach_mm")
            if not (isinstance(v, (int, float)) and 0 < v <= MAX_REVEAL_SPEED):
                problems.append("push.reveal_levels: push_speed_mm_s must be in (0, %d], got %r"
                                % (MAX_REVEAL_SPEED, v))
            if not (isinstance(a, (int, float)) and self.push_contact_mm() <= a):
                problems.append("push.reveal_levels: approach_mm must be >= %.1f (the fingertip "
                                "passes %.0f mm behind the standing tiles), got %r"
                                % (self.push_contact_mm(), PUSH_GAP_MM, a))
        if self.through <= self.tile_t / 2:
            problems.append("push.through_mm %.1f must exceed half the tile thickness %.1f"
                            % (self.through, self.tile_t / 2))
        if self.hover_clear <= 0 or self.hover_z > self.arm.safe_z:
            problems.append("hover_z %.1f must be above the tile tops and not above safe_z %.1f"
                            % (self.hover_z, self.arm.safe_z))
        if self.need_nod:
            if self.nod_count < 1 or self.nod_dz <= 0:
                problems.append("nod.count >= 1 and nod.dz_mm > 0 needed")
            elif self.photo_pose[2] - self.nod_dz < self.arm.safe_z:
                problems.append("nod would go below safe_z")
        return problems

    def _pick_problems(self) -> List[str]:
        p = []
        limit = tip_angle_deg(self.tile_t, self.tile_h) + self.tilt_margin
        if self.tilt_margin < 0:
            p.append("pick.min_tilt_margin_deg must be >= 0")
        if self.tilt < limit:
            p.append("release tilt %.1f deg is below atan(t / H) + margin = %.1f deg: the tile "
                     "might not fall over" % (self.tilt, limit))
        if self.tilt >= 90.0:
            p.append("release tilt %.1f deg must be below 90 deg" % self.tilt)
        if self.grip_axis not in GRIP_AXES:
            p.append("pick.grip_axis must be one of %s, got %r" % (GRIP_AXES, self.grip_axis))
        elif self.touching and self.grip_axis == "sides":
            p.append("layout.touching: there are no gaps beside the tiles, pick.grip_axis "
                     "must be \"faces\"")
        turn = grip_turn_problem(self.rx, self.ry, self.grip_rz, self.release_rot)
        if turn:
            p.append(turn)
        if not 0 < self.grip_h < self.tile_h:
            p.append("pick.grip_height_mm %.1f must be between 0 and the tile height %.1f"
                     % (self.grip_h, self.tile_h))
        if self.finger_len <= 0 or self.body_clear < 0:
            p.append("robot.finger_length_mm must be > 0 and pick.body_clearance_mm >= 0")
        elif self.body_gap() < self.body_clear:
            p.append("gripper body only %.1f mm above the tile tops (need %.1f): use "
                     "pick.grip_height_mm = %.1f (tile height + %.1f - finger length %.1f)"
                     % (self.body_gap(), self.body_clear,
                        self.tile_h + self.body_clear - self.finger_len, self.body_clear,
                        self.finger_len))
        for k, (sx, sy) in enumerate(self.spots):
            if not inside_polygon(self.zone, sx, sy):
                p.append("release spot %d (%.1f, %.1f) is not inside the robot's zone"
                         % (k, sx, sy))
        if self.clearance <= 0 or self.carry_margin <= 0 or self.wall_layers < 0:
            p.append("pick.clearance_mm and pick.carry_margin_mm must be > 0, "
                     "pick.wall_layers >= 0")
        gripped = self.tile_w if self.grip_axis == "sides" else self.tile_t
        if self.open_mm <= gripped:
            p.append("gripper opening %.1f is not wider than the gripped tile side %.1f"
                     % (self.open_mm, gripped))
        if self.grip_axis == "sides":
            outer = self.open_mm / 2 + self.finger_t + self.clearance
            free = self.pitch - self.tile_w / 2
            if outer > free:
                p.append("fingers beside the tile reach %.1f mm from its centre, the neighbour "
                         "starts at %.1f mm: grip the faces or use thinner fingers"
                         % (outer, free))
        if self.t_tilt <= 0:
            p.append("pick.t_tilt_s must be > 0")
        if self.shift_mm < 0 or self.near_mm <= 0 or self.release_vertical < 0:
            p.append("pick.free_side_shift_mm and pick.release_vertical_mm must be >= 0, "
                     "pick.near_mm > 0")
        elif (self.grip_axis == "faces"
              and self.shift_mm + self.finger_w / 2 > self.tile_w / 2):
            p.append("pick.free_side_shift_mm %.1f + half the finger width %.1f is beyond half "
                     "the tile width %.2f: the finger would reach the other tile's side"
                     % (self.shift_mm, self.finger_w / 2, self.tile_w / 2))
        p += self._blend_problems()
        low = self.carry_z - self.hang_reach()
        need = self.obstacle_top() + self.carry_margin
        if low < need:
            p.append("pick.carry_z %.1f too low: the held tile reaches down to %.1f, walls / "
                     "tiles + margin need %.1f (lowest allowed carry_z %.1f)"
                     % (self.carry_z, low, need, self.min_carry_z()))
        if self.carry_z > self.arm.safe_z:
            p.append("pick.carry_z %.1f must not be above safe_z %.1f"
                     % (self.carry_z, self.arm.safe_z))
        if self.lift_z > self.carry_z:
            p.append("lift height %.1f (tile tops + clearance + grip height) is above "
                     "pick.carry_z %.1f" % (self.lift_z, self.carry_z))
        if not self.release_z < self.carry_z:
            p.append("pick.release_z %.1f must be below pick.carry_z %.1f"
                     % (self.release_z, self.carry_z))
        if self.release_low_point() < self.table_z:
            p.append("pick.release_z %.1f too low: the tilted tile would reach %.1f, below "
                     "table_z %.1f (lowest allowed release_z %.1f)"
                     % (self.release_z, self.release_low_point(), self.table_z,
                        self.min_release_z()))
        return p

    # ---- blended corners (12/11) --------------------------------------------------
    def max_blend_mm(self) -> float:
        """Largest corner radius at carry_z: a corner may cut up to its radius in any
        direction, so `radius` lower too, and the held tile / the open fingers must still
        clear the highest obstacle by carry_margin."""
        reach = max(self.hang_reach(), self.finger_reach())
        return self.carry_z - (self.obstacle_top() + self.carry_margin + reach)

    def _blend_problems(self) -> List[str]:
        out = []
        if self.blend > self.max_blend_mm() + 1e-9:
            out.append("robot.blend_mm %.1f is too large: the carried tile could come lower than "
                       "the walls / tiles + %.0f mm (largest allowed %.1f)"
                       % (self.blend, self.carry_margin, self.max_blend_mm()))
        # the blend %% of a PTP has no mm value in the manual: assumed at most that part of the
        # vertical Line after it, sideways and down
        low = self.arm.safe_z - self.ptp_blend / 100.0 * (self.arm.safe_z - self.grip_z)
        if low - self.finger_reach() < self.obstacle_top() + self.carry_margin:
            out.append("robot.ptp_blend_pct %d is too large: the fingers could come down before "
                       "they are above the tile" % self.ptp_blend)
        return out

    def _radius(self, a, via, b, limit: Optional[float] = None) -> float:
        """Blend radius at `via` between the Lines a -> via -> b (poses)."""
        r = min(self.blend, SEG_FRAC * math.dist(a[:3], via[:3]),
                SEG_FRAC * math.dist(via[:3], b[:3]))
        if limit is not None:
            r = min(r, limit)
        return max(0.0, math.floor(r))

    # ---- table points -----------------------------------------------------------
    def check_offset(self, offset: float) -> None:
        """Not for a row measured by the TM camera (12/16): every action has just been
        located again, the webcam offset only says the tile left its old place."""
        if self.measured and math.isfinite(offset):
            return
        if not math.isfinite(offset) or abs(offset) > self.max_offset:
            raise CheckNeeded("webcam offset %.1f mm is larger than push.max_offset_mm %.1f: "
                              "put the tile back on its mark" % (offset, self.max_offset))

    def centre_xy(self, pos: int, offset: float = 0.0) -> Tuple[float, float]:
        """Tile centre at position 1..n_positions, shifted by `offset` mm along the row
        (touching row: checked, not applied)."""
        if isinstance(pos, bool) or not isinstance(pos, int) or not 1 <= pos <= self.n_pos:
            raise ValueError("position must be 1..%d, got %r" % (self.n_pos, pos))
        self.check_offset(offset)
        if self.touching:
            offset = 0.0
        x, y = self.row_xy[pos - 1]
        return x + offset * self.u[0], y + offset * self.u[1]

    def _push_pose(self, x, y, z) -> List[float]:
        return [x, y, z, self.rx, self.ry, self.push_rz]

    def _push_points(self, pos: int, offset: float, approach: Optional[float] = None):
        cx, cy = self.centre_xy(pos, offset)
        back = self.approach if approach is None else approach
        ax, ay = cx - back * self.p[0], cy - back * self.p[1]
        tx, ty = cx + self.through * self.p[0], cy + self.through * self.p[1]
        return [self._push_pose(ax, ay, self.arm.safe_z), self._push_pose(ax, ay, self.hover_z),
                self._push_pose(ax, ay, self.push_z), self._push_pose(tx, ty, self.push_z)]

    def grip_shift(self, pos: int, standing: Optional[Sequence[int]],
                   beyond_17: bool = False) -> float:
        """Grip shift along the row (+ = toward position 17), 12/11: exactly one side
        free -> pick.free_side_shift_mm toward it; otherwise 0. `standing` = positions where
        a tile stands now (None = not known: no shift). `beyond_17`: a flat tile of the meld
        area touches tile 17 (it counts as a neighbour)."""
        if standing is None or self.grip_axis != "faces":
            return 0.0
        st = set(standing)
        low = pos - 1 >= 1 and pos - 1 in st
        high = (pos + 1 in st) if pos < self.n_pos else bool(beyond_17)
        if low == high:
            return 0.0
        return self.shift_mm if low else -self.shift_mm

    def _pick_points(self, pos: int, offset: float, shift: float = 0.0):
        """safe, hover, grip, lift, carry above the tile (grip orientation); `shift` mm along
        the row (grip shift toward a free side)."""
        cx, cy = self.centre_xy(pos, offset)
        cx, cy = cx + shift * self.u[0], cy + shift * self.u[1]
        # toward the tile faces (the webcam side), n = (uy, -ux) as in tools/row_cam.py
        cx += self.face_offset_mm * self.u[1]
        cy -= self.face_offset_mm * self.u[0]
        g = lambda z: [cx, cy, z, self.rx, self.ry, self.grip_rz]
        return [g(self.arm.safe_z), g(self.hover_z_pick()), g(self.grip_z), g(self.lift_z),
                g(self.carry_z)]

    def hover_z_pick(self) -> float:
        return self.table_z + self.tile_h + self.clearance

    def _release_points(self, spot: int):
        """carry (grip orientation), tilted at carry_z, release, up at safe_z."""
        if not 0 <= spot < len(self.spots):
            raise ValueError("release spot must be 0..%d, got %r" % (len(self.spots) - 1, spot))
        sx, sy = self.spots[spot]
        rx, ry, rz = self.release_rot
        return [[sx, sy, self.carry_z, self.rx, self.ry, self.grip_rz],
                [sx, sy, self.carry_z, rx, ry, rz],
                [sx, sy, self.release_z, rx, ry, rz],
                [sx, sy, self.arm.safe_z, rx, ry, rz]]

    # ---- actions ----------------------------------------------------------------
    def go_photo(self) -> None:
        self.arm.ptp(self.photo_pose)

    def release_spot(self, free: Sequence[bool]) -> int:
        """First free release spot (the TM camera says which are free). None -> CheckNeeded."""
        if not self.pick_cfg:
            raise ValueError("release_spot() is only for discard_mode \"pick\"")
        if len(free) != len(self.spots):
            raise ValueError("need one free / taken flag per release spot (%d), got %d"
                             % (len(self.spots), len(free)))
        for k, ok in enumerate(free):
            if ok:
                return k
        raise CheckNeeded("no free release spot in the robot's zone: clear it")

    def pick_discard(self, pos: int, spot: int, offset: float = 0.0,
                     standing: Optional[Sequence[int]] = None,
                     beyond_17: bool = False) -> None:
        """Pick the standing tile at `pos`, carry it over the walls, tilt, drop it at `spot`.
        `standing`, `beyond_17`: see grip_shift()."""
        if not self.pick_cfg:
            raise ValueError("pick_discard() needs robot.discard_mode \"pick\"")
        shift = self.grip_shift(pos, standing, beyond_17)
        safe, hover, grip, lift, carry = self._pick_points(pos, offset, shift)
        carry_there, tilted, release, up = self._release_points(spot)
        for pose in (safe, hover, grip, lift, carry, carry_there, tilted, release, up):
            self.arm.check_target(pose)         # all points before the first motion
        if self.arm.wait_mode == "arrive":
            self._pick_blended(safe, grip, lift, carry, tilted, release, up)
            return
        self.arm.gripper(False)
        with self.arm.sequence():
            self.arm.ptp(safe)
            self.arm.line(hover)
            self.arm.line(grip, self.slow)
        self.arm.gripper(True)
        self.arm.holding = True                 # until the release below (attention clap)
        with self.arm.sequence():
            self.arm.line(lift, self.slow)
            self.arm.line(carry)
            self.arm.line(carry_there)
            self.arm.line(tilted, min_time_s=self.t_tilt)
            self.arm.line(release, self.slow)
        self.arm.gripper(False)
        self.arm.holding = False
        with self.arm.sequence():
            self.arm.line(up)
            self.go_photo()

    def _pick_blended(self, safe, grip, lift, carry, tilted, release, up) -> None:
        """The same points without stops (wait mode "arrive"): see the module text."""
        arm = self.arm
        near = list(grip)
        near[2] = min(grip[2] + self.near_mm, safe[2])
        arm.gripper(False)
        with arm.sequence():
            arm.ptp(safe, self.ptp_blend)
            arm.line(near, blend_mm=self._radius(safe, near, grip))
            arm.line(grip, self.near)
        arm.gripper(True)
        arm.holding = True                      # until the release below (attention clap)
        # the corner above the spot leaves the last release_vertical mm vertical
        above = max(0.0, tilted[2] - release[2] - self.release_vertical)
        with arm.sequence():
            arm.line(lift, self.near, blend_mm=self._radius(grip, lift, carry))
            arm.line(carry, blend_mm=self._radius(lift, carry, tilted))
            arm.line(tilted, min_time_s=self.t_tilt,
                     blend_mm=self._radius(carry, tilted, release, above))
            arm.line(release)
        arm.gripper(False)
        arm.holding = False
        with arm.sequence():
            arm.line(up, blend_mm=self._radius(release, up, up_far(up)))
            self.go_photo()

    def _need_push(self, what: str) -> None:
        if not self.need_push:
            raise ValueError("%s needs the push values (Actions(..., need_push=True))" % what)

    def push(self, positions: Iterable[int], offsets: Optional[Dict[int, float]] = None,
             fast: Optional[dict] = None) -> None:
        """Push over the standing tiles at `positions` (row order), then photo pose.

        Per tile: Line down to the push height at the approach point (first tile: from
        safe_z), Line through the tile (slow, the only contact), Line back to the approach
        point (normal speed: the fingertip is above the fallen tile, no contact).
        Between tiles: push.low_path true = Line sideways at the push height along the
        approach line, `approach_mm` behind the standing tiles; false = up to
        hover_z, sideways above the tile tops, down again. After the last tile: up to
        safe_z, photo pose. `fast`: a reveal level (reveal())."""
        self._need_push("push")
        offsets = offsets or {}
        order = sorted(set(positions))
        if not order:
            raise ValueError("push needs at least one position")
        pts = {q: self._push_points(q, float(offsets.get(q, 0.0)),
                                    fast and float(fast["approach_mm"])) for q in order}
        for q in order:                       # check every point before the first move
            for pose in pts[q]:
                self.arm.check_target(pose)
        self.arm.gripper(True)
        if self.arm.wait_mode == "arrive" and self.low_path:
            self._push_grouped(order, pts, fast)
            return
        with self.arm.sequence():
            for k, q in enumerate(order):
                safe, hover, low, through = pts[q]
                if k == 0:
                    self.arm.ptp(safe)
                    self.arm.line(low)
                elif self.low_path:
                    self.arm.line(low)        # sideways on the approach line, push height
                else:
                    self.arm.line(hover)      # sideways at hover_z, above the tile tops
                    self.arm.line(low)
                self.arm.line(through, self.slow)
                self.arm.line(low)            # back: no contact, normal speed
                if not self.low_path:
                    self.arm.line(hover)
            self.arm.line(pts[order[-1]][0])
            self.go_photo()

    def push_contact_mm(self) -> float:
        """Distance from the tile centre (along the push) where the slow contact part starts."""
        return self.tile_t / 2 + self.push_footprint()[1] / 2 + PUSH_GAP_MM

    def _push_grouped(self, order, pts, fast: Optional[dict] = None) -> None:
        """In arrive mode wait at each unblended waypoint, including the turnaround.

        The approach point is also the return point. A single wait for the
        final pose can therefore succeed on the way in. Standalone Arm calls
        use the same checks and fault handling, with one motion per flush.

        `fast` (reveal levels 1 / 2): the points are already nearer (approach 30 mm), the
        whole way through the tile is ONE Line at the level's speed (no stop before the
        contact); still one motion per arrival wait, no blends.
        """
        arm = self.arm
        speed = self.slow if fast is None else float(fast["push_speed_mm_s"])
        room = 0.0 if fast is not None else self.approach - self.push_contact_mm()
        for k, q in enumerate(order):
            safe, _, low, through = pts[q]
            start = [low[0] + room * self.p[0], low[1] + room * self.p[1]] + list(low[2:])
            def mark(stage, point):
                arm._note("push_waypoint", position=q, stage=stage,
                          target=[round(float(v), 3) for v in point])
            if k == 0:
                mark("approach", safe)
                arm.ptp(safe)
            mark("down" if k == 0 else "transfer", low)
            arm.line(low)
            if room > 1.0:
                mark("before_contact", start)
                arm.line(start)
            mark("through", through)
            arm.line(through, speed)
            mark("return", low)
            arm.line(low)
            if q == order[-1]:
                mark("lift", safe)
                arm.line(safe)
            arm._note("push_motion_complete", position=q)
        self.go_photo()

    def nod(self) -> None:
        """Short down-up motion at the photo pose: the robot passes."""
        self._need_push("nod")
        if not self.need_nod:
            raise ValueError("nod needs the nod values (Actions(..., need_nod=True))")
        down = list(self.photo_pose)
        down[2] -= self.nod_dz
        self.arm.check_target(down)
        if self.arm.pose is None or list(self.arm.pose) != list(self.photo_pose):
            self.go_photo()
        if self.arm.wait_mode == "arrive":
            # one Line at a time: a whole nod passes its own end pose half-way through, which
            # the arrival wait could take for the end
            for _ in range(self.nod_count):
                self.arm.line(down)
                self.arm.line(self.photo_pose)
            return
        with self.arm.sequence():
            for _ in range(self.nod_count):
                self.arm.line(down)
                self.arm.line(self.photo_pose)

    def reveal(self, positions: Sequence[int], offsets: Optional[Dict[int, float]] = None) -> None:
        """Push over the whole hand (fingertip version), at push.reveal_level.
        A level above 0 needs the arrival wait; in the fixed-wait mode the 12/15 motion runs."""
        fast = self.fast if self.arm.wait_mode == "arrive" and self.low_path else None
        self.arm._note("reveal_level", level=self.reveal_level if fast else 0, values=fast,
                       positions=sorted(set(positions)))
        self.fast_running = fast is not None
        self.push(positions, offsets, fast)
        self.fast_running = False

    def discard(self, pos: int, offset: float = 0.0,
                free_spots: Optional[Sequence[bool]] = None,
                standing: Optional[Sequence[int]] = None, beyond_17: bool = False) -> None:
        if self.mode == "pick":
            if free_spots is None:
                raise CheckNeeded("pick discard needs the TM camera's free / taken flags of "
                                  "the release spots")
            self.pick_discard(pos, self.release_spot(free_spots), offset, standing, beyond_17)
        else:
            self.push([pos], {pos: offset})

    def execute(self, command, free_spots: Optional[Sequence[bool]] = None,
                standing: Optional[Sequence[int]] = None, beyond_17: bool = False) -> None:
        """Run a mahjong.game.Command on the arm. `standing` / `beyond_17`: grip_shift().

        `free_spots`: for a pick discard, which release spots the TM camera saw empty
        in the latest image at the photo pose.
        """
        kind = command.kind
        offsets = dict(getattr(command, "offsets", {}) or {})
        if kind == "discard":
            (pos,) = command.positions
            self.discard(pos, float(offsets.get(pos, 0.0)), free_spots, standing, beyond_17)
        elif kind in ("pong", "chow", "flower"):
            self.push(command.positions, offsets)
        elif kind == "reveal":
            self.reveal(command.positions, offsets)
        elif kind == "nod":
            self.nod()
        else:
            raise ValueError("unknown command kind %r" % kind)
