"""Arm interface, FakeArm (dry run) and action sequences: push, pick-and-tilt discard, nod."""
import copy
import json
import math
import re

import pytest

from common.config import DEFAULT_PATH, Config, ConfigError
from mahjong.game import N_POSITIONS, GameState, Snapshot
from mahjong.tiles import parse_tiles, tile_index
from robot import dryrun
from robot.actions import (Actions, CheckNeeded, flip_tilt, tile_lean_deg, tip_angle_deg,
                           tool_tilt_deg)
from robot.arm import Arm, ArmTimeout, FakeArm, SafetyError

EXAMPLE = dryrun.DEFAULT_CONFIG
with open(EXAMPLE, encoding="utf-8") as fp:
    BASE = json.load(fp)


def cfg_with(**changes):
    """Example config with changes like push__height_mm=30."""
    d = copy.deepcopy(BASE)
    for key, value in changes.items():
        sec, name = key.split("__")
        d[sec][name] = value
    return Config(d, "test")


def make(**changes):
    cfg = cfg_with(**changes)
    arm = FakeArm(cfg, echo=False)
    return arm, Actions(arm, cfg)


NUM = r"(-?\d+\.\d+)"
POSE_RE = re.compile(r'^(PTP|Line)\("(CPP|CAR)",' + ", ".join([NUM] * 6) + r",(\d+),(\d+),0,false\)$")


def parse(script):
    m = POSE_RE.match(script)
    assert m, script
    return m.group(1), [float(m.group(i)) for i in range(3, 9)], int(m.group(9))


def motions(arm):
    return [parse(s) for s in arm.log if s.startswith(("PTP", "Line"))]


# ---- script format and safety ----------------------------------------------------
def test_script_format_matches_hw3():
    arm, act = make()
    arm.ptp([350, 350, 600, -135, 0, 135])
    arm.line([350, 350, 590, -135, 0, 135])
    assert arm.log == [
        'PTP("CPP",350.00, 350.00, 600.00, -135.00, 0.00, 135.00,20,200,0,false)',
        'Line("CAR",350.00, 350.00, 590.00, -135.00, 0.00, 135.00,40,200,0,false)',
    ]
    arm.gripper(True)
    assert arm.log[-1] == "set_io(1.0)"


@pytest.mark.parametrize("pose, msg", [
    ([0, 0, 600, -180, 0, 135], "outside the workspace polygon"),        # robot base
    ([700, 700, 600, -180, 0, 135], "outside the workspace polygon"),
    ([350, 350, 900, -180, 0, 135], "above max_z"),
    ([350, 350, float("nan"), -180, 0, 135], "finite"),
])
def test_unsafe_targets_are_not_sent(pose, msg):
    arm, _ = make()
    with pytest.raises(SafetyError, match=msg):
        arm.ptp(pose)
    assert arm.log == []


def test_workspace_polygon_must_be_convex_and_ordered():
    with pytest.raises(ConfigError, match="convex"):
        make(robot__workspace_xy=[[-100.26, 280.0], [730.26, 300.0], [400.26, 780.0],
                                  [430.26, 0.0]])
    with pytest.raises(ConfigError, match=">= 3"):
        make(robot__workspace_xy=[[0.0, 0.0], [1.0, 1.0]])


def test_measured_corners_are_inside_and_on_the_edge():
    arm, _ = make()
    for x, y in BASE["robot"]["workspace_xy"]:
        arm.check_target([x, y, 300, -180, 0, 135])


def test_line_below_min_z_refused():
    arm, _ = make()
    arm.ptp([350, 350, 600, -180, 0, 135])
    with pytest.raises(SafetyError, match="below min_z"):
        arm.line([350, 350, 104, -180, 0, 135])
    assert len(arm.log) == 1


def test_ptp_only_at_safe_height():
    arm, _ = make()
    with pytest.raises(SafetyError, match="below safe_z"):
        arm.ptp([350, 350, 200, -180, 0, 135])
    arm.ptp([350, 350, 300, -180, 0, 135])
    arm.line([350, 350, 200, -180, 0, 135])
    with pytest.raises(SafetyError, match="rise with Line"):
        arm.ptp([400, 400, 300, -180, 0, 135])


def test_line_needs_known_start():
    arm, _ = make()
    with pytest.raises(SafetyError, match="unknown start"):
        arm.line([350, 350, 300, -180, 0, 135])


def test_line_wait_uses_distance_and_min_time():
    arm, _ = make()
    arm.ptp([350, 350, 600, -180, 0, 135])
    t0 = arm.sim_time_s
    arm.line([350, 350, 520, -180, 0, 135])               # 80 mm at 40 mm/s
    assert arm.sim_time_s - t0 == pytest.approx(80 / 40 + 0.2 + 1.0)
    t0 = arm.sim_time_s
    arm.line([350, 350, 520, 178.49, 44.98, 132.87], min_time_s=2.0)   # rotation only
    assert arm.sim_time_s - t0 == pytest.approx(2.0 + 1.0)


def test_real_arm_refuses_dry_run_config():
    class RealishArm(Arm):
        pass
    with pytest.raises(SafetyError, match="dry_run_only"):
        RealishArm(cfg_with())


def test_shipped_config_stops_on_tbd():
    cfg = Config.load(DEFAULT_PATH)
    with pytest.raises(ConfigError, match="layout.tile1_xy"):    # the row: every session
        Actions(FakeArm(cfg, echo=False), cfg)


def test_no_motion_when_constructed():
    arm, act = make()
    assert arm.log == [] and arm.sim_time_s == 0


# ---- geometry checks ---------------------------------------------------------------
@pytest.mark.parametrize("change, msg", [
    (dict(push__direction_deg=45.0), "about 90 deg"),
    (dict(push__height_mm=40.0), "below the tile height"),
    (dict(push__height_mm=15.0), "above the tile thickness"),
    (dict(robot__finger_width_mm=30.0), "wider than a tile"),
    (dict(layout__tile17_xy=[300.0, 510.0]), "smaller than the tile width"),
    (dict(push__approach_mm=14.0), "approach_mm"),     # 19.3 / 2 + 2 x 5 / 2 = 14.65
    (dict(push__through_mm=5.0), "through_mm"),
    (dict(push__hover_clearance_mm=200.0), "hover_z"),
    (dict(push__max_offset_mm=6.0), "half the gap"),
    (dict(layout__tile1_xy=[480.0, 690.0]), "outside the workspace"),
    (dict(robot__discard_mode="throw"), "discard_mode"),
    # pick-and-tilt
    (dict(pick__release_orientation=[180.0, 25.0, 132.87]), "below atan"),
    (dict(pick__carry_z=150.0), "carry_z 150.0 too low"),
    (dict(pick__carry_z=300.0), "not be above safe_z"),
    (dict(pick__release_z=110.0), "tilted tile would reach"),
    (dict(pick__release_z=210.0), "must be below pick.carry_z"),
    (dict(pick__grip_axis="top"), "grip_axis"),
    (dict(pick__grip_axis="sides", robot__finger_thickness_mm=8.0), "grip the faces"),
    (dict(pick__grip_height_mm=40.0), "grip_height_mm"),
    (dict(pick__release_spots_xy=[[700.0, 700.0]]), "not inside the robot's zone"),
    (dict(pick__release_spots_xy=[[600.0, 250.0]]), "not inside the robot's zone"),   # 對家 zone
    (dict(robot__finger_length_mm=18.0), r"use pick.grip_height_mm = 19.8"),
    (dict(layout__zone_seats={"out_135": "left", "out_045": "left"}), "exactly one zone"),
])
def test_geometry_checks(change, msg):
    with pytest.raises((ConfigError, SafetyError), match=msg):
        make(**change)


def test_tilt_limit_uses_tile_size():
    assert tip_angle_deg(19.12, 32.76) == pytest.approx(30.3, abs=0.05)
    assert tool_tilt_deg(178.49, 44.98) == pytest.approx(45.0, abs=0.05)   # 11/26 pose
    assert tool_tilt_deg(-180.0, 0.0) == pytest.approx(0.0, abs=1e-6)
    make(pick__grip_axis="sides")                 # 5 mm fingers fit the 11 mm gaps


def test_push_mode_needs_no_pick_values():
    d = copy.deepcopy(BASE)
    d["robot"]["discard_mode"] = "push"
    d["pick"] = {k: (v if k in ("grip_rz", "body_clearance_mm") else None)   # push geometry
                 for k, v in d["pick"].items()}
    cfg = Config(d, "test")
    act = Actions(FakeArm(cfg, echo=False), cfg)
    act.go_photo()
    act.discard(9, 1.0)
    assert any(s.startswith("Line") for s in act.arm.log)


def test_positions_on_the_row():
    _, act = make()
    assert act.pitch == pytest.approx(405 * math.sqrt(2) / 16)      # 572.76 / 16 = 35.80
    assert act.centre_xy(1) == pytest.approx(tuple(BASE["layout"]["tile1_xy"]))
    assert act.centre_xy(17) == pytest.approx(tuple(BASE["layout"]["tile17_xy"]))
    x8, y8 = act.centre_xy(8)
    x9, y9 = act.centre_xy(9)
    assert math.hypot(x9 - x8, y9 - y8) == pytest.approx(act.pitch)
    x, y = act.centre_xy(9, 2.0)
    assert math.hypot(x - x9, y - y9) == pytest.approx(2.0)
    for bad in (0, 18, "slot", True):
        with pytest.raises(ValueError):
            act.centre_xy(bad)
    with pytest.raises(CheckNeeded, match="max_offset"):
        act.centre_xy(9, 5.1)


# ---- push sequences ----------------------------------------------------------------
TOL = 0.02          # mm; scripts carry 2 decimals


def behind(act, pose):
    """Signed distance of `pose` from the row centre line along the push direction."""
    return (pose[0] - act.p1[0]) * act.p[0] + (pose[1] - act.p1[1]) * act.p[1]


def check_safe_path(arm, act):
    """Push invariants: below the tile tops, XY moves only along the push direction, or
    (low path) sideways along the approach line, approach_mm behind the standing tiles."""
    ms = motions(arm)
    prev = None
    sideways_low = 0
    for kind, pose, _ in ms:
        if kind == "PTP":
            assert pose[2] >= act.arm.safe_z
        if prev is not None:
            dx, dy, dz = (pose[i] - prev[i] for i in range(3))
            moved_xy = math.hypot(dx, dy) > TOL
            low = min(pose[2], prev[2]) < act.hover_z - TOL
            if moved_xy and low:
                assert abs(dz) < TOL
                cross = dx * act.p[1] - dy * act.p[0]
                if abs(cross) >= TOL:                 # not along the push direction
                    assert act.low_path, (prev, pose)
                    for q in (prev, pose):
                        assert behind(act, q) == pytest.approx(-act.approach, abs=TOL)
                    sideways_low += 1
        prev = pose
    assert ms[-1][1] == act.photo_pose
    return sideways_low


def test_push_one_sequence():
    arm, act = make(robot__discard_mode="push")
    act.go_photo()
    arm.log.clear()
    act.push([5])
    assert arm.log[0] == "set_io(1.0)"
    ms = motions(arm)
    cx, cy = act.centre_xy(5)
    kind, first, _ = ms[0]
    assert kind == "PTP" and first[2] == act.arm.safe_z
    assert math.hypot(first[0] - cx, first[1] - cy) == pytest.approx(30.0, abs=TOL)
    contact = [p for k, p, _ in ms if p[2] == pytest.approx(132.0)]   # table_z 107.2 + 24.8
    assert contact, "no move at the push height Z 132"
    through = max(contact, key=lambda p: (p[0] - cx) * act.p[0] + (p[1] - cy) * act.p[1])
    along = (through[0] - cx) * act.p[0] + (through[1] - cy) * act.p[1]
    assert along == pytest.approx(12.0, abs=TOL)
    assert 20 in [sp for k, p, sp in ms if k == "Line" and p[2] == 132.0]   # slow push
    check_safe_path(arm, act)


def test_push_two_old_path_moves_sideways_above_tiles():
    arm, act = make(push__low_path=False)
    act.go_photo()
    act.push([4, 3], {3: 1.0, 4: -1.0})
    ptps = [p for k, p, _ in motions(arm) if k == "PTP"]
    assert len(ptps) == 3                         # photo, first approach, photo
    assert check_safe_path(arm, act) == 0
    assert act.hover_z > act.table_z + act.tile_h


def test_push_two_low_path_moves_sideways_on_the_approach_line():
    """12/04: between tiles the fingertip stays at the push height,
    approach_mm behind the standing tiles; never over a tile."""
    arm, act = make()
    assert act.low_path is True
    act.go_photo()
    act.push([4, 3], {3: 1.0, 4: -1.0})
    assert check_safe_path(arm, act) == 1
    zs = [p[2] for k, p, _ in motions(arm)]
    assert act.hover_z not in zs                  # never up to hover between the tiles
    # non-neighbours too: the approach line is clear of every standing tile
    arm, act = make()
    act.go_photo()
    act.push([2, 9, 16])
    assert check_safe_path(arm, act) == 2


@pytest.mark.parametrize("low_path, lines", [(True, 52), (False, 85)])
def test_reveal_all_17_positions(low_path, lines):
    arm, act = make(push__low_path=low_path)
    act.go_photo()
    arm.log.clear()
    t0 = arm.sim_time_s
    act.reveal(list(range(1, 18)))
    ms = motions(arm)
    assert [k for k, _, _ in ms].count("Line") == lines     # 3 (low) or 5 (old) per tile
    assert [k for k, _, _ in ms].count("PTP") == 2          # first approach, photo pose
    pushes = [p for k, p, sp in ms if sp == act.slow and p[2] == pytest.approx(act.push_z)]
    assert len(pushes) == 17                      # only the push through is slow
    assert check_safe_path(arm, act) == (16 if low_path else 0)
    if low_path:                                  # FAKE dry-run speeds (S0)
        assert arm.sim_time_s - t0 < 160


def test_push_back_move_is_not_slow():
    """After the push the fingertip goes back at the normal Line speed."""
    arm, act = make()
    act.go_photo()
    arm.log.clear()
    act.push([7])
    ms = motions(arm)
    i = next(i for i, (k, p, sp) in enumerate(ms) if k == "Line" and sp == act.slow)
    assert ms[i + 1][1][:2] == pytest.approx(ms[i - 1][1][:2], abs=TOL)   # back to approach
    assert ms[i + 1][2] == arm.line_speed != act.slow


def test_push_without_nod_values():
    """pick_test.py push / reveal do not nod: the nod values are not needed there."""
    cfg = cfg_with(nod__dz_mm=None)
    with pytest.raises(ConfigError, match="nod.dz_mm"):
        Actions(FakeArm(cfg, echo=False), cfg)
    arm = FakeArm(cfg, echo=False)
    act = Actions(arm, cfg, need_nod=False)
    act.push([5])
    with pytest.raises(ValueError, match="nod"):
        act.nod()


def test_nod():
    arm, act = make()
    act.go_photo()
    arm.log.clear()
    act.nod()
    zs = [p[2] for _, p, _ in motions(arm)]
    assert zs == [570.0, 600.0, 570.0, 600.0]
    check_safe_path(arm, act)


def test_push_rejects_bad_position_or_offset_before_moving():
    arm, act = make()
    act.go_photo()
    n = len(arm.log)
    with pytest.raises(ValueError):
        act.push([3, 99])
    with pytest.raises(CheckNeeded):
        act.push([3, 4], {4: 7.0})
    assert len(arm.log) == n


# ---- pick-and-tilt discard ---------------------------------------------------------
def pick_trace(arm):
    """[(kind, pose)] with gripper events as ("open" | "close", pose at that moment)."""
    out, pose = [], None
    for s in arm.log:
        if s.startswith(("PTP", "Line")):
            kind, pose, _ = parse(s)
            out.append((kind, pose))
        elif s.startswith("set_io"):
            out.append(("close" if s == "set_io(1.0)" else "open", pose))
    return out


def check_pick_path(act, trace):
    """Pick invariants: sideways moves and tilts only at Z >= carry_z; PTP only at safe_z."""
    prev = None
    for kind, pose in trace:
        if kind in ("open", "close"):
            continue
        if kind == "PTP":
            assert pose[2] >= act.arm.safe_z - TOL
        if prev is not None:
            moved_xy = math.hypot(pose[0] - prev[0], pose[1] - prev[1]) > TOL
            rotated = any(abs(pose[i] - prev[i]) > TOL for i in (3, 4, 5))
            if (moved_xy or rotated) and kind == "Line":
                assert min(pose[2], prev[2]) >= act.carry_z - TOL, (prev, pose)
        prev = pose


@pytest.mark.parametrize("pos", [1, 9, 17])
def test_pick_sequence_path(pos):
    arm, act = make()
    act.go_photo()
    arm.log.clear()
    act.pick_discard(pos, 1)
    trace = pick_trace(arm)
    check_pick_path(act, trace)
    grips = [(k, p) for k, p in trace if k in ("open", "close")]
    assert [k for k, _ in grips] == ["open", "close", "open"]
    cx, cy = act.centre_xy(pos)
    close_pose = grips[1][1]
    assert close_pose[:3] == pytest.approx([cx, cy, act.table_z + 16.0], abs=TOL)
    release_pose = grips[2][1]
    sx, sy = BASE["pick"]["release_spots_xy"][1]
    # default pick.tilt_flip false (11/30): the teammates' 11/26 orientation as written
    assert release_pose == pytest.approx([sx, sy, 135.0, 178.49, 44.98, 132.87], abs=TOL)
    assert trace[-1][1] == act.photo_pose
    # the held tile clears the walls during the carry
    assert act.carry_z - act.hang_reach() >= act.obstacle_top() + 10.0


def test_pick_tilt_happens_in_the_air_over_the_spot():
    arm, act = make()
    act.go_photo()
    arm.log.clear()
    act.pick_discard(9, 0)
    lines = [p for k, p in pick_trace(arm) if k == "Line"]
    tilt = [b for a, b in zip(lines, lines[1:]) if a[3:] != b[3:]]
    assert len(tilt) == 1
    assert tilt[0][2] == act.carry_z and tilt[0][:2] == pytest.approx(BASE["pick"]["release_spots_xy"][0])


def _tool_axis(rx, ry, rz):
    """Tool axis for R = Rz Ry Rx, written out independently of robot/actions.py."""
    a, b, c = map(math.radians, (rx, ry, rz))
    return (math.cos(c) * math.sin(b) * math.cos(a) + math.sin(c) * math.sin(a),
            math.sin(c) * math.sin(b) * math.cos(a) - math.cos(c) * math.sin(a),
            math.cos(b) * math.cos(a))


def test_flip_tilt_mirrors_the_tool_axis_and_keeps_the_angle():
    assert flip_tilt(180.0, 30.0, 10.0) == pytest.approx([-180.0, -30.0, 10.0], abs=0.01) or \
        flip_tilt(180.0, 30.0, 10.0) == pytest.approx([180.0, -30.0, 10.0], abs=0.01)
    rot = [178.49, 44.98, 132.87]                                  # 11/26 release pose
    f = flip_tilt(*rot)
    assert tool_tilt_deg(f[0], f[1]) == pytest.approx(tool_tilt_deg(rot[0], rot[1]), abs=0.01)
    z0, z1 = _tool_axis(*rot), _tool_axis(*f)
    assert (z1[0], z1[1], z1[2]) == pytest.approx((-z0[0], -z0[1], z0[2]), abs=1e-3)
    assert (tile_lean_deg(*f) - tile_lean_deg(*rot)) % 360.0 == pytest.approx(180.0, abs=0.01)
    assert flip_tilt(*f) == pytest.approx(rot, abs=0.01)           # flipping twice = no flip
    with pytest.raises(ConfigError, match="does not tilt"):
        flip_tilt(-180.0, 0.0, 135.0)


def test_tilt_flip_switch_changes_only_the_release_orientation():
    def release_scripts(flip):
        arm, act = make(pick__tilt_flip=flip)
        act.go_photo()
        arm.log.clear()
        act.pick_discard(9, 1)
        return act, [p for k, p in pick_trace(arm) if k in ("PTP", "Line")]
    a0, plain = release_scripts(False)
    a1, flipped = release_scripts(True)
    assert len(plain) == len(flipped)
    rot = BASE["pick"]["release_orientation"]
    for p, q in zip(plain, flipped):
        assert p[:3] == q[:3]                                      # same points
        if p[3:] == pytest.approx(rot, abs=0.01):
            assert q[3:] == pytest.approx(flip_tilt(*rot), abs=0.01)
        else:
            assert q[3:] == p[3:]                                  # grip / photo unchanged
    i0, i1 = a0.tilt_info(), a1.tilt_info()
    assert BASE["pick"]["tilt_flip"] is False                    # default: as written (teammates)
    assert i1["lean_deg"] == pytest.approx(315.0, abs=0.1) and i0["lean_deg"] == pytest.approx(135.0, abs=0.1)
    assert i0["side"] == "toward the hand row" and "away from the hand row" in i1["side"]
    assert i0["turn_deg"] == pytest.approx(i1["turn_deg"], abs=0.1)
    assert "pick.tilt_flip true" in a1.tilt_text() and "-44.98" in a1.tilt_text()
    with pytest.raises(ConfigError, match="tilt_flip"):
        make(pick__tilt_flip=1)                                    # JSON must say true / false
    with pytest.raises(ConfigError, match="tilt_flip"):
        make(pick__tilt_flip=None)


def test_release_spot_taken_is_check_and_nothing_moves():
    arm, act = make()
    act.go_photo()
    n = len(arm.log)
    assert act.release_spot([False, True, False]) == 1
    with pytest.raises(CheckNeeded, match="no free release spot"):
        act.discard(9, 0.0, [False, False, False])
    with pytest.raises(CheckNeeded, match="free / taken"):
        act.discard(9, 0.0, None)
    with pytest.raises(CheckNeeded, match="max_offset"):
        act.discard(9, 6.0, [True, True, True])
    assert len(arm.log) == n


def test_pick_discard_dry_run_time():
    """One pick discard with the FAKE example values, wait_mode fixed (HW3 speeds)."""
    arm, act = make()
    act.go_photo()
    t0 = arm.sim_time_s
    act.pick_discard(9, 0)
    t = arm.sim_time_s - t0
    cx, cy = act.centre_xy(9)
    sx, sy = BASE["pick"]["release_spots_xy"][0]
    lw = lambda d, v: d / v + 0.2 + 1.0              # line wait: travel + acc + settle
    expected = (3 * 1.0                                # gripper open, close, open
                + 2 * 4.0                              # PTP above the tile, PTP photo pose
                + lw(250 - 142, 40) + lw(142 - 123.2, 20)
                + lw(158 - 123.2, 20) + lw(200 - 158, 40)
                + lw(math.hypot(sx - cx, sy - cy), 40)
                + 2.0 + 1.0                            # tilt: t_tilt_s + settle
                + lw(200 - 135, 20) + lw(250 - 135, 40))
    assert t == pytest.approx(expected, abs=1e-6)
    assert 30.0 < t < 45.0                             # 39.5 s with these values


def test_tag_mode_pick_sends_three_scripts():
    arm, act = make(robot__wait_mode="tag")
    act.go_photo()
    n = len(arm.packets)
    act.pick_discard(9, 0)
    packets = arm.packets[n:]
    assert len(packets) == 3                           # gripper switches in between
    assert all(p.split("\r\n")[-1].startswith("QueueTag(") for p in packets)


# ---- game -> arm -------------------------------------------------------------------
def test_game_commands_run_on_the_fake_arm():
    arm, act = make()
    act.go_photo()
    T = tile_index
    row = parse_tiles("123m 456m 789m EE 13p 5s CF")
    g = GameState(row + [None] * (N_POSITIONS - len(row)), claim_window_s=3.0)
    free = [True, True, True]

    def snap(extra=(), reads=None, **zones):
        z = {k: (c, T(t) if t else None) for k, (c, t) in zones.items()}
        return Snapshot(sorted(set(g.occupied()) | set(extra)), reads or {}, z)

    script = [
        (lambda: snap(across=(1, "E")), 0.0),
        (lambda: snap(across=(1, "E")), 3.0),                    # pong E: push 10, 11
        (lambda: snap(across=(1, "E")), 4.0),                    # 14 seen -> discard
        (lambda: snap(across=(1, "E"), robot=(1, "C")), 5.0),    # discard confirmed
        (lambda: snap(left=(1, "9s"), robot=(1, "C")), 6.0),     # pass -> nod
        (lambda: snap([g.draw_position], {g.draw_position: T("2p")}, left=(1, "9s")), 7.0),
    ]
    kinds = []
    for make_snap, now in script:
        for cmd in g.update(make_snap(), now):
            act.execute(cmd, free)
            kinds.append(cmd.kind)
    assert kinds == ["pong", "discard", "nod", "discard"]
    assert arm.pose == act.photo_pose


# ---- CLI ---------------------------------------------------------------------------
def test_dryrun_cli(capsys):
    assert dryrun.main(["discard", "9", "--quiet"]) == 0
    assert dryrun.main(["discard", "9", "--mode", "push", "--quiet"]) == 0
    assert dryrun.main(["reveal", "--quiet"]) == 0
    assert dryrun.main(["discard", "9", "--offset", "6", "--quiet"]) == 1
    assert dryrun.main(["discard", "5", "--config", DEFAULT_PATH, "--quiet"]) == 1
    out = capsys.readouterr()
    assert "discard (pick) [fixed]: 13 commands" in out.out
    assert "discard (push) [fixed]: 7 commands" in out.out
    assert "reveal [fixed]: 55 commands" in out.out
    assert "max_offset" in out.err and "layout.tile1_xy" in out.err


# ---- sequences and QueueTag (wait_mode "tag") ---------------------------------------
def test_tag_mode_sends_one_script_per_action():
    arm, act = make(robot__wait_mode="tag")
    act.go_photo()
    assert arm.packets[-1].endswith("\r\nQueueTag(1)")
    act.push([5])
    packet = arm.packets[-1]
    lines = packet.split("\r\n")
    assert lines[-1] == "QueueTag(2)"
    assert len(lines) == 7 and all(l.startswith(("PTP", "Line")) for l in lines[:-1])
    check_safe_path(arm, act)


def test_tag_and_fixed_modes_send_the_same_motions():
    a1, x1 = make(robot__wait_mode="fixed")
    a2, x2 = make(robot__wait_mode="tag")
    for arm, act in ((a1, x1), (a2, x2)):
        act.go_photo()
        act.push([2, 7])
        act.pick_discard(9, 0)
        act.nod()
    strip = lambda log: [l for l in log if not l.startswith("QueueTag")]
    assert strip(a1.log) == strip(a2.log)
    assert a2.sim_time_s < a1.sim_time_s          # no settle wait after every Line


def test_tags_cycle_1_to_15():
    arm, act = make(robot__wait_mode="tag")
    for _ in range(17):
        act.go_photo()
    tags = [p.rsplit("QueueTag(", 1)[1].rstrip(")") for p in arm.packets]
    assert tags[:3] == ["1", "2", "3"] and tags[14] == "15" and tags[15] == "1"


@pytest.mark.parametrize("mode", ["fixed", "tag"])
def test_failed_check_inside_a_sequence_sends_nothing(mode):
    arm, act = make(robot__wait_mode=mode)
    act.go_photo()
    n, pose = len(arm.log), list(arm.pose)
    with pytest.raises(SafetyError):
        with arm.sequence():
            arm.line([350, 350, 300, -180, 0, 135])
            arm.line([900, 350, 300, -180, 0, 135])       # outside the polygon
    assert len(arm.log) == n and arm.pose == pose


def test_gripper_not_allowed_inside_a_sequence():
    arm, act = make()
    act.go_photo()
    with pytest.raises(RuntimeError, match="set_io"):
        with arm.sequence():
            arm.gripper(True)


def test_tag_timeout_stops():
    class LostTagArm(FakeArm):
        def _wait_tag(self, tag, timeout_s, expected_s):
            self.timeout_seen = timeout_s
            return False
    cfg = cfg_with(robot__wait_mode="tag")
    arm = LostTagArm(cfg, echo=False)
    with pytest.raises(ArmTimeout, match="QueueTag\\(1\\)"):
        arm.ptp([350, 350, 600, -135, 0, 135])
    assert arm.timeout_seen == pytest.approx(2.0 * 4.0 + 5.0)


def test_bad_wait_mode():
    with pytest.raises(ConfigError, match="wait_mode"):
        make(robot__wait_mode="sometimes")


def test_grip_rz_guard_refuses_the_grip_turned_180_deg():
    """12/01: the fingers close on the faces at two RZ 180 deg apart; only the one near
    the release RZ 132.87 is right, the other lands the tile face-down."""
    from robot.actions import grip_turn_deg
    arm, act = make(pick__grip_rz=135.0)
    assert abs(act.tilt_info()["turn_deg"]) <= 20.0              # -1.5 deg
    with pytest.raises(ConfigError) as exc:
        make(pick__grip_rz=-45.0)
    msg = str(exc.value)
    assert "pick.grip_rz -45.0" in msg and "face-down" in msg and "turn the gripper 180" in msg
    use = float(re.search(r"RZ to use about (-?\d+\.\d)", msg).group(1))
    assert use == pytest.approx(133.5, abs=0.2)
    assert abs(grip_turn_deg(180.0, 0.0, use, [178.49, 44.98, 132.87])) < 0.2
    # tool_rx_ry 180 and -180 are the same pose: same turn
    assert grip_turn_deg(180.0, 0.0, 135.0, [178.49, 44.98, 132.87]) == pytest.approx(
        grip_turn_deg(-180.0, 0.0, 135.0, [178.49, 44.98, 132.87]), abs=1e-6)


def test_tool_rx_180_tilt_line_changes_rx_by_1_5_deg():
    arm, act = make()
    act.pick_discard(9, 0)
    rx = [parse(s)[1][3] for s in arm.log if s.startswith("Line")]
    assert 180.0 in rx and 178.49 in rx and -180.0 not in rx


def test_push_rz_turned_90_deg_swaps_the_fingertip_footprint():
    """12/07: the push with the gripper turned 90 deg."""
    _, act = make()
    assert act.push_turn_deg() == 0.0
    assert act.push_footprint() == (act.finger_w, 2 * act.push_finger_t)
    for rz, ok in ((act.push_grip_rz + 90.0, True), (act.push_grip_rz - 90.0, True),
                   (act.push_grip_rz + 45.0, False)):
        d = copy.deepcopy(BASE)
        d["robot"]["push_rz"] = rz
        cfg = Config(d, "test")
        if ok:
            a = Actions(FakeArm(cfg, echo=False), cfg)
            assert a.push_footprint() == (2 * a.push_finger_t, a.finger_w)
        else:
            with pytest.raises(ConfigError, match="grip_rz \\+- 90"):
                Actions(FakeArm(cfg, echo=False), cfg)
    d = copy.deepcopy(BASE)
    d["robot"]["push_rz"] = d["pick"]["grip_rz"] + 90.0
    d["robot"]["finger_thickness_mm"] = 13.0                  # 26 mm along the row
    with pytest.raises(ConfigError, match="wider than a tile"):
        cfg = Config(d, "test")
        Actions(FakeArm(cfg, echo=False), cfg)
