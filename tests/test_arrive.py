"""Wait mode "arrive" (12/11): the gripper moves only after the arm has arrived; stop on
timeout / Ctrl+C; faster blended motion and its clearance check; grip shift."""
import copy
import json
import math
import re

import pytest

from common.config import DEFAULT_PATH, Config, ConfigError
from common import session_layout as sl
from robot.actions import Actions
from robot.arm import STOP_SCRIPT, Arm, ArmTimeout, FakeArm, SafetyError
from robot.feedback import pose_error
from robot.positions import SessionLayoutPositions

with open(DEFAULT_PATH, encoding="utf-8") as fp:
    REAL = json.load(fp)
NUM = re.compile(r"-?\d+\.\d+")


def cfg(step=None, **changes):
    d = copy.deepcopy(REAL)
    d["layout"]["source"] = "coordinates"
    values = dict(REAL["speed_steps"]["S%d" % step]) if step is not None else {}
    values.update({k.replace("__", "."): v for k, v in changes.items()})
    for key, v in values.items():
        sec, name = key.split(".")
        d[sec][name] = v
    return Config(d, "test")


def actions(arm, c):
    return Actions(arm, c, positions=SessionLayoutPositions(data=sl.method_b_layout(c)))


class SimArm(Arm):
    """A simulated robot: runs the queued scripts at `pct` % project speed on its own clock
    and reports FeedbackState every 50 ms."""
    MOVES_HARDWARE = False

    def __init__(self, c, pct=60, start=None, latency=0.15):
        super().__init__(c)
        self.pct, self.t, self.latency = pct, 0.0, latency
        self.real = list(start if start is not None else c.get_vector("robot.photo_pose", 6))
        self.queue, self.io, self.sent, self.notes = [], [], [], []
        self.cur, self.count, self.stuck, self.mute, self.ctrl_c_at = None, 0, False, False, None

    def _send_script(self, script):
        self.sent.append(script)
        if script == STOP_SCRIPT:
            self.queue, self.cur = [], None
        elif script.startswith(("PTP", "Line")):
            pose = [float(v) for v in NUM.findall(script)[:6]]
            speed = float(script.split(",")[7])
            self.queue.append((self.t + self.latency, script.split("(")[0], pose, speed))

    def _set_io(self, state):
        self.io.append((state, list(self.real), self.t))

    def _now(self):
        return self.t

    def _note(self, kind, **d):
        self.notes.append((kind, d))

    def _feedback(self):
        if self.mute:
            return 0, None
        p = [v / 1000.0 for v in self.real[:3]] + [math.radians(v) for v in self.real[3:]]
        return self.count, dict(tool_pose=p, project_speed=self.pct)

    def _sleep(self, seconds):
        end = self.t + seconds
        while self.t < end - 1e-9:
            self.t += 0.01
            self._step(0.01)
            if int(round(self.t * 100)) % 5 == 0:
                self.count += 1
            if self.ctrl_c_at is not None and self.t >= self.ctrl_c_at:
                self.ctrl_c_at = None
                raise KeyboardInterrupt

    def _step(self, dt):
        if self.stuck:
            return
        if self.cur is None:
            if not self.queue or self.queue[0][0] > self.t:
                return
            _, kind, pose, speed = self.queue.pop(0)
            dist = math.dist(self.real[:3], pose[:3])
            T = (self.t_ptp if kind == "PTP" and dist > 1 else
                 dist / speed + 0.2) * 100.0 / self.pct
            self.cur = (self.t, max(T, 0.05), list(self.real), pose)
        t0, T, a, b = self.cur
        k = min(1.0, (self.t - t0) / T)
        self.real = [x + k * (y - x) for x, y in zip(a, b)]
        if k >= 1.0:
            self.real, self.cur = list(b), None


# ---- arrival ----------------------------------------------------------------------------
@pytest.mark.parametrize("pct", [20, 60, 100])
@pytest.mark.parametrize("step", [1, 3])
def test_gripper_opens_only_at_the_release_height(pct, step):
    c = cfg(step)
    arm = SimArm(c, pct)
    act = actions(arm, c)
    act.go_photo()
    act.pick_discard(9, 0)
    (o1, _, _), (close, at_close, _), (o2, at_open, _) = arm.io
    assert (o1, close, o2) == (0.0, 1.0, 0.0)
    assert at_close[2] == pytest.approx(act.grip_z, abs=0.5)
    assert at_open[2] == pytest.approx(act.release_z, abs=0.5)
    assert at_open[:2] == pytest.approx(list(act.spots[0]), abs=0.5)
    assert arm.settled and arm.stopped is None
    assert all(d["err_mm"] <= 0.5 for k, d in arm.notes if k == "arrived")


def test_fixed_waits_open_too_early_at_60_percent():
    """The lab B bug: the same motion with fixed waits at project speed 60 %."""
    c = cfg(robot__wait_mode="fixed")
    arm = SimArm(c, 60)
    act = actions(arm, c)
    act.go_photo()
    act.pick_discard(9, 0)
    assert arm.io[-1][1][2] > act.release_z + 1.0


def test_stuck_arm_times_out_stops_and_leaves_the_gripper(capsys):
    c = cfg()
    arm = SimArm(c, 60)
    act = actions(arm, c)
    act.go_photo()
    arm.stuck = True
    with pytest.raises(ArmTimeout, match="did not arrive"):
        act.pick_discard(9, 0)
    assert [s for s, _, _ in arm.io] == [0.0]             # only the first open, at the photo pose
    assert arm.sent[-1] == STOP_SCRIPT and not arm.settled
    for again in (act.go_photo, lambda: arm.gripper(True), arm.trigger_photo):
        with pytest.raises(SafetyError, match="was stopped"):
            again()


def test_ctrl_c_in_the_middle_of_a_move_stops_the_arm():
    c = cfg()
    arm = SimArm(c, 60)
    act = actions(arm, c)
    act.go_photo()
    n = len(arm.io)
    arm.ctrl_c_at = arm.t + 4.0
    with pytest.raises(KeyboardInterrupt):
        act.push([9, 10])
    assert arm.sent[-1] == STOP_SCRIPT
    at = list(arm.real)
    arm.ctrl_c_at = None
    arm._sleep(5.0)
    assert arm.real == at and len(arm.io) == n + 1        # it stays where it stopped


def test_missing_feedback_sends_nothing():
    c = cfg()
    arm = SimArm(c)
    arm.mute = True
    with pytest.raises(SafetyError, match="no new FeedbackState"):
        arm.ptp(c.get_vector("robot.photo_pose", 6))
    assert arm.sent == []


def test_feedback_lost_during_the_move_times_out():
    c = cfg()
    arm = SimArm(c)
    act = actions(arm, c)
    act.go_photo()

    class Lost(SimArm):
        pass
    old = arm._feedback
    arm._feedback = lambda: old() if len(arm.sent) < 3 else (99999, None)
    with pytest.raises(ArmTimeout):
        act.pick_discard(9, 0)
    assert [s for s, _, _ in arm.io] == [0.0]


def test_first_motion_refused_below_safe_z():
    c = cfg()
    low = c.get_vector("robot.photo_pose", 6)
    low[2] = 150.0
    arm = SimArm(c, start=low)
    with pytest.raises(SafetyError, match="lift it"):
        arm.ptp(c.get_vector("robot.photo_pose", 6))
    assert arm.sent == []


@pytest.mark.parametrize("pct", [5, 60, 100])
def test_nod_and_push_do_not_count_as_arrived_before_they_start(pct):
    c = cfg()
    arm = SimArm(c, pct, latency=1.5)                     # the robot starts late
    act = actions(arm, c)
    act.go_photo()
    lows = []
    step = arm._step
    arm._step = lambda dt: (step(dt), lows.append(arm.real[2]))[0]
    t0 = arm.t
    act.nod()
    assert min(lows) == pytest.approx(act.photo_pose[2] - act.nod_dz, abs=0.5)
    at_end = lambda: arm.queue == [] and pose_error(act.photo_pose, arm.real)[0] <= 0.5
    assert at_end()                                       # all of it has run
    assert arm.t - t0 > 4 * act.nod_dz / arm.line_speed * 100.0 / pct
    act.push([9])
    assert min(lows) == pytest.approx(act.push_z, abs=0.5)
    assert at_end()


def test_already_at_the_target_is_accepted():
    c = cfg()
    arm = SimArm(c)
    act = actions(arm, c)
    act.go_photo()
    act.go_photo()
    assert arm.settled


def test_pose_error_compares_rotations():
    a = [0, 0, 0, 180.0, 0.0, 132.0]
    assert pose_error(a, [0.3, 0.4, 0, -180.0, 0.0, 132.0]) == pytest.approx((0.5, 0.0), abs=1e-4)
    assert pose_error(a, [0, 0, 0, 180.0, 0.0, 132.5])[1] == pytest.approx(0.5, abs=1e-3)


# ---- blended motion -----------------------------------------------------------------------
BLEND = re.compile(r",(\d+),(true|false)\)$")


def blends(arm):
    return [(s[:4], int(BLEND.search(s).group(1)), BLEND.search(s).group(2))
            for s in arm.log if s.startswith(("PTP", "Line"))]


def test_pick_stops_only_at_grip_release_and_photo():
    c = cfg(3)
    arm = FakeArm(c, echo=False)
    act = actions(arm, c)
    act.go_photo()
    arm.log.clear()
    act.pick_discard(9, 0)
    got = blends(arm)
    stops = [i for i, (_, r, _) in enumerate(got) if r == 0]
    assert len(got) == 9 and stops == [2, 6, 8]           # grip, release, photo pose
    assert all((r > 0) == (free == "true") for _, r, free in got)
    z = [float(NUM.findall(s)[2]) for s in arm.log if s[:4] in ("PTP(", "Line")]
    assert z[3] == pytest.approx(act.lift_z) and z[4] == z[5] == act.carry_z
    # the last release_vertical mm above the spot are vertical
    r_spot = got[5][1]
    assert act.carry_z - r_spot - act.release_z >= act.release_vertical - 1e-6


def test_step_1_has_no_blending_and_fixed_mode_neither():
    for c in (cfg(1), cfg(3, robot__wait_mode="fixed")):
        arm = FakeArm(c, echo=False)
        act = actions(arm, c)
        act.go_photo()
        act.pick_discard(9, 0)
        act.push([3, 4])
        assert all(r == 0 and free == "false" for _, r, free in blends(arm))


def test_blend_clearance_check():
    c = cfg(3)
    act = actions(FakeArm(c, echo=False), c)
    assert act.max_blend_mm() >= 25.0
    with pytest.raises(ConfigError, match="robot.blend_mm 35.0 is too large"):
        actions(FakeArm(cfg(3, robot__blend_mm=35), echo=False), cfg(3, robot__blend_mm=35))
    with pytest.raises(ConfigError, match="ptp_blend_pct"):
        bad = cfg(3, robot__ptp_blend_pct=80)
        actions(FakeArm(bad, echo=False), bad)
    # a direct diagonal to the release point is not possible: carry_z itself is checked
    low = cfg(3, pick__carry_z=176.0, pick__release_z=130.0)
    with pytest.raises(ConfigError, match="carry_z 176.0 too low"):
        actions(FakeArm(low, echo=False), low)


def test_held_tile_never_below_the_obstacles_while_it_moves_sideways():
    """Worst case of every corner: the radius taken off in Z (the assumption of the check)."""
    c = cfg(3)
    arm = FakeArm(c, echo=False)
    act = actions(arm, c)
    act.go_photo()
    for pos in (1, 9, 17):
        arm.log.clear()
        act.pick_discard(pos, 0)
        rows = [([float(v) for v in NUM.findall(s)[:3]], int(BLEND.search(s).group(1)))
                for s in arm.log if s.startswith("Line")]
        sideways = [i for i in range(1, len(rows))
                    if math.dist(rows[i][0][:2], rows[i - 1][0][:2]) > 1.0]
        assert sideways
        for i in sideways:
            for (p, r) in (rows[i - 1], rows[i]):
                assert p[2] - r - act.hang_reach() >= act.obstacle_top() + act.carry_margin


def test_push_contact_is_slow_and_corners_stay_off_the_tiles():
    c = cfg(3)
    arm = FakeArm(c, echo=False)
    act = actions(arm, c)
    act.go_photo()
    arm.log.clear()
    act.push([4, 5])
    speeds = [int(s.split(",")[7]) for s in arm.log if s.startswith("Line")]
    assert speeds.count(act.slow) == 2                    # one slow Line per tile
    room = act.approach - act.push_contact_mm()
    for s in arm.log:
        if s.startswith("Line") and int(s.split(",")[7]) != act.slow:
            assert int(BLEND.search(s).group(1)) <= max(room, 0) or "210.00" in s
    assert min(float(NUM.findall(s)[2]) for s in arm.log if s.startswith("Line")) == 135.0


def test_old_and_new_times():
    """Dry-run times at project speed 100 %."""
    old = cfg(1, robot__wait_mode="fixed", pick__release_z=129.1)
    new = cfg(3)
    t = []
    for c in (old, new):
        arm = FakeArm(c, echo=False)
        act = actions(arm, c)
        act.go_photo()
        t0 = arm.sim_time_s
        act.pick_discard(9, 0)
        t.append(arm.sim_time_s - t0)
    assert 25.0 < t[0] < 32.0 and t[1] < 14.0, t


# ---- grip shift ----------------------------------------------------------------------------
def test_grip_shift_only_toward_a_single_free_side():
    c = cfg()
    act = actions(FakeArm(c, echo=False), c)
    full = range(1, 18)
    without = lambda *g: [p for p in full if p not in g]
    assert act.grip_shift(9, full) == 0.0
    assert act.grip_shift(9, None) == 0.0                 # not known: no shift
    assert act.grip_shift(9, without(8)) == -3.0          # 8 gone: toward position 1
    assert act.grip_shift(9, without(10)) == 3.0
    assert act.grip_shift(9, without(8, 10)) == 0.0       # both free
    assert act.grip_shift(1, full) == -3.0 and act.grip_shift(17, full) == 3.0
    assert act.grip_shift(17, full, beyond_17=True) == 0.0       # flat meld tile at 17
    assert act.grip_shift(17, without(16), beyond_17=True) == -3.0
    assert act.grip_shift(17, without(16)) == 0.0


def test_grip_shift_moves_the_whole_pick_along_the_row():
    c = cfg()
    arm = FakeArm(c, echo=False)
    act = actions(arm, c)
    act.go_photo()
    arm.log.clear()
    act.pick_discard(9, 0, standing=[p for p in range(1, 18) if p != 10])
    x, y = act.centre_xy(9)
    want = "%.2f, %.2f, " % (x + 3 * act.u[0], y + 3 * act.u[1])
    assert sum(want in s for s in arm.log) == 5           # above, near, grip, lift, carry
    bad = cfg(pick__free_side_shift_mm=3.5)
    with pytest.raises(ConfigError, match="free_side_shift_mm 3.5"):
        actions(FakeArm(bad, echo=False), bad)


# ---- 12/15: push in groups, controller faults ------------------------------------------------
from robot.arm import RECOVERY_ZH, RobotFault  # noqa: E402


@pytest.mark.parametrize("step", [1, 2, 3])
def test_push_waits_at_every_waypoint_without_blends(step):
    """12/14 20:49: 11 push Lines were sent in 14 ms, then error 00000009. 12/15 16:38 again with
    one group per tile. Since the lab patch wait1215 every motion is sent alone, after the arm
    arrived at the one before (20 pushes on the real arm 12/15 without the error)."""
    c = cfg(step)
    arm = SimArm(c, 100)
    act = actions(arm, c)
    act.go_photo()
    sent_when = []
    send = arm._send_script
    arm._send_script = lambda s: (sent_when.append((s, arm.queue == [] and arm.cur is None)),
                                  send(s))[1]
    arm.notes.clear()
    act.push([3, 4, 9])
    motions = [(s, idle) for s, idle in sent_when if s.startswith(("PTP", "Line"))]
    assert all(int(BLEND.search(s).group(1)) == 0 for s, _ in motions)
    arrived = [k for k, _ in arm.notes if k == "arrived"]
    # per tile: along the row, before contact, through, return; + PTP, lift, photo pose
    assert len(arrived) == len(motions) == 3 * 4 + 3
    assert all(idle for _, idle in motions)                # each motion starts with the arm still
    assert motions[-1][0].startswith("PTP")                # the photo pose
    stages = [kw for k, kw in arm.notes if k == "push_waypoint"]
    assert [x["stage"] for x in stages if x["position"] == 4] == [
        "transfer", "before_contact", "through", "return"]


def test_robot_error_in_feedback_stops_at_once_without_the_gripper(capsys):
    c = cfg()
    arm = SimArm(c, 100)
    act = actions(arm, c)
    act.go_photo()
    t0 = arm.t
    old = arm._feedback

    def fb():
        n, st = old()
        if arm.t - t0 > 1.0:
            st = dict(st, robot_error=True, project_run=False)
        return n, st
    arm._feedback = fb
    io = len(arm.io)
    with pytest.raises(RobotFault, match="robot_error") as exc:
        act.push([3, 4])
    assert "按 Play，重新執行 RosNode" in str(exc.value) and arm.sent[-1] == STOP_SCRIPT
    assert len(arm.io) == io + 1                           # only the close before the push
    assert arm.t - t0 < 2.0                                # not after the 25 s timeout


def test_feedback_stall_stops_after_feedback_stall_s():
    c = cfg()
    arm = SimArm(c, 100)
    act = actions(arm, c)
    act.go_photo()
    old, t0 = arm._feedback, arm.t
    arm._feedback = lambda: old() if arm.t - t0 < 1.0 else (424242, old()[1])
    with pytest.raises(RobotFault, match="no FeedbackState"):
        act.push([9])
    assert arm.t - t0 < 1.0 + c.get("robot.feedback_stall_s", float) + 0.2


def test_project_not_running_before_the_first_send():
    c = cfg()
    arm = SimArm(c, 100)
    old = arm._feedback
    arm._feedback = lambda: (old()[0], dict(old()[1], project_run=False))
    with pytest.raises(RobotFault, match="project_run"):
        arm.ptp(c.get_vector("robot.photo_pose", 6))
    assert arm.sent in ([], [STOP_SCRIPT])                 # no motion was sent


def test_refused_send_and_refused_stop_print_the_recovery(capsys):
    c = cfg()
    arm = SimArm(c, 100)
    act = actions(arm, c)
    act.go_photo()
    send = arm._send_script

    def refuse(s):
        if s == STOP_SCRIPT or len(arm.sent) > 3:
            raise RuntimeError("send_script ok=False")
        send(s)
    arm._send_script = refuse
    with pytest.raises(RobotFault, match="refused by the driver") as exc:
        act.push([9])
    assert RECOVERY_ZH in str(exc.value)
    out = capsys.readouterr().out
    assert "STOP COULD NOT BE SENT" in out and "不要碰夾爪" in out and "--start" in out


def test_timeout_with_refused_stop_is_a_robot_fault():
    c = cfg()
    arm = SimArm(c, 100)
    act = actions(arm, c)
    act.go_photo()
    arm.stuck = True
    send = arm._send_script

    def refuse_stop(s):
        if s == STOP_SCRIPT:
            raise RuntimeError("ok=False")
        send(s)
    arm._send_script = refuse_stop
    with pytest.raises(RobotFault, match="StopAndClearBuffer"):
        act.push([9])


def test_script_error_reply_stops():
    c = cfg()
    arm = SimArm(c, 100)
    act = actions(arm, c)
    act.go_photo()
    replies = ["1 ERROR;1"]
    arm._script_error = lambda: replies.pop(0) if replies and len(arm.sent) > 2 else None
    with pytest.raises(RobotFault, match="refused a script"):
        act.push([9])


# ---- 12/15: face offset, never stacked with the accuracy test --------------------------------
def test_face_offset_moves_the_grip_toward_the_faces(monkeypatch):
    import robot.actions as ra
    monkeypatch.setattr(ra, "face_offset_conflict", lambda c, o: None)   # 12/15 test passed now
    c0, c2 = cfg(), cfg(pick__face_offset_mm=2.0)
    p0 = actions(FakeArm(c0, echo=False), c0)._pick_points(9, 0, 0.0)
    a2 = actions(FakeArm(c2, echo=False), c2)
    p2 = a2._pick_points(9, 0, 0.0)
    g0, g2 = p0[2], p2[2]
    d = [g2[0] - g0[0], g2[1] - g0[1]]
    assert math.hypot(*d) == pytest.approx(2.0, abs=1e-6)
    assert d[0] * a2.u[0] + d[1] * a2.u[1] == pytest.approx(0.0, abs=1e-6)   # across the row


def test_face_offset_refused_after_a_new_accuracy_test(tmp_path):
    from robot.actions import face_offset_conflict
    acc = tmp_path / "acc.json"
    acc.write_text(json.dumps(dict(passed=True, dry_run=False, date="2026-12-15",
                                   calib_id="x")), encoding="utf-8")
    d = copy.deepcopy(REAL)
    d["vision"]["top"]["accuracy_file"] = str(acc)
    c = Config(d, "t")
    assert "would stack" in face_offset_conflict(c, 2.0)
    assert face_offset_conflict(c, 0.0) is None
    acc.write_text(json.dumps(dict(passed=True, dry_run=False, date="2026-12-10")),
                   encoding="utf-8")
    assert face_offset_conflict(c, 2.0) is None            # the 12/10 test: no stacking yet
    assert "between -5 and 5" in face_offset_conflict(c, 9.0)


def test_overlay_configs_load():
    from common.config import Config as C
    import os
    root = os.path.dirname(DEFAULT_PATH)
    f2 = C.load(os.path.join(root, "mahjongmate_face2.json"))
    assert f2.get("pick.face_offset_mm", float) == 2.0
    assert f2.get("pick.release_z", float) == 130.0
    assert f2.get("vision.center_camera.source", str) == "file"
    assert C.load(DEFAULT_PATH).get("pick.face_offset_mm", float) == 0.0


def test_overlay_refuses_unknown_keys(tmp_path):
    import os
    (tmp_path / "base.json").write_text('{"a": {"b": 1}}', encoding="utf-8")
    (tmp_path / "o.json").write_text('{"_base": "base.json", "values": {"a.c": 2}}',
                                     encoding="utf-8")
    with pytest.raises(ConfigError, match="does not exist"):
        Config.load(str(tmp_path / "o.json"))
    (tmp_path / "o.json").write_text('{"_base": "base.json", "values": {"a.b": 2}}',
                                     encoding="utf-8")
    assert Config.load(str(tmp_path / "o.json")).get("a.b", int) == 2


def test_arrival_logs_the_largest_feedback_gap():
    """12/15: the largest gap between new FeedbackState messages of every wait is logged
    (12/14 logs had only counts; robot.feedback_stall_s 1.0 was checked by a bound)."""
    c = cfg()
    arm = SimArm(c, 100)
    act = actions(arm, c)
    act.go_photo()
    gaps = [d["max_gap_s"] for k, d in arm.notes if k == "arrived"]
    assert gaps and all(0.0 < g < 0.2 for g in gaps)      # SimArm: one message per 50 ms
