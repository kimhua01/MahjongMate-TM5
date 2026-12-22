"""One pick-and-tilt discard from hand position N to release spot K.

Built like tools/t1_8_queuetag.py: the same robot/arm.py checks, a dry run first,
type YES to move, results saved as JSON in data/lab_MMDD/. Uses
config/mahjongmate.json + config/lab_values.json + config/session_layout.json
(today's, see tools/session_setup.py). Near the tiles every move is a Line
(never a PTP / goto); the gripper goes through set_io.

  python3 tools/pick_test.py check                       values, heights, 17 positions; no ROS
  python3 tools/pick_test.py set robot.finger_length_mm 30.5
                                                         store a value measured at the robot
  python3 tools/pick_test.py set pick.tilt_flip 1        tilt the other way (0 = as configured)
  python3 tools/pick_test.py --dry-run pick --pos 9 --spot 2
                                                         print the TM scripts; nothing moves
  python3 tools/pick_test.py pick --pos 9 --spot 2       MOVES THE ARM (type YES first)
  python3 tools/pick_test.py speed 1                     speed step S1 (config speed_steps)
  python3 tools/pick_test.py --dry-run push --pos 9      fingertip push of one tile; nothing moves
  python3 tools/pick_test.py push --pos 9                MOVES THE ARM (type YES first)
  python3 tools/pick_test.py --dry-run reveal            fingertip reveal of positions 1..17
  python3 tools/pick_test.py reveal [--positions 1 2 3]  MOVES THE ARM (type YES first)
  python3 tools/pick_test.py snap --name faceup_1        TM camera image at the current pose
  python3 tools/pick_test.py --dry-run move X Y Z RX RY RZ
  python3 tools/pick_test.py move X Y Z RX RY RZ         MOVES THE ARM: one PTP, Z >= safe_z

pick: open, PTP above the tile at safe_z, Line down, close, Line up, Line to the
release spot at carry_z, tilt in the air, Line down to release_z, open, Line up,
PTP to the photo pose. The dry run prints the tilt direction (pick.tilt_flip,
release RX RY RZ, which way the tile top leans). The program asks nothing but the YES
(12/11): what the teammates saw goes into the record sheet; the program saves the rest.
Tile 17: the grip moves pick.free_side_shift_mm toward the free end (12/11: on 12/10 the
fingers were about 3 mm too near tile 16, which was lifted along once and moved the other times).
snap: sends only Vision_DoJob(job1) and waits until image_sub writes a new
latest.png (HW3 image_sub: ~/workspace2/team14_ws/hw3_data/latest.png), then
copies it to data/lab_MMDD/camera/NAME.png and prints the seconds it took.
Uncertain: whether job1 moves the arm to a pose stored in the vision job; the
first snap is done with a hand on the emergency stop.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from app import attention  # noqa: E402
from common import session_layout as sl  # noqa: E402
from common.config import DEFAULT_PATH, Config, ConfigError  # noqa: E402
from common.screen_log import Screen  # noqa: E402
from robot.actions import (Actions, CheckNeeded, flip_tilt, grip_turn_problem,  # noqa: E402
                           tip_angle_deg)
from robot import feedback as fb  # noqa: E402
from robot.arm import Arm, FakeArm, SafetyError  # noqa: E402
from robot.positions import (PositionError, SessionLayoutPositions,  # noqa: E402
                             choose_positions)
from tools.t1_8_queuetag import Recorder, Ros  # noqa: E402

IMAGE_DIR = os.path.join(os.path.expanduser("~"), "workspace2", "team14_ws", "hw3_data")

PICK_CHECKLIST = (
    "You ran the dry run first: python3 tools/pick_test.py --dry-run pick --pos N --spot K",
    "The arm is at the photo pose or higher than safe_z (the first move is a PTP).",
    "17 tiles stand in the guide boxes; the release spot is empty.",
    "Nothing else is in the arm's path (hands, cables, phone).",
    "One person has a hand on the emergency stop.",
)
PICK_CHECKLIST_CAMERA = (
    "You ran the dry run first (camera mode: --dry-run --top-image FILE pick ...).",
    "The arm is at the photo pose or higher than safe_z (the first move is a PTP to the top "
    "pose, Z 682).",
    "The 17 tiles stand touching where row_cam.py place said OK; the release spot is empty.",
    "Nothing else is in the arm's path (hands, cables, phone).",
    "One person has a hand on the emergency stop.",
)
PUSH_CHECKLIST_CAMERA = (
    "You ran the dry run first (camera mode: --dry-run --top-image FILE push ...).",
    "The arm is at the photo pose or higher than safe_z (the first move is a PTP to the top "
    "pose, Z 682).",
    "The tiles stand touching where row_cam.py place said OK, faces toward the webcam.",
    "Nothing lies on the table between the arm and the row.",
    "One person has a hand on the emergency stop.",
)
MOVE_CHECKLIST = (
    "You ran the dry run first: python3 tools/pick_test.py --dry-run move ...",
    "The arm is higher than safe_z now and nothing is between it and the target.",
    "One person has a hand on the emergency stop.",
)
PUSH_CHECKLIST = (
    "You ran the dry run first (same command with --dry-run) and read the push direction.",
    "The arm is at the photo pose or higher than safe_z (the first move is a PTP).",
    "The tiles to push stand in their guide boxes, face toward the webcam.",
    "Nothing lies on the table between the arm and the row (the fingertip moves sideways "
    "about 25 mm above the table, behind the standing tiles).",
    "One person has a hand on the emergency stop.",
)
ASK_NOTHING = ("The program asks nothing: please write what you saw in the record sheet "
               "(紀錄表).")


# this run: screen text, TM-camera look events, whether a record was saved (main)
_RUN = dict(screen=None, saved=0, looks=[], attention=[])


class LabRecorder(Recorder):
    def save(self, extra):
        """data/lab_MMDD/<prefix>_HHMMSS.json with the events, the TM-camera looks and the
        screen text of this run (12/09: nothing printed has to be copied by hand)."""
        folder = sl.data_dir()
        os.makedirs(folder, exist_ok=True)
        extra = dict(extra, events=self.events)
        if _RUN["looks"]:
            extra["camera_looks"] = list(_RUN["looks"])
        if _RUN["attention"]:
            extra["attention"] = list(_RUN["attention"])
        if _RUN["screen"] is not None:
            extra["screen"] = list(_RUN["screen"].lines)
        _RUN["saved"] += 1
        path = sl.write_new(os.path.join(folder, self.prefix), extra)
        print("\nSaved: %s  <- bring this file back" % path)
        return path


class LabRos(Ros):
    """Ros of t1_8_queuetag.py plus the gripper (set_io, as in HW3 send_script.py)."""

    def __init__(self, rec, wait_s):
        super().__init__(rec, wait_s)
        import tm_msgs.srv as srv
        self.SetIO = getattr(srv, "SetIO")
        self.io_name = self._find(self.services, "set_io")
        rec("names", set_io=self.io_name)
        if self.io_name is None:
            raise SystemExit("No set_io service found. Is the TM driver running?")
        self.io_cli = self.node.create_client(self.SetIO, self.io_name)
        if not self.io_cli.wait_for_service(timeout_sec=wait_s):
            raise SystemExit("set_io service not available after %.0f s" % wait_s)

    def image_source(self, topic):
        """TM-camera frames on this node (camera mode), as robot/tm5.TmDriver."""
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import Image
        from vision.hand_camera import RosImageSource
        return RosImageSource(self.node, topic, self.spin, Image, qos_profile_sensor_data)

    def set_io(self, state):
        req = self.SetIO.Request()
        req.module, req.type, req.pin, req.state = 1, 1, 0, float(state)
        res = self.call(self.io_cli, req, 5.0)
        ok = getattr(res, "ok", None) if res is not None else None
        fbw = getattr(self, "feedback", None)          # TCP pose when set_io is sent
        self.rec("set_io", state=state, reply=str(res), ok=ok,
                 feedback=None if fbw is None else fbw.latest())
        if res is None or ok is False:
            raise RuntimeError("set_io failed (reply %r)" % (res,))


class LabArm(Arm):
    def __init__(self, cfg, ros: LabRos):
        super().__init__(cfg)
        self.ros = ros

    def _send_script(self, script):
        self.ros.send(script)

    def _set_io(self, state):
        self.ros.set_io(state)

    def _sleep(self, seconds):
        self.ros.spin(seconds)

    def _wait_tag(self, tag, timeout_s, expected_s):
        return self.ros.wait_tag(tag, timeout_s, 0.5) is not None

    def _feedback(self):
        w = getattr(self.ros, "feedback", None)
        return (0, None) if w is None else (w.count, w.latest())

    def _note(self, kind, **data):
        self.ros.rec(kind, **data)


# ---- config ----------------------------------------------------------------------
def load_cfg(args, session: bool = True):
    base = Config.load(args.config)
    lab = sl.load_lab_values(args.lab_values)
    sess = None
    if session:
        sess = sl.load(args.session, require_today=not args.dry_run)
        if sess["date"] != sl.today():
            print("NOTE: %s is from %s (dry run only; a real run refuses it)"
                  % (args.session, sess["date"]))
    cfg = sl.merged_config(base, sess, lab)
    cfg.require(fb.KEYS)                    # project speed check before any YES
    return cfg, sess, lab


def speed_check(cfg, ros, rec):
    """Log the TMflow project speed (12/08); None if it is right (or not
    reported), else the reason to stop (robot/feedback.py). Nothing has moved yet."""
    ros.feedback = fb.make_watch(ros.node, ros.topics, cfg.get("robot.feedback_topic", str))
    try:
        fb.start_check(cfg, ros.feedback, ros.spin, rec)
    except fb.ProjectSpeedError as exc:
        rec("error", text=str(exc))
        return str(exc)
    return None


def camera_mode(cfg) -> bool:
    return cfg.get("layout.source", str) == "camera"


def row_positions(args, cfg, sess, arm=None, ros=None):
    """Hand-row positions. layout.source "coordinates" = guide A (session file); "camera"
    (guide-free) = a TM-camera look with every check, after the accuracy gate: the arm
    goes to vision.top.pose first (dry run: FakeArm + --top-image files)."""
    def camera(session_data):
        from app import row_camera as rcm
        try:
            return _camera(session_data, rcm)
        except rcm.CameraStop as exc:
            raise PositionError(str(exc))

    def _camera(session_data, rcm):
        from vision.center_camera import FileFrames
        if args.dry_run:
            if not getattr(args, "top_image", None):
                raise PositionError("camera mode: the dry run needs --top-image FILE (a TM "
                                    "top-view image of the row). Backup with guide A: %s"
                                    % rcm.SWITCH_TO_GUIDE)
            imgs = list(args.top_image)
            if imgs == ["last"]:
                imgs = [rcm.last_top_image()] * 3
                print("dry run: TM image %s" % os.path.relpath(imgs[0], sl.ROOT))
            src = FileFrames(imgs, "top images")
        else:
            src = rcm.tm_source(cfg, ros)
        rc = rcm.RowCamera(cfg, arm if arm is not None else FakeArm(cfg, echo=False), src,
                           log=lambda e: _RUN["looks"].append(dict(e, at=time.strftime(
                               "%H:%M:%S"))),
                           session=session_data,
                           folder=os.path.join(sl.data_dir(), "camera"),
                           ask=None if args.dry_run else attention.ask)
        try:
            return rcm.camera_positions(rc, cfg)
        except rcm.CameraStop as exc:
            raise PositionError(str(exc))
    pos, why = choose_positions(cfg, args.session, require_today=not args.dry_run,
                                session=sess, camera=camera)
    print("hand-row positions: %s" % why)
    return pos, why


def summary(act: Actions) -> dict:
    return dict(grip_axis=act.grip_axis, grip_rz=act.grip_rz, grip_height_mm=act.grip_h,
                grip_z=act.grip_z, hover_z=act.hover_z_pick(), lift_z=act.lift_z,
                carry_z=act.carry_z, min_carry_z=round(act.min_carry_z(), 1),
                release_z=act.release_z, min_release_z=round(act.min_release_z(), 1),
                body_gap_mm=round(act.body_gap(), 1), body_clearance_mm=act.body_clear,
                tilt_deg=round(act.tilt, 1),
                tilt_limit_deg=round(tip_angle_deg(act.tile_t, act.tile_h) + act.tilt_margin, 1),
                release_spots_xy=act.spots, safe_z=act.arm.safe_z, photo_pose=act.photo_pose,
                pitch_mm=round(act.pitch, 2), tilt=act.tilt_info())


def cmd_check(args) -> int:
    cfg, sess, lab = load_cfg(argparse.Namespace(**dict(vars(args), dry_run=True)))
    print("session %s, lab values: %s" % (sess["date"], ", ".join(sorted(lab)) or "none"))
    act = Actions(FakeArm(cfg, echo=False), cfg, need_push=False)
    for k, v in summary(act).items():
        print("  %-18s %s" % (k, v))
    print("OK: every pick and release point of positions 1..17 and spots 1..%d passes the "
          "workspace check" % len(act.spots))
    return 0


def cmd_set(args) -> int:
    if args.key in sl.SPEED_KEYS:
        raise ConfigError("%s is set only as a whole speed step: python3 tools/pick_test.py "
                          "speed 0 / 1 / 2 / 3" % args.key)
    value = args.values[0] if len(args.values) == 1 else list(args.values)
    value = sl.check_lab_value(args.key, value)
    old = store_lab_values(args, {args.key: value})[args.key]
    print("%s: %r -> %r  (saved %s)" % (args.key, old, value, args.lab_values))
    if args.key == "pick.grip_rz":
        warn = grip_rz_warning(args)
        if warn:
            print("WARNING: " + warn)
    try:
        cfg, _, _ = load_cfg(argparse.Namespace(**dict(vars(args), dry_run=True)))
        act = Actions(FakeArm(cfg, echo=False), cfg, need_push=False)
        print("pick values complete: lowest release_z %.1f, lowest carry_z %.1f"
              % (act.min_release_z(), act.min_carry_z()))
        if args.key == "pick.tilt_flip":
            print(act.tilt_text())
    except (ConfigError, SafetyError, sl.SessionError) as exc:
        print("still needed before a pick:\n%s" % exc)
    return 0


def cmd_speed(args) -> int:
    """Write one whole speed step (config speed_steps.S<N>) into the lab values."""
    base = Config.load(args.config)
    steps = base.get("speed_steps", dict)
    name = "S%d" % args.step
    if name not in steps:
        raise ConfigError("%s: speed_steps has no %s" % (base.source, name))
    step = steps[name]
    if sorted(step) != sorted(sl.SPEED_KEYS):
        raise ConfigError("speed_steps.%s must set exactly %s" % (name, ", ".join(sl.SPEED_KEYS)))
    values = {k: sl.check_lab_value(k, step[k]) for k in sl.SPEED_KEYS}
    cfg = sl.merged_config(base, None, dict(sl.load_lab_values(args.lab_values), **values))
    FakeArm(cfg, echo=False)                          # speed range checks of robot/arm.py
    old = store_lab_values(args, values, note="speed step %s" % name)
    print("speed step %s (saved %s):" % (name, args.lab_values))
    for k in sl.SPEED_KEYS:
        print("  %-24s %8s -> %s" % (k, old[k], values[k]))
    print("Next: the dry run of what you test, then one run with a hand on the emergency stop.")
    return 0


REVEAL_STEP_1215 = "S2"          # the speed step of game_221002 (12/15 22:10)
REVEAL_MAX_FAILURES = 3


def restore_reveal(args, why: str) -> None:
    """The reveal exactly as in game_221002 (12/15): level 0 and speed step S2."""
    step = Config.load(args.config).get("speed_steps", dict)[REVEAL_STEP_1215]
    values = {k: sl.check_lab_value(k, step[k]) for k in sl.SPEED_KEYS}
    values.update({"push.reveal_level": 0, "push.reveal_failures": 0})
    store_lab_values(args, values, note="reveal restored: %s" % why)
    cfg = sl.merged_config(Config.load(args.config), None, sl.load_lab_values(args.lab_values))
    print("攤牌速度已還原成 12/15 的值（%s）：推牌 %d mm/s，接近和回程 %.0f mm，推過 %.0f mm，直線 %d mm/s"
          % (why, cfg.get("robot.push_speed_mm_s", (int, float)),
             cfg.get("push.approach_mm", float), cfg.get("push.through_mm", float),
             cfg.get("robot.line_speed_mm_s", (int, float))))


def restore_after_fault(args, actions, exc) -> bool:
    """12/16: a controller or driver fault during a level 1 / 2 reveal -> back to
    the 12/15 values, no retry. Never raises (the program is stopping already)."""
    if not getattr(actions, "fast_running", False):
        return False
    try:
        restore_reveal(args, "fault: %s" % type(exc).__name__)
        return True
    except Exception as err:
        print("!!! 攤牌速度沒有還原（%r）：請執行 python3 tools/pick_test.py reveal-level 0" % err)
        return False


def cmd_reveal_level(args) -> int:
    """reveal-level 0 | 1 | 2 (12/15 values | 60 mm/s | 80 mm/s), or `fail` after a reveal in
    which a tile did not lie flat, was tilted, or a neighbour moved: 3 at one level -> 0."""
    lab = sl.load_lab_values(args.lab_values)
    cfg = sl.merged_config(Config.load(args.config), None, lab)
    now = cfg.get("push.reveal_level", int)
    if args.level == "0":
        restore_reveal(args, "reveal-level 0")
        return 0
    if args.level == "fail":
        if now == 0:
            print("現在是 12/15 的速度（level 0），不用記失敗。")
            return 0
        n = int(lab.get("push.reveal_failures", 0)) + 1
        if n >= REVEAL_MAX_FAILURES:
            restore_reveal(args, "level %d 失敗 %d 次" % (now, n))
        else:
            store_lab_values(args, {"push.reveal_failures": n}, note="level %d" % now)
            print("level %d 已記 %d 次失敗（%d 次就還原）。" % (now, n, REVEAL_MAX_FAILURES))
        return 0
    want = int(args.level)
    if want > now + 1:
        raise ConfigError("先測 level %d（現在是 level %d）：python3 tools/pick_test.py "
                          "reveal-level %d" % (now + 1, now, now + 1))
    v = cfg.get("push.reveal_levels", list)[want - 1]
    base = Config.load(args.config)
    new = sl.merged_config(base, sl.method_b_layout(base), dict(lab, **{"push.reveal_level": want}))
    Actions(FakeArm(new, echo=False), new, need_push=True, need_nod=False)       # checks first
    store_lab_values(args, {"push.reveal_level": want, "push.reveal_failures": 0},
                     note="reveal level %d" % want)
    print("攤牌 level %d：推牌 %d mm/s，接近和回程 %.0f mm。還原 12/15 的值："
          "python3 tools/pick_test.py reveal-level 0" % (want, v["push_speed_mm_s"],
                                                         v["approach_mm"]))
    return 0


def store_lab_values(args, values: dict, note: str = None) -> dict:
    """Write `values` into config/lab_values.json (+ a copy in data/lab_MMDD/); returns the
    old values."""
    data = {"_comment": "Values measured at the robot (tools/pick_test.py set). "
                        "Copy them into config/mahjongmate.json.",
            "values": {}, "history": []}
    if os.path.exists(args.lab_values):
        with open(args.lab_values, encoding="utf-8") as fp:
            data = json.load(fp)
    old = {}
    for key, value in values.items():
        old[key] = data["values"].get(key)
        data["values"][key] = value
        entry = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "key": key,
                 "old": old[key], "new": value}
        if note:
            entry["note"] = note
        data["history"].append(entry)
    tmp = args.lab_values + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fp:
        json.dump(data, fp, indent=1, ensure_ascii=False)
        fp.write("\n")
    os.replace(tmp, args.lab_values)
    copy = sl.write_new(os.path.join(sl.data_dir(), "lab_values"), data)
    print("copy: %s" % copy)
    return old


def grip_rz_warning(args):
    """The grip-RZ guard of robot/actions.py at once, without the other pick values."""
    cfg = sl.merged_config(Config.load(args.config), None, sl.load_lab_values(args.lab_values))
    rx, ry = cfg.get_vector("robot.tool_rx_ry", 2)
    rot = cfg.get_vector("pick.release_orientation", 3)
    if cfg.get("pick.tilt_flip", bool):
        rot = flip_tilt(*rot)
    return grip_turn_problem(rx, ry, cfg.get("pick.grip_rz", float), rot)


def _spot(act: Actions, k: int) -> int:
    if not 1 <= k <= len(act.spots):
        raise SystemExit("--spot must be 1..%d" % len(act.spots))
    return k - 1


def confirm(items) -> bool:
    print("Before you type YES, all of these must be true:")
    for i, item in enumerate(items, 1):
        print("  %d. %s" % (i, item))
    ok = attention.ask("Type YES to start: ").strip() == "YES"
    if ok:
        attention.started()
    return ok


def start_attention(cfg, args) -> None:
    """Real runs: the red block at a prompt and the live_view state file; a test tool does not
    clap and ignores keys typed before the prompt (12/11, app/attention.py). The events
    go into the result file ("attention")."""
    a = attention.Attention(
        cfg, "pick_test " + args.cmd, real=True, signal=False,
        log=lambda e: _RUN["attention"].append(dict(e, at=time.strftime("%H:%M:%S"))),
        state_path=os.path.join(sl.data_dir(), cfg.get("ui.state_file", str)))
    attention.install(a)
    a.start()


def standing_for(pos: int):
    """Standing tiles told to the grip shift (Actions.grip_shift). Tile 17: the whole row, so
    the grip moves toward the free end (12/11; nothing lies beyond tile 17 in a test).
    Other tiles: None = no shift, as tested on 12/10."""
    return range(1, 18) if pos == 17 else None


def pick_plan(args, cfg, pos):
    """All checks + the exact scripts of one pick on a FakeArm (printed)."""
    fake = FakeArm(cfg, echo=args.dry_run)
    act = Actions(fake, cfg, need_push=False, positions=pos)
    spot = _spot(act, args.spot)
    print("--- pick position %d -> release spot %d %s" % (args.pos, args.spot,
                                                         act.spots[spot]))
    if getattr(act, "row_turn_deg", 0.0):
        print("row measured %.1f deg from the guide-A row: grip RZ %.2f (pick.grip_rz + turn)"
              % (act.row_turn_deg, act.grip_rz))
    shift = act.grip_shift(args.pos, standing_for(args.pos))
    if shift:
        print("grip shifted %+.1f mm along the row, toward the free side (+ = toward the base)"
              % shift)
    act.pick_discard(args.pos, spot, standing=standing_for(args.pos))   # checks + scripts
    plan = list(fake.log)
    print(act.tilt_text())
    print("%d commands, about %.1f s" % (len(plan), fake.sim_time_s))
    return act, spot, plan


def cmd_pick(args) -> int:
    cfg, sess, lab = load_cfg(args)
    cam = camera_mode(cfg)
    if cam and not args.dry_run:
        # camera mode: the look needs the real arm, after YES; the values are checked now
        Actions(FakeArm(cfg, echo=False), cfg, need_push=False,
                positions=SessionLayoutPositions(args.session, True, data=sess))
        act, spot, plan, pos, why = None, None, [], None, None
        print("camera mode: after YES the arm goes to the top pose (Z %.0f), the TM camera "
              "finds the row, then the pick of position %d is checked and runs."
              % (cfg.get_vector("vision.top.pose", 6)[2], args.pos))
    else:
        pos, why = row_positions(args, cfg, sess)
        act, spot, plan = pick_plan(args, cfg, pos)
    if args.dry_run:
        return 0
    if cfg.get("robot.dry_run_only", bool):
        raise SafetyError("%s is marked dry_run_only (FAKE values): the real arm refuses it"
                          % args.config)
    checklist = PICK_CHECKLIST_CAMERA if cam else PICK_CHECKLIST
    start_attention(cfg, args)
    print("\nThis MOVES THE LEFT ARM (speed %d %%, Line %d mm/s, slow %d mm/s)."
          % (cfg.get("robot.speed_pct", int), cfg.get("robot.line_speed_mm_s", (int, float)),
             cfg.get("robot.push_speed_mm_s", (int, float))))
    if not confirm(checklist):
        print("Not started.")
        return 1
    rec = LabRecorder("pick_test")
    rec("checklist_confirmed", items=checklist)
    ros = LabRos(rec, 5.0)
    stop = speed_check(cfg, ros, rec)
    if stop:
        print("STOP: %s" % stop, file=sys.stderr)
        attention.stop("STOP: %s" % stop)
        rec.save(dict(test=rec.prefix, error=stop))
        ros.close()
        return 1
    error, t0 = None, time.time()
    try:
        arm = LabArm(cfg, ros)
        if cam:
            pos, why = row_positions(args, cfg, sess, arm=arm, ros=ros)   # look + checks
            act, spot, plan = pick_plan(args, cfg, pos)
            rec("camera_positions", why=why, xy=pos.xy())
        Actions(arm, cfg, need_push=False, positions=pos).pick_discard(
            args.pos, spot, standing=standing_for(args.pos))
        rec("motion_done", seconds=round(time.time() - t0, 1))
    except KeyboardInterrupt:
        error = "stopped with Ctrl+C"
    except Exception as exc:                          # record, then stop
        error = "%s: %s" % (type(exc).__name__, exc)
    finally:
        if error:
            rec("error", text=error)
            print("\nSTOPPED: %s" % error)
        rec.save(dict(test="pick_test", pos=args.pos, spot=args.spot, session=sess,
                      positions_source=None if pos is None else pos.source,
                      positions_why=why, lab_values=lab, config=cfg.source,
                      values=None if act is None else summary(act), plan=plan,
                      grip_shift_mm=(None if act is None else
                                     act.grip_shift(args.pos, standing_for(args.pos))),
                      seconds=round(time.time() - t0, 1), error=error))
        print(ASK_NOTHING)
        ros.close()
    return 0 if error is None else 2


def push_values(act: Actions) -> dict:
    along_row, along_push = act.push_footprint()
    return dict(direction_deg=act.push_deg, row_deg=round(act.row_deg, 2),
                push_rz=act.push_rz, push_turn_deg=round(act.push_turn_deg(), 1),
                fingertips_along_row_mm=along_row, fingertips_along_push_mm=along_push, push_z=act.push_z, approach_mm=act.approach,
                through_mm=act.through, hover_z=act.hover_z, low_path=act.low_path,
                line_speed_mm_s=act.arm.line_speed, push_speed_mm_s=act.slow)


def cmd_push(args) -> int:
    """Fingertip push of one tile (push) or of several / all (reveal), no offsets."""
    cfg, sess, lab = load_cfg(args)
    positions = [args.pos] if args.cmd == "push" else (args.positions or list(range(1, 18)))
    cam = camera_mode(cfg)
    if cam and not args.dry_run:
        Actions(FakeArm(cfg, echo=False), cfg, need_push=True, need_nod=False,
                positions=SessionLayoutPositions(args.session, True, data=sess))
        print("camera mode: after YES the arm goes to the top pose (Z %.0f), the TM camera "
              "finds the row once, then the %s of %s is checked and runs."
              % (cfg.get_vector("vision.top.pose", 6)[2], args.cmd, positions))
        return _push_real(args, cfg, sess, lab, positions, None, None, None, [])
    pos, why = row_positions(args, cfg, sess)
    act, v, plan = push_plan(args, cfg, pos, positions)
    if args.dry_run:
        return 0
    return _push_real(args, cfg, sess, lab, positions, pos, why, v, plan)


def reveal_fast(args, cfg):
    """The values of push.reveal_level 1 / 2 for `reveal`, else None (the 12/15 motion)."""
    level = cfg.get("push.reveal_level", int)
    if args.cmd != "reveal" or level == 0 or cfg.get("robot.wait_mode", str) != "arrive":
        return None
    return dict(cfg.get("push.reveal_levels", list)[level - 1], level=level)


def push_plan(args, cfg, pos, positions):
    fake = FakeArm(cfg, echo=args.dry_run)
    act = Actions(fake, cfg, need_push=True, need_nod=False, positions=pos)
    if getattr(act, "row_turn_deg", 0.0):
        print("row measured %.1f deg from the guide-A row: push direction and push RZ turned "
              "with it" % act.row_turn_deg)
    v = push_values(act)
    fast = reveal_fast(args, cfg)
    back = act.approach if fast is None else float(fast["approach_mm"])
    v.update(approach_mm=back, reveal_level=0 if fast is None else fast["level"],
             push_speed_mm_s=act.slow if fast is None else fast["push_speed_mm_s"])
    print("--- %s positions %s%s, push %d mm/s" % (
        args.cmd, positions, "" if args.cmd != "reveal" else ", level %d" % v["reveal_level"],
        v["push_speed_mm_s"]))
    print("push direction %.1f deg (row %.1f deg, angle %.1f deg), push_rz %.2f, push Z %.1f, "
          "approach %.1f mm, through %.1f mm, low_path %s"
          % (v["direction_deg"], v["row_deg"],
             abs((act.push_deg - act.row_deg + 180.0) % 360.0 - 180.0), v["push_rz"],
             v["push_z"], v["approach_mm"], v["through_mm"], v["low_path"]))
    print("fingertips at push_rz %.2f (%.1f deg from pick.grip_rz): %.1f mm along the row, "
          "%.1f mm along the push (tile %.1f mm wide)"
          % (v["push_rz"], v["push_turn_deg"], v["fingertips_along_row_mm"],
             v["fingertips_along_push_mm"], act.tile_w))
    for q in positions:
        (ax, ay, _, _, _, _), _, _, (tx, ty, _, _, _, _) = act._push_points(q, 0.0, back)
        cx, cy = act.centre_xy(q)
        print("  position %2d: centre (%.1f, %.1f), fingertip down at (%.1f, %.1f), push to "
              "(%.1f, %.1f)" % (q, cx, cy, ax, ay, tx, ty))
    act.go_photo()
    t0 = fake.sim_time_s
    fake.log.clear()
    run = act.reveal if args.cmd == "reveal" else act.push
    run(positions)                                    # all checks + the exact scripts
    plan = list(fake.log)
    print("%d commands, about %.1f s (from the photo pose back to it)"
          % (len(plan), fake.sim_time_s - t0))
    return act, v, plan


def _push_real(args, cfg, sess, lab, positions, pos, why, v, plan) -> int:
    cam = pos is None
    if cfg.get("robot.dry_run_only", bool):
        raise SafetyError("%s is marked dry_run_only (FAKE values): the real arm refuses it"
                          % args.config)
    checklist = PUSH_CHECKLIST_CAMERA if cam else PUSH_CHECKLIST
    start_attention(cfg, args)
    fast = reveal_fast(args, cfg)
    print("\nThis MOVES THE LEFT ARM (speed %d %%, Line %d mm/s, push %d mm/s%s)."
          % (cfg.get("robot.speed_pct", int), cfg.get("robot.line_speed_mm_s", (int, float)),
             cfg.get("robot.push_speed_mm_s", (int, float)) if fast is None
             else fast["push_speed_mm_s"], "" if fast is None else ", reveal level %d" % fast["level"]))
    if not confirm(checklist):
        print("Not started.")
        return 1
    rec = LabRecorder(args.cmd + "_test")
    rec("checklist_confirmed", items=checklist)
    ros = LabRos(rec, 5.0)
    stop = speed_check(cfg, ros, rec)
    if stop:
        print("STOP: %s" % stop, file=sys.stderr)
        attention.stop("STOP: %s" % stop)
        rec.save(dict(test=rec.prefix, error=stop))
        ros.close()
        return 1
    error, t0, real = None, time.time(), None
    try:
        arm = LabArm(cfg, ros)
        if cam:
            pos, why = row_positions(args, cfg, sess, arm=arm, ros=ros)   # look + checks
            _, v, plan = push_plan(args, cfg, pos, positions)
            rec("camera_positions", why=why, xy=pos.xy())
        real = Actions(arm, cfg, need_push=True, need_nod=False, positions=pos)
        real.go_photo()
        t1 = time.time()
        (real.reveal if args.cmd == "reveal" else real.push)(positions)
        rec("motion_done", seconds=round(time.time() - t1, 1))
    except KeyboardInterrupt:
        error = "stopped with Ctrl+C"
    except Exception as exc:                          # record, then stop
        error = "%s: %s" % (type(exc).__name__, exc)
        restore_after_fault(args, real, exc)
    finally:
        if error:
            rec("error", text=error)
            print("\nSTOPPED: %s" % error)
        rec.save(dict(test=args.cmd + "_test", positions=positions, session=sess,
                      positions_source=None if pos is None else pos.source,
                      positions_why=why, lab_values=lab, config=cfg.source, values=v, plan=plan,
                      seconds=round(time.time() - t0, 1), error=error))
        print(ASK_NOTHING)
        ros.close()
    return 0 if error is None else 2


def cmd_move(args) -> int:
    cfg, _, _ = load_cfg(args, session=False)
    pose = [float(v) for v in args.pose]
    fake = FakeArm(cfg, echo=True)
    fake.ptp(pose)                                    # workspace, min / max z, Z >= safe_z
    if args.dry_run:
        return 0
    start_attention(cfg, args)
    if not confirm(MOVE_CHECKLIST):
        print("Not started.")
        return 1
    rec = LabRecorder("move")
    ros = Ros(rec, 5.0)
    stop = speed_check(cfg, ros, rec)
    if stop:
        print("STOP: %s" % stop, file=sys.stderr)
        attention.stop("STOP: %s" % stop)
        rec.save(dict(test="move", pose=pose, error=stop))
        ros.close()
        return 1
    try:
        LabArmNoGrip(cfg, ros).ptp(pose)
    finally:
        rec.save(dict(test="move", pose=pose, config=cfg.source))
        ros.close()
    return 0


class LabArmNoGrip(LabArm):
    def _set_io(self, state):
        raise RuntimeError("move does not use the gripper")


def cmd_snap(args) -> int:
    out_dir = os.path.join(sl.data_dir(), "camera")
    out = os.path.join(out_dir, args.name + ".png")
    if os.path.exists(out):
        print("STOP: %s exists; use another --name" % out, file=sys.stderr)
        return 1
    src = os.path.join(args.image_dir, "latest.png")
    if args.dry_run:
        print("[script] Vision_DoJob(job1)\nthen wait for a new %s -> %s" % (src, out))
        return 0
    rec = LabRecorder("snap")
    ros = Ros(rec, 5.0)
    try:
        t0 = time.time()
        ros.send("Vision_DoJob(job1)")
        got = wait_new_file(src, t0, args.timeout, ros.spin)
        rec("image", path=src, after_s=None if got is None else round(got, 2))
        if got is None:
            print("STOP: no new %s after %.0f s. Are image_talker (terminal 3) and image_sub "
                  "(terminal 4) running?" % (src, args.timeout), file=sys.stderr)
            return 1
        os.makedirs(out_dir, exist_ok=True)
        shutil.copyfile(src, out)
        print("saved %s  (image after %.2f s)" % (out, got))
    finally:
        rec.save(dict(test="snap", name=args.name, out=out))
        ros.close()
    return 0


def wait_new_file(path, t0, timeout, spin):
    """Seconds until `path` is newer than t0 and stops growing; None on timeout."""
    last = None
    while time.time() - t0 < timeout:
        spin(0.1)
        if os.path.exists(path) and os.path.getmtime(path) > t0:
            size = os.path.getsize(path)
            if size > 0 and size == last:
                return os.path.getmtime(path) - t0
            last = size
    return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--config", default=DEFAULT_PATH)
    ap.add_argument("--session", default=sl.SESSION_PATH)
    ap.add_argument("--lab-values", default=sl.LAB_VALUES_PATH)
    ap.add_argument("--top-image", action="append",
                    help="camera mode, dry run: a TM top-view image of the row")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check")
    s = sub.add_parser("set")
    s.add_argument("key", choices=sorted(sl.LAB_KEYS))
    s.add_argument("values", nargs="+", type=float, help="number(s); a switch takes 0 or 1")
    sp = sub.add_parser("speed")
    sp.add_argument("step", type=int, choices=(0, 1, 2, 3))
    rl_ = sub.add_parser("reveal-level", help="0 = the 12/15 values, 1 = 60 mm/s, 2 = 80 mm/s, "
                                              "fail = count a failed reveal")
    rl_.add_argument("level", choices=("0", "1", "2", "fail"))
    pu = sub.add_parser("push")
    pu.add_argument("--pos", type=int, required=True)
    rv = sub.add_parser("reveal")
    rv.add_argument("--positions", type=int, nargs="+", help="default: 1..17")
    p = sub.add_parser("pick")
    p.add_argument("--pos", type=int, required=True)
    p.add_argument("--spot", type=int, required=True, help="release spot 1..3")
    m = sub.add_parser("move")
    m.add_argument("pose", nargs=6, type=float, metavar="X/Y/Z/RX/RY/RZ")
    n = sub.add_parser("snap")
    n.add_argument("--name", required=True)
    n.add_argument("--image-dir", default=IMAGE_DIR)
    n.add_argument("--timeout", type=float, default=15.0)
    args = ap.parse_args(argv)
    cmds = {"check": cmd_check, "set": cmd_set, "speed": cmd_speed, "pick": cmd_pick,
            "push": cmd_push, "reveal": cmd_push, "move": cmd_move, "snap": cmd_snap,
            "reveal-level": cmd_reveal_level}
    with Screen() as scr:
        _RUN.update(screen=scr, saved=0, looks=[], attention=[])
        code, error = 1, None
        try:
            code = cmds[args.cmd](args)
        except (ConfigError, SafetyError, CheckNeeded, sl.SessionError, PositionError,
                ValueError) as exc:
            print("STOP (nothing moved): %s" % exc, file=sys.stderr)
            error = str(exc)
            attention.stop("STOP (nothing moved): %s" % exc)
        except KeyboardInterrupt:
            print("stopped with Ctrl+C")
            error = "stopped with Ctrl+C"
        except SystemExit as exc:
            error, code = str(exc), 1
            print(exc)
        finally:
            # check, dry runs, stops before the YES: one record of what the screen showed
            # (set / speed write the lab-values copy with its history instead)
            if not _RUN["saved"] and args.cmd not in ("set", "speed", "reveal-level"):
                name = "pick_test_%s%s" % (args.cmd, "_dry" if args.dry_run else "")
                LabRecorder(name).save(dict(test=args.cmd, dry_run=args.dry_run,
                                            argv=list(argv) if argv is not None else sys.argv[1:],
                                            exit_code=code, error=error))
            _RUN.update(screen=None, looks=[], attention=[])
            a = attention.current()
            if a is not None:
                a.close()
            attention.install(None)
    return code


if __name__ == "__main__":
    sys.exit(main())
