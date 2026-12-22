"""Guide-free hand row (12/08): setup check, placement, accuracy test, mode switch.

  python3 tools/row_cam.py status                 calibration, accuracy test, mode; no ROS
  python3 tools/row_cam.py --dry-run setup --top-image T.png --center-image C.png \\
          --webcam-image W.png                     the setup check on image files
  python3 tools/row_cam.py setup                  MOVES THE ARM (top pose, photo pose only):
                                                  TM camera + webcam, outlined images, PASS/FAIL
  python3 tools/row_cam.py place                  MOVES THE ARM (top / photo pose only): how to
                                                  move the row, again after Enter, until OK
  python3 tools/row_cam.py accuracy               MOVES THE ARM down to 5 mm above tile tops:
                                                  the one-time accuracy test (lab B)
                                                  12/15: move the arm with keys, no TMflow
                                                  Stop: a 0.5 / a -2 (along the row, + = toward
                                                  tile 17), c 0.5 / c -2 (across, + = toward the
                                                  webcam), ok = the fingertip is on the centre
  python3 tools/row_cam.py accuracy --offset      the same if TMflow jogging is blocked: no
                                                  jog, type ALONG ACROSS from a ruler
  python3 tools/row_cam.py look                   MOVES THE ARM (top pose): one look + checks
  python3 tools/row_cam.py mode guide             backup: positions from guide A (coordinates)
  python3 tools/row_cam.py mode camera            main mode again (guide-free)

Nothing moves before the teammate types YES (real runs). setup / place / look move the arm
only between vision.top.pose and robot.photo_pose (PTP, Z 682). accuracy lowers the arm with
Line to vision.top.free.accuracy_hover_z above one tile at a time; the teammate jogs to the
tile-top centre in TMflow and types X Y Z. Every result is saved in data/lab_MMDD/.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from app import attention  # noqa: E402
from app import row_camera as rcm  # noqa: E402
from common import session_layout as sl  # noqa: E402
from common.screen_log import Screen  # noqa: E402
from common.config import DEFAULT_PATH, Config, ConfigError  # noqa: E402
from robot.arm import FakeArm, SafetyError  # noqa: E402
from vision import row_locate as rl  # noqa: E402
from vision.center_camera import FileFrames  # noqa: E402
from vision.hand_camera import CameraError, HandCamera  # noqa: E402

MOVE_CHECKLIST = (
    "The arm is at the photo pose or higher than safe_z (the first move is a PTP at Z 682).",
    "Nothing stands higher than the tiles under the arm's path (hands, cables, phone).",
    "Nobody puts hands or objects on the table behind the row (the webcam looks through).",
    "One person has a hand on the emergency stop.",
)
ACCURACY_CHECKLIST = MOVE_CHECKLIST + (
    "The 17 tiles stand pushed together, no gaps (placement said OK); nobody touches them now.",
    "The arm will go down to 5 mm above one tile top at a time; then you jog it in TMflow.",
)
OFFSET_CHECKLIST = MOVE_CHECKLIST + (
    "The 17 tiles stand pushed together, no gaps (placement said OK); nobody touches them now.",
    "The arm will go down to 5 mm above one tile top at a time and STAY there; you measure "
    "with a ruler from the fingertip centre to the tile-top centre (no jog).",
)


# ---- small helpers ----------------------------------------------------------------------
def ask(prompt: str) -> str:
    """input() with the red block (app/attention.py); no clap in test tools (12/11)."""
    return attention.ask(prompt)


def load(args):
    base = Config.load(args.config)
    lab = sl.load_lab_values(args.lab_values)
    cfg = sl.merged_config(base, None, lab)
    return cfg


def files(pattern):
    if not pattern:
        return []
    out = []
    for p in pattern:
        hits = sorted(glob.glob(p))
        out += hits if hits else [p]
    return out


class Run:
    """Arm, TM-camera source and webcam for one command (dry run: FakeArm + image files)."""

    def __init__(self, args, cfg: Config, checklist, rec: dict):
        self.args, self.cfg, self.rec = args, cfg, rec
        _RUN["rec"] = rec                    # saved by main() if the command stops early
        self.driver = None
        self.events = rec.setdefault("events", [])
        self.photo_pose = cfg.get_vector("robot.photo_pose", 6)
        # test tool (12/11): the red block once, no clap, no sound, early keys ignored
        attn = attention.Attention(
            cfg, "row_cam " + args.cmd, log=self.log, real=not args.dry_run, signal=False,
            state_path=None if args.dry_run else os.path.join(
                sl.data_dir(), cfg.get("ui.state_file", str)))
        attention.install(attn)
        attn.start()
        if args.dry_run:
            self.arm = FakeArm(cfg, echo=True)
            attention.set_arm(self.arm)
            self.top = FileFrames(files(args.top_image), "top images")
            self.center = FileFrames(files(args.center_image), "center images")
            self.web = FileFrames(files(args.webcam_image), "webcam images")
            self.hand = None
            return
        if cfg.get("robot.dry_run_only", bool):
            raise SafetyError("%s is marked dry_run_only (FAKE values)" % cfg.source)
        FakeArm(cfg, echo=False)                            # every robot value checked first
        from robot import feedback as fb
        cfg.require(fb.KEYS)
        print("This MOVES THE LEFT ARM. Before you type YES, all of these must be true:")
        for i, item in enumerate(checklist, 1):
            print("  %d. %s" % (i, item))
        if ask("Type YES to start: ").strip() != "YES":
            raise SystemExit("Not started.")
        attention.started()
        from robot.tm5 import TM5Arm, TmDriver
        self.driver = TmDriver(log=lambda kind, **d: self.events.append(dict(kind=kind, **d)))
        fb.start_check(cfg, self.driver.watch_feedback(cfg.get("robot.feedback_topic", str)),
                       self.driver.spin, lambda kind, **d: self.events.append(dict(kind=kind,
                                                                                   **d)))
        self.arm = TM5Arm(cfg, self.driver)
        attention.set_arm(self.arm)
        self.top = self.center = rcm.tm_source(cfg, self.driver)
        src = (self.driver.image_source(cfg.get("vision.hand_camera.ros_topic", str))
               if cfg.get("vision.hand_camera.source", str) == "ros" else None)
        self.hand = HandCamera(cfg, ros_source=src)

    def log(self, entry: dict) -> None:
        self.events.append(dict(entry, t=time.strftime("%H:%M:%S")))

    def row_camera(self, session=None) -> rcm.RowCamera:
        return rcm.RowCamera(self.cfg, self.arm, self.top, log=self.log,
                             folder=os.path.join(sl.data_dir(), "camera"), session=session,
                             ask=None if self.args.dry_run else ask)

    def to_photo(self) -> None:
        if self.arm.pose is None or any(abs(a - b) > 0.01 for a, b in
                                        zip(self.arm.pose, self.photo_pose)):
            self.arm.ptp(self.photo_pose)

    def center_image(self):
        self.to_photo()
        t = self.center.clock()
        self.arm.trigger_photo()
        img, _, _ = self.center.frame_after(t, 15.0)
        return img

    def webcam_image(self):
        self.to_photo()
        if self.hand is None:
            img, _, _ = self.web.frame_after(0.0, 1.0)
            return img
        return self.hand.grab(self.arm.pose, self.photo_pose)

    def close(self) -> None:
        if self.hand is not None:
            self.hand.close()
        if self.driver is not None:
            self.driver.close()


def save_image(img, tag: str) -> str:
    folder = os.path.join(sl.data_dir(), "camera" if not tag.startswith("webcam") else "webcam")
    os.makedirs(folder, exist_ok=True)
    stem = os.path.join(folder, "%s_%s" % (tag, time.strftime("%H%M%S")))
    path, k = stem + ".jpg", 1
    while os.path.exists(path):
        k += 1
        path = "%s_%d.jpg" % (stem, k)
    cv2.imwrite(path, img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return path


# the screen text of this run and whether a record was saved (main)
_RUN = dict(screen=None, saved=0, rec=None)


def save_record(rec: dict, name: str) -> str:
    """data/lab_MMDD/row_cam_<name>_HHMMSS.json, with the screen text of this run (12/09:
    nothing the program prints has to be copied by hand)."""
    folder = sl.data_dir()
    os.makedirs(folder, exist_ok=True)
    if _RUN["screen"] is not None:
        rec = dict(rec, screen=list(_RUN["screen"].lines))
    _RUN["saved"] += 1
    path = sl.write_new(os.path.join(folder, "row_cam_" + name), rec)
    print("Saved: %s  <- bring this file back" % os.path.relpath(path, sl.ROOT))
    return path


def _jsonable(x):
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    return x


# ---- status / mode ----------------------------------------------------------------------
def cmd_status(args) -> int:
    cfg = load(args)
    print("mode (layout.source): %s" % cfg.get("layout.source", str))
    try:
        cal = rcm.load_calib(cfg)
    except rcm.CameraStop as exc:
        print("calibration: %s" % exc)
        return 1
    est = cal.data.get("estimated") or []
    print("calibration: %s (made %s %s), estimated: %s" % (cal.calib_id, cal.data.get("date"),
                                                           cal.data.get("made_at"),
                                                           ", ".join(est) or "none"))
    ok, why = rcm.descend_gate(cfg, cal)
    print("camera picks / pushes: %s (%s)" % ("allowed" if ok else "NOT YET", why))
    return 0


def cmd_mode(args) -> int:
    from tools.pick_test import store_lab_values
    value = "coordinates" if args.which == "guide" else "camera"
    old = store_lab_values(args, {"layout.source": value},
                           note="row_cam.py mode %s" % args.which)["layout.source"]
    rec = dict(test="mode", which=args.which, layout_source=value, old=old,
               at=time.strftime("%H:%M:%S"))
    save_record(rec, "mode")
    if value == "coordinates":
        print("BACKUP MODE: hand-row positions now come from guide A (%s).\n"
              "Lay guide A, then: python3 tools/session_setup.py auto (today's row = guide A).\n"
              "Back to the camera: python3 tools/row_cam.py mode camera" % rcm.GUIDE_TEXT)
    else:
        print("CAMERA MODE (guide-free): positions from the TM camera before every pick / push.")
    return 0


# ---- setup check ------------------------------------------------------------------------
def cmd_setup(args) -> int:
    cfg = load(args)
    rec = dict(test="setup", dry_run=args.dry_run, config=cfg.source)
    run = Run(args, cfg, MOVE_CHECKLIST, rec)
    fails = []
    try:
        rc = run.row_camera()
        rec["calib_id"] = rc.cal0.calib_id
        # 1. TM top view (up to `looks` images)
        res = None
        try:
            res = rc.look(expected=None, tag="setup_top")
        except rcm.CameraStop as exc:
            fails.append("TM camera row: %s" % str(exc).split("\n")[0])
        img_top = rc.last_image
        if res is not None:
            rec["top"] = res.summary()
            if getattr(args, "count", None) and args.count != res.count():
                fails.append("Expected %d standing tiles for setup, got %d" % (args.count, res.count()))
            print("TM camera: %d tiles at slots %s, row %.1f deg, scale x%.4f"
                  % (res.count(), rl._ranges(res.standing()), res.row_deg, res.scale_factor))
            if res.standing() not in (list(range(1, 17)), list(range(1, 18))):
                fails.append("TM camera sees %d tiles at %s, the game starts with 16 (17 for "
                             "the dealer) side by side" % (res.count(),
                                                           rl._ranges(res.standing())))
        if img_top is not None and res is not None and not fails:
            rec["top_ok"] = rcm.save_top_ok(img_top)
        if img_top is not None:
            rec["top_image_raw"] = save_image(img_top, "setup_top_raw")
            out = (rl.draw(img_top, rc.cal, res, rc.tile_w, rc.tile_t, rc.tile_h, not fails)
                   if res is not None else img_top)
            rec["top_image"] = save_image(out, "setup_top")
        # 2. center area at the photo pose (outline PREDICTED from the top-pose calibration)
        img_c = run.center_image()
        corners = cfg.get("layout.center_corners_xy", list)
        px = rcm.photo_pose_pixels(rc.cal0, rc.pose, run.photo_pose, corners, h=0.0)
        h, w = img_c.shape[:2]
        inside = all(0 <= u < w and 0 <= v < h for u, v in px)
        out = img_c.copy()
        cv2.polylines(out, [px.astype(np.int32).reshape(-1, 1, 2)], True, (0, 200, 255), 4)
        cv2.putText(out, "center area (predicted, not measured)", (30, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 200, 255), 3)
        rec["center_image"] = save_image(out, "setup_center")
        rec["center_outline_px"] = px.round(1).tolist()
        if not inside:
            fails.append("the predicted center-area outline leaves the TM image at the photo "
                         "pose (check the image)")
        # 3. webcam: the 17 faces, saved as today's webcam points
        img_w = run.webcam_image()
        raw = save_image(img_w, "webcam_setup_raw")
        n = 16 if res is not None and res.count() == 16 else 17
        pts, text = rcm.save_webcam_faces(cfg, args.session, img_w, raw, args.dry_run, n)
        print(text)
        rec["webcam"] = dict(text=text, points=pts, raw=raw)
        if pts is None:
            fails.append(text)
        rec["webcam_image"] = save_image(rcm.draw_webcam(img_w, pts, pts is not None),
                                         "webcam_setup")
        # 4. counts: the webcam search above only passes for as many faces as the TM camera saw
    except (CameraError, ValueError) as exc:
        fails.append("%s: %s" % (type(exc).__name__, exc))
    finally:
        run.close()
    rec["fails"] = fails
    rec["result"] = "PASS" if not fails else "FAIL"
    print("\nSETUP CHECK: %s" % rec["result"])
    for f in fails:
        print("  - %s" % f)
    if fails:
        print("If the TM camera part cannot be fixed (light, row), use the backup:\n  %s"
              % rcm.SWITCH_TO_GUIDE)
    save_record(_jsonable(rec), "setup")
    return 0 if not fails else 1


# ---- placement --------------------------------------------------------------------------
def cmd_place(args) -> int:
    cfg = load(args)
    rec = dict(test="place", dry_run=args.dry_run, config=cfg.source, looks=[])
    run = Run(args, cfg, MOVE_CHECKLIST, rec)
    lim = rcm.free_cfg(cfg)
    code = 1
    try:
        rc = run.row_camera()
        # 12/09 15:52: one rule before and after the accuracy test; only the reference
        # row changes (guide A before, the tested tiles after)
        tested = rcm.tested_area(cfg, rc.cal0) if rc.scale_fixed else None
        rec["placement_reference"] = "tested tiles" if tested else "guide-A row"
        loose_seen = False
        while True:
            res, probs, img = rc.look_once(expected=None, tag="place", allow_scale=loose_seen)
            entry = dict(problems=probs)
            if res is not None and res.info.get("loose"):
                loose_seen = True                     # next look may correct the scale
                print(">>> %s (push the tiles together) <<<" % rl.PUSH_TOGETHER)
            if res is None:
                print("TM camera: %s" % "; ".join(probs))
                print("TM 相機找不到整排牌：請把 16 或 17 張牌大約擺回 12/07 導引紙 A 的地方"
                      "（牌 1 離機器人底座最遠），互相貼緊")
                ok = False
            else:
                ok, lines, detail = rcm.placement_advice(res, cfg, lim, tested, rc.cal,
                                                         img.shape)
                entry.update(summary=res.summary(), advice=lines, detail=detail, ok=ok)
                for ln in lines:
                    print(ln)
                # angle / reach / distance are part of the placement rule above
                position = set(rl.check_position(res, lim, rcm.nominal_deg(cfg), rc.reach,
                                                 rcm.tested_area(cfg, rc.cal0)))
                other = [p for p in probs if p not in position and "expected" not in p
                         and rl.PUSH_TOGETHER not in p]
                if other:
                    print("checks: %s" % "; ".join(other))
                ok = ok and not other
            pts = None
            if ok:
                img_w = run.webcam_image()
                raw = save_image(img_w, "webcam_place_raw")
                pts, text = rcm.save_webcam_faces(cfg, args.session, img_w, raw, args.dry_run,
                                                  res.count())
                entry["webcam"] = text
                print(text)
                ok = pts is not None
            rec["looks"].append(entry)
            if ok:
                raw = rcm.save_top_ok(img)
                entry["top_ok"] = raw
                print("OK: the row is placed. Do not touch the tiles now.")
                print("dry runs can use this image: --top-image last  (%s)"
                      % os.path.relpath(raw, sl.ROOT))
                code = 0
                break
            try:
                more = ask("照上面移好、手離開後按 Enter（q = 停止）：").strip()
            except EOFError:
                more = "q"
            if more.lower() == "q":
                break
    except (CameraError, rcm.CameraStop) as exc:
        print("STOP: %s" % exc)
        rec["error"] = str(exc)
        attention.stop("STOP: %s" % exc)
    finally:
        run.close()
    save_record(_jsonable(rec), "place")
    return code


# ---- one look ---------------------------------------------------------------------------
def cmd_look(args) -> int:
    cfg = load(args)
    rec = dict(test="look", dry_run=args.dry_run, config=cfg.source)
    run = Run(args, cfg, MOVE_CHECKLIST, rec)
    try:
        rc = run.row_camera()
        res = rc.look(expected=None, tag="look")
        rec["summary"] = res.summary()
        print("OK: %d tiles at %s, scale x%.4f" % (res.count(), rl._ranges(res.standing()),
                                                   res.scale_factor))
        for k, (x, y) in enumerate(res.centres_xy, 1):
            print("  %2d  %7.2f  %7.2f%s" % (k, x, y, "" if res.occupied[k - 1] else "  empty"))
        code = 0
    except rcm.CameraStop as exc:
        print("STOP: %s" % exc)
        rec["error"] = str(exc)
        attention.stop("STOP: %s" % exc)
        code = 1
    finally:
        run.close()
    save_record(_jsonable(rec), "look")
    return code


# ---- accuracy test ----------------------------------------------------------------------
def _refused(log, prompt: str, raw: str, why: str) -> None:
    print("  " + why)
    if log is not None:
        log(dict(event="input_refused", prompt=prompt.strip(), typed=raw, why=why))


SAME_AS_CAMERA_MM = 0.05


def read_xyz(prompt: str, near, tol: float, zmin: float, zmax: float, log=None):
    """`near` = where the camera sees the tile. The typed X Y may not be that point itself
    (12/11: on 12/10 all five typed points were the camera's own numbers, so the
    test measured nothing). X Y Z typed from TMflow; asks again when it cannot be the tile
    asked for (each refused input is logged). "r" = TMflow does not let us jog: use the ruler
    from now on; "q" = stop (both returned as the string)."""
    while True:
        raw = ask(prompt).strip()
        if raw.lower() in ("r", "q"):
            return raw.lower()
        txt = raw.replace(",", " ").split()
        try:
            x, y, z = (float(v) for v in txt[:3])
            if len(txt) < 3:
                raise ValueError
        except ValueError:
            _refused(log, prompt, raw, "type three numbers: X Y Z (as TMflow shows them)")
            continue
        d = math.dist((x, y), near)
        if d > tol:
            _refused(log, prompt, raw, "that is %.0f mm from where the camera sees this tile "
                     "(max %.0f): is it the right tile? Type again." % (d, tol))
            continue
        if d <= SAME_AS_CAMERA_MM:
            _refused(log, prompt, raw, "these are the camera's own numbers (printed above), so "
                     "they measure nothing. Jog until the fingertip is over the centre of the "
                     "tile top and type what TMflow shows then. Cannot jog, or the fingertip "
                     "is already over the centre: type r (ruler).")
            continue
        if not zmin <= z <= zmax:
            _refused(log, prompt, raw, "Z %.1f is outside %.0f..%.0f: type again"
                     % (z, zmin, zmax))
            continue
        return x, y, z


NUDGE_MAX_STEP_MM = 2.0          # one key move
NUDGE_MAX_TOTAL_MM = 15.0        # from the camera point (the real tile was 4 mm away, 12/14)


def jog_by_keys(arm, tile, cam_xy, rest, hover_z, u_row, n_face, speed, log=None,
                xyz_check=None):
    """On 12/14 the teammates pressed Stop in TMflow to jog, and the next
    send_script was refused. Now the program itself moves the arm at hover_z:
      a 0.5   along the row by +0.5 mm (+ = toward tile 17 / the base), a -2 the other way
      c 0.5   across the row (+ = toward the webcam / the tile faces)
      ok      the fingertip centre is over the tile-top centre: this point is the answer
      X Y Z   typed from TMflow (as before), r = ruler method, q = stop
    Every key move is one slow Line (workspace checked), at most 2 mm, at most 15 mm in total.
    ok without any move is refused (it would be the camera's own point, 12/11)."""
    along = across = 0.0
    prompt = "tile %d  a MM / c MM / ok (X Y Z, r = ruler, q = stop): " % tile
    while True:
        raw = ask(prompt).strip()
        low = raw.lower()
        if low in ("r", "q"):
            return low
        if low == "ok":
            if along == 0.0 and across == 0.0:
                _refused(log, prompt, raw, "no key move yet: that is the camera's own point, "
                         "it measures nothing. Move with a / c until the fingertip is over the "
                         "centre. If it already is: type r (ruler, 0 0 is allowed there).")
                continue
            t = np.asarray(cam_xy) + along * u_row + across * n_face
            if log is not None:
                log(dict(event="accuracy_nudge_ok", tile=tile, along=along, across=across))
            return (float(t[0]), float(t[1]), hover_z)
        txt = low.split()
        if len(txt) == 2 and txt[0] in ("a", "c"):
            try:
                mm = float(txt[1])
            except ValueError:
                mm = float("nan")
            if not (math.isfinite(mm) and 0.0 < abs(mm) <= NUDGE_MAX_STEP_MM):
                _refused(log, prompt, raw, "one move is 0.1 .. %.0f mm, e.g. a 0.5 or c -2"
                         % NUDGE_MAX_STEP_MM)
                continue
            na, nc = along + (mm if txt[0] == "a" else 0.0), across + (mm if txt[0] == "c" else 0.0)
            if math.hypot(na, nc) > NUDGE_MAX_TOTAL_MM:
                _refused(log, prompt, raw, "more than %.0f mm from the camera point: is it the "
                         "right tile?" % NUDGE_MAX_TOTAL_MM)
                continue
            along, across = round(na, 3), round(nc, 3)
            t = np.asarray(cam_xy) + along * u_row + across * n_face
            arm.line([float(t[0]), float(t[1]), hover_z] + list(rest), speed)
            print("  moved: along %+.1f mm, across %+.1f mm from the camera point" % (along,
                                                                                     across))
            if log is not None:
                log(dict(event="accuracy_nudge", tile=tile, along=along, across=across))
            continue
        if xyz_check is not None and len(raw.replace(",", " ").split()) >= 3:
            got = xyz_check(raw)
            if isinstance(got, tuple):
                return got
            _refused(log, prompt, raw, got)
            continue
        _refused(log, prompt, raw, "type a 0.5 / a -0.5 / c 2 / c -2 (mm), ok, r or q")


def check_xyz(raw: str, near, tol: float, zmin: float, zmax: float):
    """(x, y, z) of a typed TMflow pose, or why it is refused (the rules of read_xyz)."""
    txt = raw.replace(",", " ").split()
    try:
        x, y, z = (float(v) for v in txt[:3])
    except ValueError:
        return "type three numbers: X Y Z (as TMflow shows them)"
    d = math.dist((x, y), near)
    if d > tol:
        return ("that is %.0f mm from where the camera sees this tile (max %.0f): is it the "
                "right tile? Type again." % (d, tol))
    if d <= SAME_AS_CAMERA_MM:
        return "these are the camera's own numbers (printed above), so they measure nothing."
    if not zmin <= z <= zmax:
        return "Z %.1f is outside %.0f..%.0f: type again" % (z, zmin, zmax)
    return (x, y, z)


def read_offset(prompt: str, tol: float, log=None):
    """ALONG ACROSS typed after the ruler measurement (ruler backup, no jog); refused inputs
    are logged."""
    while True:
        raw = ask(prompt)
        txt = raw.replace(",", " ").split()
        try:
            along, across = (float(v) for v in txt[:2])
            if len(txt) < 2:
                raise ValueError
        except ValueError:
            _refused(log, prompt, raw, "type two numbers: ALONG ACROSS in mm (0 0 if the "
                     "fingertip is on the centre)")
            continue
        if abs(along) > tol or abs(across) > tol:
            _refused(log, prompt, raw, "more than %.0f mm: is it the right tile, and mm (not "
                     "cm)? Type again." % tol)
            continue
        return along, across


def evaluate(cam_st, true_st, fit_idx, test_idx, nadir_st, lim, cfg, cal, u_row):
    """Fit the correction on fit_idx, test on test_idx; along / across errors in mm."""
    cam = np.asarray(cam_st)
    tru = np.asarray(true_st)
    corr = rl.fit_correction(cam[fit_idx], tru[fit_idx], nadir_st, True,
                             lim["accuracy_scale_min_resid_mm"], lim["accuracy_scale_min_gain"])
    u = corr[corr["used"]]
    pred = nadir_st + np.asarray(u["d_st"]) + u["f"] * (cam - nadir_st)
    err_xy = cal.to_robot(tru) - cal.to_robot(pred)
    n = np.array([u_row[1], -u_row[0]])
    along = err_xy @ u_row
    across = err_xy @ n
    a_lim = cfg.get("vision.top.accuracy_along_mm", float)
    c_lim = cfg.get("vision.top.accuracy_across_mm", float)
    ok = all(abs(along[i]) <= a_lim and abs(across[i]) <= c_lim for i in test_idx)
    return corr, along, across, ok


def cmd_accuracy(args) -> int:
    cfg = load(args)
    lim = rcm.free_cfg(cfg)
    rec = dict(test="accuracy", dry_run=args.dry_run, config=cfg.source)
    hover_z = float(lim["accuracy_hover_z"])
    table_z, tile_h = cfg.get("robot.table_z", float), cfg.get("tiles.height_mm", float)
    if hover_z < table_z + tile_h + 3.0:
        raise ConfigError("accuracy_hover_z %.1f is less than 3 mm above the tile tops (%.1f)"
                          % (hover_z, table_z + tile_h))
    run = Run(args, cfg, OFFSET_CHECKLIST if args.offset else ACCURACY_CHECKLIST, rec)
    rec["method"] = "ruler offset" if args.offset else "jog"
    code = 1
    try:
        rc = run.row_camera()
        res = rc.look(expected=None, tag="accuracy_top")
        if res.count() != 17:
            raise rcm.CameraStop("the accuracy test needs all 17 tiles standing")
        cal = rc.cal                                   # this look (scale-corrected)
        rec.update(calib_id=rc.cal0.calib_id, look=res.summary(), scale=cal.scale)
        cam_st = np.asarray(cal.to_frame(res.centres_xy))
        u_row = np.subtract(res.centres_xy[16], res.centres_xy[0])
        u_row = u_row / np.linalg.norm(u_row)
        n_face = np.array([u_row[1], -u_row[0]])      # toward the tile faces (the webcam)
        rx, ry = cfg.get_vector("robot.tool_rx_ry", 2)
        rz = cfg.get("pick.grip_rz", float) + (res.row_deg - rcm.nominal_deg(cfg))
        safe = run.arm.safe_z
        measured = {}
        ruler = {"on": bool(args.offset)}

        def measure(tile: int):
            x, y = res.centres_xy[tile - 1]
            run.arm.ptp([x, y, safe, rx, ry, rz])
            run.arm.line([x, y, hover_z, rx, ry, rz])
            print("\nTile %d: the arm is above where the camera sees its centre (%.2f, %.2f)."
                  % (tile, x, y))
            if not ruler["on"]:
                print("Do NOT press Stop in TMflow (12/14: the next command was refused). Move the "
                      "arm with keys (Z stays %.0f, about %.0f mm above the tile top) until the "
                      "fingertip centre is over the centre of the tile top:\n"
                      "  a 0.5 / a -0.5 / a 2 / a -2   along the row (+ = toward tile 17)\n"
                      "  c 0.5 / c -0.5 / c 2 / c -2   across (+ = toward the webcam / tile faces)"
                      "\n  ok = on the centre now. r = ruler method, q = stop (the arm rises "
                      "first)." % (hover_z, hover_z - table_z - tile_h))
                with attention.about([tile], "accuracy_jog"):
                    if args.dry_run and not args.jog_keys:
                        xyz = _dry_jog(args, tile, x, y)
                    else:
                        xyz = jog_by_keys(
                            run.arm, tile, (x, y), [rx, ry, rz], hover_z, u_row, n_face,
                            min(cfg.get("robot.push_speed_mm_s", float), 30.0), run.log,
                            lambda raw: check_xyz(raw, (x, y), 25.0, table_z + tile_h, safe))
                if xyz == "q":
                    run.arm.line([x, y, safe, rx, ry, rz])
                    raise rcm.CameraStop("accuracy test stopped with q at tile %d; the arm rose "
                                         "to Z %.0f" % (tile, safe))
                if xyz == "r":
                    # Ruler backup: no jog from now on; back over the camera point in case the
                    # arm moved a little, then the ruler
                    ruler["on"] = True
                    rec["method"] = "jog, then ruler offset from tile %d" % tile
                    run.arm.line([x, y, hover_z, rx, ry, rz])
                    print("Ruler method from now on (tile %d and the rest)." % tile)
            if ruler["on"]:
                # Ruler backup (12/09): TMflow jogging blocked -> ruler, the arm stays
                print("Do NOT jog. With a ruler, measure from the fingertip centre to the centre "
                      "of the tile top: ALONG the row (+ = toward tile 17 / the robot base) and "
                      "ACROSS (+ = toward the webcam / the tile faces), in mm. Type ALONG ACROSS "
                      "(0 0 if the fingertip is over the centre).")
                if args.dry_run:
                    j = np.asarray(args.jog_offset, np.float64)
                    along, across = float(j @ u_row), float(j @ n_face)
                    print("  dry run: ruler result = %+.1f %+.1f" % (along, across))
                else:
                    with attention.about([tile], "accuracy_ruler"):
                        along, across = read_offset("tile %d  ALONG ACROSS: " % tile, 25.0,
                                                    run.log)
                t = np.array([x, y]) + along * u_row + across * n_face
                xyz = (float(t[0]), float(t[1]), hover_z)
                run.arm.line([x, y, safe, rx, ry, rz])          # the arm did not move
                run.log(dict(event="accuracy_point", tile=tile, camera_xy=[x, y],
                             ruler_along_across=[along, across], jog_xyz=xyz))
                measured[tile] = xyz
                return
            measured[tile] = xyz
            run.arm.pose = [xyz[0], xyz[1], xyz[2], rx, ry, rz]   # where the jog left it
            run.arm.line([xyz[0], xyz[1], safe, rx, ry, rz])
            run.log(dict(event="accuracy_point", tile=tile, camera_xy=[x, y], jog_xyz=xyz))

        fit_t = [int(t) for t in lim["accuracy_fit_tiles"]]
        test_t = [int(t) for t in lim["accuracy_test_tiles"]]
        order = [9] + [t for t in fit_t + test_t if t != 9]
        run.arm.ptp(rc.pose)
        for t in order:
            measure(t)
        run.arm.ptp(rc.pose)

        def stage(fit, test):
            tiles = fit + test
            tru = np.asarray(cal.to_frame([measured[t][:2] for t in tiles]))
            cams = cam_st[[t - 1 for t in tiles]]
            corr, along, across, ok = evaluate(cams, tru, list(range(len(fit))),
                                               list(range(len(fit), len(tiles))),
                                               cal.nadir_st, lim, cfg, cal, u_row)
            return dict(fit=fit, test=test, corr=corr, ok=ok,
                        errors={t: [round(float(a), 2), round(float(c), 2)]
                                for t, a, c in zip(tiles, along, across)}), corr
        ends = along_ends(measured, res.centres_xy, u_row)
        rec["along_row_error_mm"] = ends
        st1, corr = stage(fit_t, test_t)
        rec["stage1"] = st1
        _print_along(ends)
        _print_stage(st1, cfg)
        passed, why = st1["ok"], "tiles %s within the limits" % test_t
        if not passed:
            retest = [int(t) for t in lim["accuracy_retest_tiles"]]
            print("\nFAIL on %s: refit with all 5 tiles, then test tiles %s." % (test_t, retest))
            for t in retest:
                measure(t)
            run.arm.ptp(rc.pose)
            st2, corr = stage(fit_t + test_t, retest)
            rec["stage2"] = st2
            _print_stage(st2, cfg)
            passed = st2["ok"]
            why = ("refit with 5 tiles, retest %s %s" % (retest, "passed" if passed else
                                                         "FAILED: use guide mode"))
        # the corrected calibration: new calib_id, composed onto the calibration of THIS look
        # (its scale included): after the test the scale is fixed, no per-look correction
        # (12/09), so the test's scale must be in the stored calibration
        new_id = "%s_acc%s" % (rc.cal0.calib_id.split("_acc")[0], time.strftime("%m%d"))
        new_cal = rl.corrected(cal, corr, new_id)
        rec["new_calib"] = new_cal.as_json()
        tested = sorted((measured[t][:2] for t in measured),
                        key=lambda p: float(np.dot(np.subtract(p, res.centres_xy[0]), u_row)))
        along_max = max(abs(e[0]) for st in (rec.get("stage2") or rec["stage1"],)
                        for t, e in st["errors"].items() if int(t) in st["test"])
        across_max = max(abs(e[1]) for st in (rec.get("stage2") or rec["stage1"],)
                         for t, e in st["errors"].items() if int(t) in st["test"])
        acc = dict(calib_id=new_id if passed else rc.cal0.calib_id, passed=bool(passed),
                   why=why, date=sl.today(), at=time.strftime("%H:%M:%S"),
                   along_max_mm=round(along_max, 2), across_max_mm=round(across_max, 2),
                   tested_xy=[[round(float(v), 2) for v in p] for p in tested],
                   from_calib_id=rc.cal0.calib_id, correction=corr, dry_run=args.dry_run)
        rec["result"] = acc
        if args.dry_run:
            print("\ndry run: calibration and accuracy files not changed")
        elif passed:
            calib_path = rcm._path(cfg.get("vision.top.calib_file", str))
            d = new_cal.as_json()
            d.update(date=sl.today(), made_at=time.strftime("%H:%M:%S"),
                     scale_from_look=round(float(cal.scale), 6),
                     note="corrected by the accuracy test %s (from %s, the look's scale "
                          "x%.4f included; scale fixed from now on)"
                          % (sl.today(), rc.cal0.calib_id, cal.scale))
            keep = os.path.join(os.path.dirname(calib_path), "top_calib_%s.json" % new_id)
            for p in (keep, calib_path):
                with open(p, "w", encoding="utf-8") as fp:
                    json.dump(_jsonable(d), fp, indent=2)
            print("new calibration %s saved: %s" % (new_id, os.path.relpath(keep, sl.ROOT)))
        if not args.dry_run:
            with open(rcm._path(cfg.get("vision.top.accuracy_file", str)), "w",
                      encoding="utf-8") as fp:
                json.dump(_jsonable(acc), fp, indent=2)
        print("\nACCURACY TEST: %s (%s)" % ("PASS" if passed else "FAIL", why))
        if not passed:
            print("Camera picks stay off. Backup: lay %s, then\n  %s"
                  % (rcm.GUIDE_TEXT, rcm.SWITCH_TO_GUIDE))
        code = 0 if passed else 1
    except rcm.CameraStop as exc:
        print("STOP: %s" % exc)
        rec["error"] = str(exc)
        attention.stop("STOP: %s" % exc)
    finally:
        run.close()
    save_record(_jsonable(rec), "accuracy")
    return code


def _dry_jog(args, tile, x, y):
    """Dry run: the 'jogged' point = camera point + --jog-offset (mm, robot X Y)."""
    dx, dy = args.jog_offset
    print("  dry run: jog result = camera point + (%.1f, %.1f)" % (dx, dy))
    return (x + dx, y + dy, 145.0)


def along_ends(measured, centres_xy, u_row) -> dict:
    """{tile: along-row error mm} of every measured tile, BEFORE the correction: where the tile
    really is minus where the camera sees it (+ = really nearer tile 17 / the base).
    12/11: tiles 1 and 17 tell whether the 3 mm at tile 17 is a fixed offset."""
    return {int(t): round(float(np.dot(np.subtract(p[:2], centres_xy[t - 1]), u_row)), 2)
            for t, p in sorted(measured.items())}


def _print_along(ends: dict) -> None:
    print("\nalong-row error before the correction, real - camera [mm] (+ = the tile is really "
          "nearer tile 17):\n  " + "   ".join("tile %d %+.2f" % (t, e)
                                              for t, e in ends.items()))
    if 1 in ends and 17 in ends:
        # 12/11: the same error at both ends = a fixed offset (the correction's
        # offset term); different = a scale error over the 395 mm row
        print("  tile 17 - tile 1 = %+.2f mm (about 0: a fixed offset; larger: a scale error)"
              % (ends[17] - ends[1]))


def _print_stage(st, cfg):
    a_lim = cfg.get("vision.top.accuracy_along_mm", float)
    c_lim = cfg.get("vision.top.accuracy_across_mm", float)
    c = st["corr"]
    print("\nfit on tiles %s (%s): rms %.2f mm" % (st["fit"], c["used"], c[c["used"]]["rms_mm"]))
    for t, (a, x) in st["errors"].items():
        role = "test" if t in st["test"] else "fit "
        flag = ("" if role == "fit " else ("  OK" if abs(a) <= a_lim and abs(x) <= c_lim
                                           else "  OUT"))
        print("  tile %2d %s  along %+5.1f  across %+5.1f mm%s" % (t, role, a, x, flag))
    print("limits: along +-%.1f, across +-%.1f mm" % (a_lim, c_lim))


# ---- main -------------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--config", default=DEFAULT_PATH)
    ap.add_argument("--session", default=sl.SESSION_PATH)
    ap.add_argument("--lab-values", default=sl.LAB_VALUES_PATH)
    ap.add_argument("--top-image", action="append", help="dry run: TM top-view image file or glob (repeat for more)")
    ap.add_argument("--center-image", action="append", help="dry run: TM photo-pose image file or glob")
    ap.add_argument("--webcam-image", action="append", help="dry run: webcam image file or glob")
    ap.add_argument("--jog-offset", nargs=2, type=float, default=(0.0, 0.0),
                    help="dry run accuracy: jogged point - camera point (mm)")
    ap.add_argument("--jog-keys", action="store_true",
                    help="dry run accuracy: type the key moves (a / c / ok) as in the lab")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    sub.add_parser("setup").add_argument("--count", type=int, choices=(16, 17))
    sub.add_parser("place")
    sub.add_parser("look")
    acc = sub.add_parser("accuracy")
    acc.add_argument("--offset", action="store_true",
                     help="backup when TMflow jogging is blocked: the arm stays above "
                          "each tile; type ALONG ACROSS measured with a ruler from the "
                          "fingertip centre to the tile-top centre [mm]")
    m = sub.add_parser("mode")
    m.add_argument("which", choices=("guide", "camera"))
    args = ap.parse_args(argv)
    cmds = {"status": cmd_status, "setup": cmd_setup, "place": cmd_place, "look": cmd_look,
            "accuracy": cmd_accuracy, "mode": cmd_mode}
    with Screen() as scr:
        _RUN.update(screen=scr, saved=0, rec=None)
        code, error = 1, None
        try:
            code = cmds[args.cmd](args)
        except (ConfigError, SafetyError, sl.SessionError, rcm.CameraStop, CameraError) as exc:
            print("STOP (nothing moved toward the tiles): %s" % exc, file=sys.stderr)
            error = str(exc)
            attention.stop("STOP: %s" % exc)
        except KeyboardInterrupt:
            print("stopped with Ctrl+C")
            error = "stopped with Ctrl+C"
        except SystemExit as exc:                    # "Not started." at the YES question
            error, code = str(exc), 1
            print(exc)
        finally:
            if not _RUN["saved"]:                    # status, or a stop before the record
                save_record(_jsonable(dict(_RUN["rec"] or {}, test=args.cmd,
                                           dry_run=args.dry_run, exit_code=code,
                                           error=error)), args.cmd)
            _RUN.update(screen=None, rec=None)
            a = attention.current()
            if a is not None:
                a.close()
            attention.install(None)
    return code


if __name__ == "__main__":
    sys.exit(main())
