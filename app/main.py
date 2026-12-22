"""MahjongMate main program (entry point + main loop). Minimum: discard + self-drawn win.

  python3 -m app.main --dry-run --webcam-files 'DIR/*.png' [--center-files 'DIR/*.png'] \\
          --row "1m 1m 2m ... -"        any laptop: images from files, FakeArm prints the scripts
                                        (--center-files only if vision.center_camera.enabled)
  python3 -m app.main --row "1m 1m 2m ... -"
                                        LAB PC: MOVES THE ARM (type YES first)
  python3 -m app.main --start data/demo/lab07/s3_pong.json
                                        LAB PC: start from a prepared middle state (12/15:
                                        row with gaps, exposed melds, tiles seen; app/start_state.py)
  python3 -m app.main --free            LAB PC: no scenario file; the webcam reads the 16 tiles of
                                        any deal (12/17, app/free_start.py): camera
                                        discards, claims and flowers on, slot 17 = first draw
                                        (edge1-free: AutoSetup before the game checks 16 tiles,
                                        slot 17 empty)
  The scenario file also says which features the run needs ("needs", app/features.py): camera
  discards, claims, flowers, reveal level. They are applied from the file and checked before YES;
  what cannot be turned on stops the program before anything moves.
  options: --center typed (backup: the teammate types the discards) | auto
           --config PATH  --session PATH  --lab-values PATH  --draw-position N
           --steps N (stop after N completed steps: a CHECK step does not count, it looks again)  --echo (print the log lines)

--row: the 17 positions in order 1..17, a tile (1m .. 9s, E S W N C F P) or "-" for an
empty position. Without --row the webcam reads every standing tile once and the
teammate confirms the row (Enter) or types it.

Lab PC: TM driver, `ros2 run tm_image image_talker`
(TM camera), usb_cam (webcam), then this program in a terminal where ROS 2 and
tm_msgs are sourced. It is a plain Python program (no colcon build): one rclpy node
(robot/tm5.TmDriver) for send_script, set_io, the QueueTag status and both image
topics. rclpy is imported only for the real run.

Needs: config/mahjongmate.json (+ config/lab_values.json) with every value set,
today's config/session_layout.json with the webcam points (tools/session_setup.py
columns), the webcam templates (hand-row positions: layout.source; "camera" uses the TM
top view only when robot/positions.choose_positions allows it, else the coordinates, and
the reason is printed and logged) and, only with vision.center_camera.enabled (Target),
the TM-camera calibration (vision.calib_file) and center templates. Minimum (12/04):
enabled false = no TM camera, discard always released at spot 1. Target
(game.claims_enabled true) reads game.center_input: "camera" (TM camera, needs
vision.center_camera.enabled) or "typed" (the teammate types the other seats'
discards, e.g. "5p L", app/center_input.py; 12/05). A missing value stops the
program before anything moves.
"""
from __future__ import annotations

import argparse
import copy
import glob
import os
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from common import session_layout as sl  # noqa: E402
from common.config import DEFAULT_PATH, Config, ConfigError  # noqa: E402
from mahjong.game import N_POSITIONS, GameState, Phase  # noqa: E402
from mahjong.tiles import TileError, tile_index, tile_name  # noqa: E402
from robot.actions import PUSH_KEYS, Actions, CheckNeeded  # noqa: E402
from robot.arm import ArmTimeout, FakeArm, SafetyError  # noqa: E402
from robot.positions import PositionError, TilePositions, choose_positions  # noqa: E402
from app import attention  # noqa: E402
from app import features  # noqa: E402
from app import row_camera as rcm  # noqa: E402
from vision.center_area import CenterAreaReader, load_homography  # noqa: E402
from vision.center_camera import CenterCamera, FileFrames  # noqa: E402
from vision.center_camera import make_source as make_center_source  # noqa: E402
from vision.hand_camera import CameraError, HandCamera  # noqa: E402
from vision.face_geometry import FaceGeometry  # noqa: E402
from vision.hand_row import HandRowReader, hand_tile_reader  # noqa: E402
from vision.perception import Cameras, NoCenter, Perception  # noqa: E402
from vision.tile_reader import TileReader  # noqa: E402
from vision.zones import CenterZones  # noqa: E402
from .center_input import TypedCenter, stdin_poll  # noqa: E402
from .loop import GameLog, MainLoop  # noqa: E402

CHECKLIST = (
    "You ran the dry run of tools/pick_test.py today and one real pick worked.",
    "The arm is at the photo pose or higher than safe_z (the first move is a PTP).",
    "The hand row stands in the guide boxes; the center area and the release spots are empty.",
    "Nothing else is in the arm's path (hands, cables, phone).",
    "One person has a hand on the emergency stop.",
)


def parse_row(text: str):
    toks = text.split()
    if len(toks) != N_POSITIONS:
        raise ValueError("--row needs %d entries (tile or -), got %d" % (N_POSITIONS, len(toks)))
    return [None if t == "-" else tile_index(t) for t in toks]


def row_text(row) -> str:
    return " ".join("-" if t is None else tile_name(t) for t in row)


def center_mode(cfg: Config) -> str:
    """"camera" | "typed" | "none" (Minimum: no claims, no TM camera)."""
    claims = cfg.get("game.claims_enabled", bool)
    camera = cfg.get("vision.center_camera.enabled", bool)
    if not claims:
        return "camera" if camera else "none"
    mode = cfg.get("game.center_input", str)
    if mode not in ("camera", "typed"):
        raise ConfigError('game.center_input must be "camera" or "typed", got %r' % mode)
    if mode == "camera" and not camera:
        raise ConfigError('game.center_input "camera" needs vision.center_camera.enabled '
                          'true (or use "typed")')
    return mode


def build(cfg: Config, positions: TilePositions, arm, hand_cam, center_cam):
    """Readers, perception and actions from the config (nothing moves)."""
    cam = positions.webcam_points()
    if not cam:
        raise ConfigError("no webcam points in the session layout: run "
                          "tools/session_setup.py columns first")
    pts = positions.xy()
    spacing = [((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5 for a, b in zip(pts, pts[1:])]
    geo = cam.get("face_geometry")
    hand = HandRowReader(cfg, cam["points_px"], cam["size_px"], spacing, hand_tile_reader(cfg),
                         FaceGeometry.from_dict(geo) if geo else None)
    mode = center_mode(cfg)
    if mode == "typed":                     # Target without a center camera (12/05)
        center = TypedCenter(len(cfg.get("pick.release_spots_xy", list)))
        center_cam = None
    elif mode == "camera":
        center = CenterAreaReader(cfg, CenterZones(cfg),
                                  load_homography(cfg.get("vision.calib_file", str)),
                                  TileReader(cfg, "vision.center_camera.templates_dir"))
    else:                                   # Minimum: no TM camera, spot 1 (12/04)
        center = NoCenter(len(cfg.get("pick.release_spots_xy", list)))
        center_cam = None
    # push values present -> reveal / claims can move the arm; claims need them
    claims = cfg.get("game.claims_enabled", bool)
    need_push = claims or all(cfg.has(k) for k in PUSH_KEYS)
    # the nod (pass) happens only with claims (Target); the Minimum reveal does not need it
    actions = Actions(arm, cfg, need_push=need_push, positions=positions, need_nod=claims)
    perception = Perception(cfg, hand, center, Cameras(arm, actions.photo_pose, hand_cam,
                                                       center_cam))
    return perception, actions, claims


def initial_row(perception: Perception, ask=input):
    """Read every standing tile once; the teammate confirms or types the row."""
    conf = perception.confirmed(list(range(1, N_POSITIONS + 1)))
    if conf.obs is None:
        raise CameraError("start: no confirmed image of the hand row: %s"
                          % "; ".join(conf.problems))
    if any(c for c, _ in conf.obs.zones.values()):
        raise CameraError("start: the center area is not empty (%s): clear it first"
                          % conf.obs.zones)
    row = [conf.obs.reads.get(p) for p in range(1, N_POSITIONS + 1)]
    print("webcam reads the row (1..17): %s" % row_text(row))
    answer = ask("Enter = correct, or type the 17 positions (tile or -): ").strip()
    return parse_row(answer) if answer else row


def webcam_refinder(cfg: Config, perception: Perception, positions: TilePositions):
    """12/09: whenever the row is full (all 17 standing, e.g. after the drawn tile went
    in) the loop calls refind(webcam image): the auto-find of the 17 faces (≈ 0.14 s on the
    12/07 image) and new face geometry replace the webcam points of the hand reader. If it
    fails, or a face would move more than half a tile in the image (not the same row), the
    old points stay; the loop logs either way. Never a click during a game.
    None for a spaced row (the auto-find needs touching tiles)."""
    if not (cfg.has("layout.touching") and cfg.get("layout.touching", bool)):
        return None
    from vision import face_geometry as fg
    from vision import webcam_find as wf
    import numpy as np
    pts_xy = positions.xy()
    spacing = [((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5
               for a, b in zip(pts_xy, pts_xy[1:])]
    tile_w, pitch = cfg.get("tiles.width_mm", float), cfg.get("layout.pitch_mm", float)

    def refind(img) -> dict:
        old = perception.hand
        if img is None:
            return dict(ok=False, why="no webcam image")
        h, w = img.shape[:2]
        if (w, h) != tuple(old.size):
            return dict(ok=False, why="image %dx%d, points for %dx%d" % (w, h, *old.size))
        try:
            pts, rep = wf.find_faces(img)
        except wf.FindError as exc:
            return dict(ok=False, why=str(exc))
        new, prev = np.asarray(pts, np.float64), np.asarray(old.pts, np.float64)
        shift = float(np.linalg.norm(new - prev, axis=1).max())
        limit = 0.5 * float(np.linalg.norm(prev[-1] - prev[0])) / 16.0
        if shift > limit:
            return dict(ok=False, why="a face would move %.0f px (more than half a tile, %.0f "
                                      "px): not trusted" % (shift, limit), max_shift_px=shift)
        try:
            geo = fg.build([img], pts, tile_w, pitch)
            hand = HandRowReader(cfg, pts, old.size, spacing, old.reader, geo)
        except (fg.GeometryError, ConfigError) as exc:
            return dict(ok=False, why="faces found, geometry not: %s" % exc)
        perception.hand = hand
        return dict(ok=True, points_px=[[round(u, 1), round(v, 1)] for u, v in pts],
                    max_shift_px=round(shift, 2), seams_found=rep.get("seams_found"),
                    resid_px=rep.get("resid_px"), found_by=rep.get("found_by"))
    return refind


def neighbour_cfg(cfg: Config, positions: TilePositions):
    """The after-pick neighbour check (None without the config values)."""
    keys = ("vision.hand_camera.neighbour_min_ncc", "vision.hand_camera.neighbour_search_px")
    cam = positions.webcam_points()
    if not all(cfg.has(k) for k in keys) or not cam:
        return None
    return dict(points=cam["points_px"], min_ncc=cfg.get(keys[0], float),
                search_px=cfg.get(keys[1], int))


def tai_scorer(cfg: Config):
    """win dict (GameState.win) -> mahjong.scoring.Score; None when scoring.enabled is false."""
    if not cfg.get("scoring.enabled", bool):
        return None
    from mahjong import scoring
    values = scoring.values_from_config(cfg)
    round_wind, seat_wind = (cfg.get("scoring.%s" % k, str) for k in ("round_wind", "seat_wind"))
    dealer = cfg.get("scoring.dealer_seat", str)

    def tai(win: dict):
        return scoring.score(win["concealed"], win["melds"], win["tile"], win["self_drawn"],
                             win["flowers"], values, round_wind, seat_wind,
                             from_dealer=win["seat"] == dealer)
    return tai


def hands_free_ask(cfg: Config, perception: Perception, hand_cam, poll, log: GameLog):
    """The questions of the loop end by themselves (app/hands_free.py): the webcam watches the
    hand row with the values of the row-straightening wait (vision.top.free)."""
    from vision.stillness import StillWatch
    from .hands_free import HandsFree
    free = cfg.get("vision.top.free", dict)
    watch = StillWatch(hand_cam.peek, lambda: [list(p) for p in perception.hand.pts],
                       float(free["still_s"]), float(free["still_max_frac"]), time.monotonic,
                       log.write)
    return HandsFree(watch, poll, free["relook_after_s"], log.write).ask


class Keys:
    """Counts what is typed after YES (12/16: the record sheet asks for the number)."""

    def __init__(self):
        self.lines = []

    def poll(self, poll):
        def counted():
            line = poll()
            if line is not None:
                self.lines.append(line.strip())
            return line
        return counted

    def ask(self, ask):
        def counted(q=""):
            reply = ask(q)
            self.lines.append(str(reply or "").strip())
            return reply
        return counted


def setup_before_game(args, start, log, free=False):
    """One independent camera check per live launch. Never supply a YES."""
    import subprocess
    import tempfile
    row = start["row"] if start is not None else parse_row(args.row) if args.row else None
    n = 16 if free else None if row is None else (16 if row[-1] is None else 17)  # edge1-free
    fill = [] if row is None else [i for i, t in enumerate(row[:n], 1) if t is None]
    print("\n[1/2] AUTO SETUP 每局重新檢查。第一次 YES 會移動左臂拍照，尚未開始牌局。")
    print("請依現場安全程序擺牌，牌面朝 webcam，排直貼緊。")
    print({None:"連續放 16 或 17 張，從第 1 格開始。",16:"第 1–16 格放滿，第 17 格留空。",17:"第 1–17 格放滿。"}[n])
    if fill:
        print("只在 SETUP 時用備用牌暫填這些格子：", fill)
    target = os.path.abspath(args.session)
    with tempfile.TemporaryDirectory(dir=os.path.dirname(target), prefix=".auto_setup_") as tmp:
        staged = os.path.join(tmp, "session_layout.json")
        if os.path.exists(target):
            data = sl.load(target, require_today=False)
            if data["date"] == sl.today():
                data["webcam"] = None
                sl.save(data, staged, keep_copy=False)
        cmd = [sys.executable, os.path.join(HERE, "tools", "row_cam.py"),
               "--config", args.config, "--lab-values", args.lab_values,
               "--session", staged, "setup"]
        if n:
            cmd += ["--count", str(n)]
        sys.stdout.flush()
        code = subprocess.run(cmd).returncode
        log.write(dict(source="loop", event="auto_setup_exit", code=code, temporary_slots=fill))
        if code:
            print("SETUP 未完成，牌局取消。調整後重新執行原開局指令。")
            return False
        cam = sl.load(staged, require_today=True).get("webcam") or {}
        if len(cam.get("points_px", [])) != N_POSITIONS or not cam.get("face_geometry"):
            raise ValueError("SETUP 未取得新的 17 格定位，取消開局")
        os.replace(staged, target)
    print("[2/2] SETUP 通過，已更新", target)
    if fill:
        print("確認手臂已停妥且可安全操作後，移除暫填牌，其他牌保持原位。空格：", fill)
    if row is not None:
        print("請核對開局牌列：", row_text(row))
    print("確認牌局清單後，第二次 YES 才會開始遊戲。", flush=True)
    return True


def main(argv=None, ask=input, poll=stdin_poll) -> int:
    try:
        return _main(argv, ask, poll)
    finally:
        a = attention.current()
        if a is not None:
            a.close()
        attention.install(None)


def _main(argv, ask, poll) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--config", default=DEFAULT_PATH)
    ap.add_argument("--session", default=sl.SESSION_PATH)
    ap.add_argument("--lab-values", default=sl.LAB_VALUES_PATH)
    ap.add_argument("--row", help="17 entries, tile or -, positions 1..17")
    ap.add_argument("--draw-position", type=int)
    ap.add_argument("--start", help="scenario file with a start block (data/demo/lab07/*.json): "
                    "row, melds, tiles seen, next draw position; replaces --row")
    ap.add_argument("--free", action="store_true",
                    help="free start: the webcam reads the robot's 16 tiles (slots 1..16) "
                    "(app/free_start.py); alone, or with --start FILE (a normal game start: the "
                    "file gives the scenario, its hand is only compared with the read one)")
    ap.add_argument("--no-free", action="store_true",
                    help="fallback: the start hand comes from the --start file even when its "
                    "needs.free is true")
    ap.add_argument("--webcam-files", help="dry run: glob of webcam images, in name order")
    ap.add_argument("--center-files", help="dry run: glob of TM-camera images, in name order")
    ap.add_argument("--top-files", help="dry run, camera mode: glob of TM top-view images "
                    "(one per look: the first look, then one before every arm action)")
    ap.add_argument("--steps", type=int, help="stop after N completed steps (CHECK steps do not count)")
    ap.add_argument("--echo", action="store_true")
    ap.add_argument("--center", choices=features.CENTER,
                    help="who reads the other seats' discards: auto = the TM camera "
                    "(app/auto_center.py; the keyboard still works), typed = a teammate. "
                    "Replaces the \"needs\" of the scenario file (typed = the backup)")
    ap.add_argument("--auto-center", action="store_const", const="auto", dest="center",
                    help="the same as --center auto")
    args = ap.parse_args(argv)

    driver = None
    log = GameLog(echo=args.echo)            # first, so a stop before the game is logged too
    raw_ask, keys = ask, Keys()
    try:
        start, script, script_row = None, {}, None
        if args.free and (args.row or args.draw_position):
            raise ValueError("--free reads the hand itself: no --row or --draw-position")
        if args.free and not args.start:
            from app import free_start
            script = free_start.SCRIPT
        if args.start:
            if args.row or args.draw_position:
                raise ValueError("--start already gives the row and the draw position")
            from app import start_state
            script, start = start_state.load(args.start)
            print("start state %s: %s" % (script.get("name", args.start),
                                          start_state.describe(start)))
        base = Config.load(args.config)
        cfg = sl.merged_config(base, None, sl.load_lab_values(args.lab_values))
        # 12/16: the features this run needs, from the scenario file; everything that
        # can fail without the arm is built here, before YES
        needs, notes = features.override(features.from_script(script), args.free, args.no_free,
                                         False)
        free = bool(needs.get("free"))
        want_center = features.center_of(needs, args.center)
        auto_mode = want_center == "auto"
        cfg = features.apply(cfg, needs, want_center)
        detector = features.preflight(cfg, auto_mode, start)
        if free:
            from app import free_start
            cfg.require([free_start.BORDER_KEY])
            if start is not None:                # 12/17 17:06: the file gives the scenario only
                why = start_state.game_start_problem(start)
                if why:
                    raise features.FeatureError("free start with %s: %s (use --no-free)"
                                                % (args.start, why))
                script_row, start = start["row"], None
        camera_row = cfg.get("layout.source", str) == "camera"
        if not args.dry_run:
            if cfg.get("robot.dry_run_only", bool):
                raise SafetyError("%s is marked dry_run_only (FAKE values)" % args.config)
            FakeArm(cfg, echo=False)                       # every robot value checked first
            from robot import feedback as fb
            cfg.require(fb.KEYS)
            if not setup_before_game(args, start, log, free=free):
                return 1
        # attention signal while waiting for a teammate (12/09 17:40, app/attention.py)
        attn = attention.Attention(
            cfg, "app.main", log=log.write, real=not args.dry_run,
            state_path=None if args.dry_run else os.path.join(
                sl.data_dir(), cfg.get("ui.state_file", str)))
        attention.install(attn)
        attn.start()
        info = features.banner(cfg, script.get("name", args.start or "(no scenario file)"),
                               auto_mode, "TM camera" if camera_row else
                               cfg.get("layout.source", str), free=free, notes=notes,
                               compared=script_row is not None)
        print("\n".join(info))
        log.write(dict(source="loop", event="banner", lines=info, needs=needs,
                       center=want_center, flag=args.center))
        raw_ask, ask = ask, attention.asker(ask)
        if args.dry_run:
            use_center = center_mode(cfg) == "camera"
            if not args.webcam_files or (use_center and not args.center_files):
                ap.error("--dry-run needs --webcam-files (and --center-files when the TM "
                         "camera reads the center area)")
            arm = FakeArm(cfg, echo=True)
            attention.set_arm(arm)
            d = copy.deepcopy(cfg._data)                  # files come in through the "ros" path
            d["vision"]["hand_camera"]["source"] = "ros"
            hand_cam = HandCamera(Config(d, cfg.source),
                                  ros_source=FileFrames(sorted(glob.glob(args.webcam_files)),
                                                        "webcam files"))
            center_cam = (CenterCamera(cfg, FileFrames(sorted(glob.glob(args.center_files)),
                                                       "TM-camera files"),
                                       cfg.get_vector("robot.photo_pose", 6))
                          if use_center else None)
            if camera_row and not args.top_files:
                ap.error("camera mode (layout.source camera): --dry-run needs --top-files "
                         "(TM top-view images, one per look)")
            top_src = None
            if camera_row:
                tops = ([rcm.last_top_image()] * 50 if args.top_files == "last"
                        else sorted(glob.glob(args.top_files)))
                top_src = FileFrames(tops, "top-view files")
        else:
            print("This program MOVES THE LEFT ARM. Before you type YES, all of these must "
                  "be true:")
            for i, item in enumerate(CHECKLIST, 1):
                print("  %d. %s" % (i, item))
            if ask("Type YES to start: ").strip() != "YES":
                print("Not started.")
                return 1
            attention.started()
            ask, poll = keys.ask(ask), keys.poll(poll)      # from here on every input counts
            from robot.tm5 import TM5Arm, TmDriver
            driver = TmDriver(log=lambda kind, **data: log.write(dict(source="driver",
                                                                      event=kind, **data)))
            arm = TM5Arm(cfg, driver)
            attention.set_arm(arm)
            # log the TMflow project speed, stop if it is not robot.project_speed_pct
            fb.start_check(cfg, driver.watch_feedback(cfg.get("robot.feedback_topic", str)),
                           driver.spin, lambda kind, **data: log.write(
                               dict(source="driver", event=kind, **data)))
            hand_src = (driver.image_source(cfg.get("vision.hand_camera.ros_topic", str))
                        if cfg.get("vision.hand_camera.source", str) == "ros" else None)
            hand_cam = HandCamera(cfg, ros_source=hand_src)
            center_cam = (CenterCamera(cfg, make_center_source(cfg, driver),
                                       cfg.get_vector("robot.photo_pose", 6))
                          if center_mode(cfg) == "camera" else None)
            top_src = rcm.tm_source(cfg, driver) if camera_row else None
        rc = None
        if camera_row:
            rc = rcm.RowCamera(cfg, arm, top_src, log=log.write,
                               folder=os.path.join(os.path.dirname(log.path), "camera"),
                               ask=ask, save_raw=not args.dry_run,
                               webcam=hand_cam.peek if not args.dry_run else None,
                               poll=poll)

            def first_look(session_data):
                rc.session = session_data
                # 12/16: a known start row says which slots must stand, so a tile the
                # camera misses cannot shift the numbers (game_215321)
                known = (start["row"] if start is not None
                         else parse_row(args.row) if args.row else None)
                if free:                         # any 16 tiles in slots 1..16
                    rc.draw_slot = N_POSITIONS
                    out = rcm.camera_positions(rc, cfg, expected=free_start.START,
                                               ignore=[N_POSITIONS])
                    rc.draw_slot = None
                    return out
                if known is None:
                    return rcm.camera_positions(rc, cfg, expected=None)
                full = [k for k, t in enumerate(known, 1) if t is not None]
                gaps = [k for k in range(1, N_POSITIONS + 1) if k not in full]
                rc.draw_slot = (start["draw_position"] if start is not None
                                else args.draw_position or (gaps[0] if len(gaps) == 1 else None))
                out = rcm.camera_positions(rc, cfg, expected=full, ignore=gaps)
                rc.draw_slot = None
                return out
        positions, positions_why = choose_positions(
            cfg, args.session, require_today=not args.dry_run,
            camera=first_look if camera_row else None)
        print("hand-row positions: %s" % positions_why)
        perception, actions, claims = build(cfg, positions, arm, hand_cam, center_cam)
        relocate = None
        if camera_row:
            def relocate(expected, ignore=()):
                pos, why = rcm.camera_positions(rc, cfg, expected=expected, ignore=ignore)
                actions.set_positions(pos)
                print("hand-row positions: %s" % why)
                log.write(dict(source="loop", event="positions", why=why, xy=pos.xy()))
                return why
        log.write(dict(source="loop", event="start", dry_run=args.dry_run, config=cfg.source,
                       positions=positions.source, positions_why=positions_why, claims=claims,
                       push_in_use=actions.need_push))
        actions.go_photo()
        if start is not None:
            row = start["row"]
            game = GameState(row, cfg.get("game.claim_window_s", float), start["draw_position"],
                             chow_window_s=cfg.get("game.chow_window_s", float), claims=claims,
                             flowers=cfg.get("game.flowers_enabled", bool),
                             melds=start["melds"], visible=start["visible"],
                             after_claim=start["after_claim"])
            log.write(dict(source="loop", event="start_state", file=args.start,
                           melds=[[k, [tile_name(t) for t in ts]] for k, ts in start["melds"]],
                           draw_position=start["draw_position"],
                           after_claim=start["after_claim"], phase=game.phase))
        else:
            if free:
                free_start.stricter(cfg, perception)
                pts = positions.xy()
                spacing = [((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5
                           for a, b in zip(pts, pts[1:])]
                row = free_start.read_hand(
                    perception, ask if args.dry_run else hands_free_ask(cfg, perception, hand_cam,
                                                                        poll, log), log.write,
                    lambda img: free_start.refind(cfg, perception, spacing, img),
                    expected=script_row)
            else:
                row = parse_row(args.row) if args.row else initial_row(perception, ask)
            game = GameState(row, cfg.get("game.claim_window_s", float), args.draw_position,
                             chow_window_s=cfg.get("game.chow_window_s", float), claims=claims,
                             flowers=cfg.get("game.flowers_enabled", bool))
        log.write(dict(source="loop", event="row", row=row_text(row)))
        typed = perception.center if isinstance(perception.center, TypedCenter) else None
        loop_ask, loop_poll = ask, poll
        claim_hold = None
        if auto_mode:                         # the TM camera types the discards
            from app.auto_center import AutoCenter
            if args.dry_run:
                if not args.center_files:
                    ap.error("--dry-run with camera discards needs --center-files (TM images)")
                auto_src = FileFrames(sorted(glob.glob(args.center_files)), "TM-camera files")
            else:
                auto_src = make_center_source(cfg, driver)
            auto = AutoCenter(cfg, CenterCamera(cfg, auto_src,
                                                cfg.get_vector("robot.photo_pose", 6)),
                              arm, log.write,
                              os.path.join(os.path.dirname(log.path), "camera"),
                              detector=detector)
            auto.attach(game, typed)
            if not args.dry_run:              # nobody is at the keyboard (12/16)
                ask = hands_free_ask(cfg, perception, hand_cam, poll, log)
            loop_ask, loop_poll = auto.ask_with(ask), auto.poll_with(poll)
            claim_hold = auto.hold
            log.write(dict(source="loop", event="auto_center", calib_id=auto.detector.geo.calib_id))
            auto.first_baseline()
        loop = MainLoop(game, perception, actions, log, ask=loop_ask, say=print,
                        ask_after=cfg.get("ui.ask_after_checks", int), typed=typed,
                        poll=loop_poll if typed is not None else None,
                        check_images_max=cfg.get("ui.check_images_max", int),
                        relocate=relocate,
                        neighbour_check=neighbour_cfg(cfg, positions),
                        refind=webcam_refinder(cfg, perception, positions),
                        meld_area=cfg.get("layout.meld_area", str), tai=tai_scorer(cfg),
                        save_frames=not args.dry_run, claim_hold=claim_hold)
    except (ConfigError, features.FeatureError, SafetyError, CheckNeeded, sl.SessionError,
            PositionError, TileError, ValueError, CameraError, RuntimeError, OSError, KeyError) as exc:
        print("STOP before the game started: %s" % exc, file=sys.stderr)
        log.write(dict(source="loop", event="stop_before_game",
                       error="%s: %s" % (type(exc).__name__, exc)))
        attention.stop("STOP before the game started: %s" % exc, raw_ask)
        if driver is not None:
            driver.close()
        return 1

    print("log: %s" % log.path)
    code, n = 0, 0
    try:
        k = 0
        while (game.phase != Phase.GAME_OVER and not loop.quit
               and (args.steps is None or n < args.steps)):
            k += 1
            status = loop.step()
            n += 1 if loop.completed else 0        # --steps counts completed steps only
            print("[step %d] %s" % (k, status))
            for line in loop.prompt_lines():
                print(line)
    except KeyboardInterrupt:
        print("stopped with Ctrl+C")
    except CameraError as exc:
        print("STOP: %s" % exc)
        code = 0 if args.dry_run and "no more image files" in str(exc) else 2
        attention.stop("STOP: %s" % exc, raw_ask)
    except (SafetyError, ArmTimeout, RuntimeError, ConfigError) as exc:
        print("STOPPED: %s: %s" % (type(exc).__name__, exc), file=sys.stderr)
        log.write(dict(source="loop", event="stopped", error="%s: %s" % (type(exc).__name__,
                                                                        exc)))
        code = 2
        if actions.fast_running and not args.dry_run:      # never again at this speed
            from tools.pick_test import restore_after_fault
            log.write(dict(source="loop", event="reveal_speed_restored",
                           ok=restore_after_fault(args, actions, exc)))
        attention.stop("STOPPED: %s: %s" % (type(exc).__name__, exc), raw_ask)
    finally:
        log.write(dict(source="loop", event="end", status=loop.status, phase=game.phase))
        if driver is not None:
            driver.close()
    print("end: %s (log %s)" % (loop.status, log.path))
    if not args.dry_run:
        log.write(dict(source="loop", event="keyboard", count=len(keys.lines), lines=keys.lines))
        print("YES 以後的鍵盤輸入：%d 次%s" % (len(keys.lines), "" if not keys.lines else
                                        "（%s）" % "、".join(x or "Enter" for x in keys.lines)))
    return code


if __name__ == "__main__":
    sys.exit(main())
