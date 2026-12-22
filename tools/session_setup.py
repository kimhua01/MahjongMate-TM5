"""Session setup: teach the hand row for TODAY. No ROS; nothing moves.

Every session starts with this (the tiles and the webcam were packed away):
  python3 tools/session_setup.py columns --image data/lab_MMDD/webcam/row_17.png --pos1 left --click
        (method B, 12/04) if there is no session file from today, it first writes one
        from the fixed row in the config (layout.method_b_tile1_xy / method_b_tile17_xy),
        then stores the webcam points: the only command the teammates run
  python3 tools/session_setup.py auto
        only the row part of the above (today's file from the fixed row), no webcam points
  python3 tools/session_setup.py teach --tile1 X Y --tile17 X Y
        tile 1 / tile 17 X, Y read in TMflow after jogging over the guide's boxes 1 and 17
        -> config/session_layout.json (with today's date) + a copy in data/lab_MMDD/
  python3 tools/session_setup.py reuse 9 X Y
        only if the guide stayed taped on the table since the last session:
        X, Y jogged over box 9; if it is within 2 mm of the last row, that row is used again
        with today's date (the webcam points are cleared: run columns again)
  python3 tools/session_setup.py show
        prints the date and the 17 positions
  python3 tools/session_setup.py check 9 X Y
        X, Y jogged over box 9: prints the difference to the interpolated point
        (do 5, 9 and 13; the rule for the TM-camera localization is printed after 13)
  python3 tools/session_setup.py columns --image data/lab_MMDD/webcam/row_17.png --pos1 left
        finds the 17 positions in the webcam image (add --click to click them instead)
        -> stored in the session file, and an image with the numbers drawn on it

Anything that moves the arm (tools/pick_test.py) refuses a session file that is
missing or not from today. --file / --today are for tests only.
"""
from __future__ import annotations

import argparse
import math
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from common import session_layout as sl  # noqa: E402
from common.config import DEFAULT_PATH, Config, ConfigError  # noqa: E402


def _workspace():
    from robot.arm import convex_polygon
    return convex_polygon(Config.load(DEFAULT_PATH).get("robot.workspace_xy", list))


def _today_file(args):
    """Today's session file, or None (missing or from another day)."""
    if not os.path.exists(args.file):
        return None
    try:
        return sl.load(args.file, require_today=True, on_date=args.today)
    except sl.SessionError:
        return None                            # older session: replace it


def _write_row(args, data) -> int:
    from robot.arm import inside_polygon
    from robot.actions import row_reach_problems
    poly = _workspace()
    outside = [k for k, (x, y) in enumerate(sl.positions(data), 1) if not inside_polygon(poly, x, y)]
    if outside:
        print("STOP: position(s) %s outside the workspace corners robot.workspace_xy "
              "(11/26). Move the guide closer to the robot." % outside, file=sys.stderr)
        return 1
    cfg = Config.load(DEFAULT_PATH)
    cfg.require(["robot.row_reach_mm"])
    reach = row_reach_problems(sl.positions(data), cfg.get_vector("robot.row_reach_mm", 2))
    if reach:
        print("STOP: " + "; ".join(reach), file=sys.stderr)
        return 1
    copy = sl.save(data, args.file)
    print("saved %s  (copy %s)" % (args.file, copy))
    show(data)
    return 0


def cmd_teach(args) -> int:
    old = None if args.replace else _today_file(args)
    if old is not None:
        print("STOP: %s was already taught today at %s. Add --replace to teach again."
              % (args.file, old.get("taught_at")), file=sys.stderr)
        return 1
    cfg = Config.load(DEFAULT_PATH)
    cfg.require([sl.PITCH_KEY])
    return _write_row(args, sl.new_layout(args.tile1, args.tile17, cfg.get(sl.PITCH_KEY, float),
                                          date=args.today))


def cmd_auto(args) -> int:
    """Today's row from the fixed method-B numbers in the config (12/04)."""
    old = None if args.replace else _today_file(args)
    if old is not None:
        print("today's %s already exists (%s, %s); nothing changed. Add --replace to write it "
              "again from the config (the webcam points are then cleared)."
              % (args.file, old.get("taught_at"), old.get("taught_by", "teach")))
        return 0
    print("writing today's row from the method-B numbers (config %s / %s)" % sl.METHOD_B_KEYS)
    return _write_row(args, sl.method_b_layout(Config.load(DEFAULT_PATH), date=args.today))


def show(data: dict) -> None:
    print("session date %s (today: %s)" % (data["date"], "yes" if data["date"] == sl.today()
                                               else "NO"))
    d = math.dist(data["tile1_xy"], data["tile17_xy"])
    nominal = data.get("pitch_mm")
    print("tile 1 -> tile 17: %.1f mm (%s), pitch %.2f mm"
          % (d, "16 x layout.pitch_mm = %.1f" % (16 * nominal) if nominal else
             "file without layout.pitch_mm", sl.pitch(data)))
    print(" pos       X        Y   from base")
    for k, (x, y) in enumerate(sl.positions(data), 1):
        print("  %2d  %7.2f  %7.2f   %6.1f" % (k, x, y, math.hypot(x, y)))
    for pos, c in sorted((data.get("checks") or {}).items(), key=lambda t: int(t[0])):
        print("check pos %s: jog (%.2f, %.2f), diff %.2f mm (along %.2f, across %.2f)"
              % (pos, c["jog_xy"][0], c["jog_xy"][1], c["diff_mm"], c["along_row_mm"],
                 c["across_row_mm"]))
    cam = data.get("webcam")
    print("webcam points: %s" % ("%s, %s" % (cam["method"], cam["image"]) if cam else "not set"))


def cmd_show(args) -> int:
    data = sl.load(args.file, require_today=False)
    show(data)
    return 0


def cmd_check(args) -> int:
    data = sl.load(args.file, require_today=True, on_date=args.today)
    e = sl.add_check(data, args.pos, args.xy)
    sl.save(data, args.file)
    print("pos %d: expected (%.2f, %.2f), jogged (%.2f, %.2f) -> difference %.2f mm "
          "(along the row %.2f, across %.2f)" % (args.pos, *e["expected_xy"], *e["jog_xy"],
                                                 e["diff_mm"], e["along_row_mm"],
                                                 e["across_row_mm"]))
    print("rule 1C: " + sl.c_decision(data))
    return 0


def cmd_reuse(args) -> int:
    old = sl.load(args.file, require_today=False)
    data, e = sl.reuse_layout(old, args.pos, args.xy, date=args.today)
    copy = sl.save(data, args.file)
    print("reused the %s row: box %d expected (%.2f, %.2f), jogged (%.2f, %.2f) -> difference "
          "%.2f mm (allowed %.1f)" % (old["date"], args.pos, *e["expected_xy"], *e["jog_xy"],
                                      e["diff_mm"], sl.REUSE_TOLERANCE_MM))
    print("saved %s  (copy %s)" % (args.file, copy))
    show(data)
    print("webcam points cleared: run columns again after placing the webcam")
    return 0


def cmd_columns(args) -> int:
    import cv2
    from vision import row_points as rp
    if _today_file(args) is None:                 # method B: no teach step (12/04)
        args.replace = False
        if cmd_auto(args) != 0:
            return 1
    data = sl.load(args.file, require_today=True, on_date=args.today)
    img = cv2.imread(args.image)
    if img is None:
        print("STOP: cannot read %s" % args.image, file=sys.stderr)
        return 1
    size = (img.shape[1], img.shape[0])
    if args.click:
        pts = rp.click_points(img)
        if pts is None:
            print("cancelled, nothing saved")
            return 1
        if args.pos1 == "right" and pts[0][0] < pts[-1][0]:
            print("STOP: you said position 1 is on the right, but the first click is on the "
                  "left", file=sys.stderr)
            return 1
        method = "click"
    else:
        cfg = Config.load(DEFAULT_PATH)
        try:
            pts = rp.find_row_points(img, args.pos1,
                                     cfg.get("vision.hand_camera.ivory_s_max", int),
                                     cfg.get("vision.hand_camera.ivory_v_min", int))
        except rp.RowPointsError as exc:
            print("STOP: %s" % exc, file=sys.stderr)
            return 1
        method = "auto"
    # front face of every box by geometry (vision/face_geometry.py), used for the reads
    from vision import face_geometry as fg
    cfg = Config.load(DEFAULT_PATH)
    row = sl.positions(data)
    pitch_mm = ((row[-1][0] - row[0][0]) ** 2 + (row[-1][1] - row[0][1]) ** 2) ** 0.5 / 16
    try:
        geo = fg.build([img], pts, cfg.get("tiles.width_mm", float), pitch_mm)
    except fg.GeometryError as exc:
        print("STOP: tile faces not found in %s (%s). Are all 17 tiles standing, the 排尺 "
              "away and nothing in front of the faces? Take the image again; nothing saved"
              % (args.image, exc), file=sys.stderr)
        return 1
    data["webcam"] = {"image": os.path.relpath(os.path.abspath(args.image), HERE),
                      "date": data["date"],
                      "size_px": list(size), "pos1_side": args.pos1, "method": method,
                      "points_px": [[round(u, 1), round(v, 1)] for u, v in pts],
                      "face_geometry": geo.as_dict()}
    print("tile faces: height %.0f -> %.0f px, width %.0f -> %.0f px (box 1 -> 17)"
          % (geo.height(0), geo.height(16), geo.widths[0], geo.widths[16]))
    sl.save(data, args.file)
    stem = os.path.splitext(args.image)[0] + "_positions"
    out, k = stem + ".png", 1
    while os.path.exists(out):
        k += 1
        out = "%s_%d.png" % (stem, k)
    cv2.imwrite(out, rp.draw(img, pts))
    print("17 positions found (%s); saved in %s. Check the numbers in %s" % (method, args.file, out))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--file", default=sl.SESSION_PATH)
    ap.add_argument("--today", default=None, help=argparse.SUPPRESS)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("teach")
    t.add_argument("--tile1", nargs=2, type=float, required=True, metavar=("X", "Y"))
    t.add_argument("--tile17", nargs=2, type=float, required=True, metavar=("X", "Y"))
    t.add_argument("--replace", action="store_true")
    a = sub.add_parser("auto")
    a.add_argument("--replace", action="store_true")
    sub.add_parser("show")
    c = sub.add_parser("check")
    c.add_argument("pos", type=int)
    c.add_argument("xy", nargs=2, type=float, metavar="X/Y")
    r = sub.add_parser("reuse")
    r.add_argument("pos", type=int)
    r.add_argument("xy", nargs=2, type=float, metavar="X/Y")
    w = sub.add_parser("columns")
    w.add_argument("--image", required=True)
    w.add_argument("--pos1", choices=["left", "right"], required=True,
                   help="image side of position 1 (the tile farthest from the robot base)")
    w.add_argument("--click", action="store_true")
    args = ap.parse_args(argv)
    try:
        return {"teach": cmd_teach, "auto": cmd_auto, "show": cmd_show, "check": cmd_check, "reuse": cmd_reuse,
                "columns": cmd_columns}[args.cmd](args)
    except (sl.SessionError, ConfigError) as exc:
        print("STOP: %s" % exc, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
