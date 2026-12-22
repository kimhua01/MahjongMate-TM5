"""TM-camera top-view calibration, checks and row localization. No ROS; nothing moves.

The images are taken with tools/pick_test.py (move to the top pose vision.top.pose above
box 9, RZ 45; snap). The guide is guide A, placed by method B (today's session file).

  python3 tools/top_calib.py fit --lo data/lab_MMDD/camera/calib_lo.png \\
                                 --hi data/lab_MMDD/camera/calib_hi.png
        once (lab B): EMPTY guide at the top pose (lo) and vision.top.dz_mm higher (hi, pure
        vertical move). Backup if TMflow refuses the higher pose: take the second image
        dz_mm LOWER instead and add --hi-is-top (--hi = top pose image, --lo = the lower
        one). Writes vision.top.calib_file (+ a copy in data/lab_MMDD/): lens term,
        nadir (robot X, Y), camera height Zc, fit residuals; *_fit.jpg shows the lines found.
  python3 tools/top_calib.py check --image data/lab_MMDD/camera/check_empty.png
        every session: EMPTY guide at the top pose. Exposure (job1) and the crosses of tiles
        1, 9, 17 vs the calibration (vision.top.recheck_max_mm). -> vision.top.check_file.
  python3 tools/top_calib.py locate --image data/lab_MMDD/camera/row_top.png
        the standing touching row at the top pose: 17 tile centres (robot X, Y), difference
        to the coordinates row, problems. -> vision.top.positions_file. For the accuracy
        test it prints the move command above each vision.top.accuracy_positions tile.
  python3 tools/top_calib.py accuracy --pos 9 --jog X Y
        lab B accuracy test, one tile: the arm went above the camera position, then was
        jogged until the fingertips are centred on the tile; X Y = the TCP read in TMflow.
        Along / across error vs the limits (vision.top.accuracy_along_mm / _across_mm).
        When every accuracy position is in: PASSED or FAILED -> vision.top.accuracy_file.
  python3 tools/top_calib.py status
        what the program will use now (camera or coordinates) and why.

The gate (robot/positions.choose_positions, 12/08): camera positions only after a
passed accuracy test with the calibration in use AND today's check and locate passed;
otherwise the coordinates, with the reason printed.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from common import session_layout as sl  # noqa: E402
from common.config import DEFAULT_PATH, Config, ConfigError  # noqa: E402
from robot import positions as rp  # noqa: E402
from vision import top_calib as tc  # noqa: E402

KEYS = ["pose", "dz_mm", "calib_file", "prior", "min_contrast", "fit_max_rms_mm",
        "recheck_max_mm", "max_width_sd_mm", "max_diff_to_coordinates_mm", "check_file",
        "positions_file", "accuracy_file", "accuracy_along_mm", "accuracy_across_mm",
        "accuracy_positions", "exposure_max_saturated", "exposure_min_p99"]


def gray(path: str) -> np.ndarray:
    img = cv2.imread(path)
    if img is None:
        raise tc.TopError("cannot read %s" % path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)


def top_cfg(cfg: Config) -> dict:
    cfg.require(["vision.top.%s" % k for k in KEYS] + ["layout.pitch_mm", "layout.touching",
                                                         "tiles.thickness_mm", "tiles.height_mm",
                                                         "robot.table_z"])
    if not cfg.get("layout.touching", bool):
        raise ConfigError("vision/top_calib measures the touching row (layout.touching true)")
    return cfg.get("vision.top", dict)


def path_of(p: str) -> str:
    return p if os.path.isabs(p) else os.path.join(HERE, p)


def exposure(g: np.ndarray, top: dict):
    return tc.exposure_problems(g, top["exposure_max_saturated"], top["exposure_min_p99"])


def load_calib(top: dict) -> dict:
    path = path_of(top["calib_file"])
    if not os.path.exists(path):
        raise tc.TopError("%s not found: run tools/top_calib.py fit first" % path)
    with open(path, encoding="utf-8") as fp:
        cal = json.load(fp)
    if [round(v, 2) for v in cal["pose"]] != [round(v, 2) for v in top["pose"]]:
        raise tc.TopError("the calibration was made at pose %s, vision.top.pose is %s: fit again"
                          % (cal["pose"], top["pose"]))
    return cal


def save(path: str, rec: dict, date: str, stem: str) -> str:
    with open(path_of(path), "w", encoding="utf-8") as fp:
        json.dump(rec, fp, indent=1)
    return sl.write_new(os.path.join(sl.data_dir(date), stem), rec)


def row_of(session: dict):
    return (list(session["tile1_xy"]), list(session["tile17_xy"]))


def overlay(path: str, fit: tc.TableFit, extra=None) -> str:
    img = cv2.imread(path)
    for p, f in fit.used:
        cv2.circle(img, tuple(int(round(v)) for v in p), 6, (0, 0, 255), 2)
    for p in (extra or []):
        cv2.drawMarker(img, tuple(int(round(v)) for v in p), (0, 200, 0), cv2.MARKER_CROSS, 24, 2)
    out = os.path.splitext(path)[0] + "_fit.jpg"
    cv2.imwrite(out, img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return out


def cmd_fit(args, cfg, sess) -> int:
    top = top_cfg(cfg)
    row = row_of(sess)
    feats = tc.guide_a_features(cfg.get("layout.pitch_mm", float),
                                cfg.get("tiles.thickness_mm", float))
    start = tc.prior_model(top, row)
    g_lo, g_hi = gray(args.lo), gray(args.hi)
    bad = [p for g in (g_lo, g_hi) for p in exposure(g, top)]
    if bad:
        raise tc.TopError("; ".join(bad))
    if args.anchor:                      # only if the prior start is too far off (STOP below)
        start = tc.model_from_anchor(args.anchor, (g_lo.shape[1], g_lo.shape[0]),
                                     start.mm_per_px(), start.rotation_deg(), start.k1)
    cal = tc.calibrate(g_lo, g_hi, start, top["dz_mm"], top["prior"]["zc_mm"], feats,
                       top["min_contrast"], hi_is_top=args.hi_is_top)
    lo, hi = cal["lo"], cal["hi"]
    nadir_xy = tc.guide_to_robot([cal["nadir"]], *row)[0]
    m = cal["top"].model                 # check / locate use the model at the top pose
    print("top pose image: %s (%s)" % ("--hi" if args.hi_is_top else "--lo",
                                       "the other one %.0f mm %s" % (top["dz_mm"], "lower"
                                                                     if args.hi_is_top else "higher")))
    out = dict(date=sess["date"], made_at=time.strftime("%H:%M:%S"), pose=top["pose"],
               dz_mm=top["dz_mm"], top_image="hi" if args.hi_is_top else "lo",
               images=[args.lo, args.hi], row=[list(r) for r in row],
               k1=m.k1, model=[m.a, m.b, m.tx, m.ty], size=list(m.size),
               nadir_xy=[float(v) for v in nadir_xy], nadir_guide=[float(v) for v in cal["nadir"]],
               zc_mm=float(cal["zc"]),
               camera_above_tcp_mm=round(float(cal["zc"]) - (top["pose"][2]
                                                              - cfg.get("robot.table_z", float)), 1),
               fit_lo=lo.report(), fit_hi=hi.report())
    problems = []
    for name, f in (("low", lo), ("high", hi)):
        if f.rms_mm() > top["fit_max_rms_mm"]:
            problems.append("%s image fit rms %.2f mm > %.2f" % (name, f.rms_mm(),
                                                               top["fit_max_rms_mm"]))
        if any(k.startswith("cross") for k in f.missing):
            problems.append("%s image: a cross of tile 1 / 9 / 17 not found (tiles on the "
                            "guide? it must be empty)" % name)
    print("low image : %s" % lo.report())
    print("high image: %s" % hi.report())
    print("nadir (below the camera) X %.1f Y %.1f; camera height above the table %.1f mm "
          "(%.1f mm above the TCP)" % (nadir_xy[0], nadir_xy[1], cal["zc"],
                                        out["camera_above_tcp_mm"]))
    print("lines found: %s" % overlay(args.hi if args.hi_is_top else args.lo, cal["top"]))
    if problems:
        print("STOP: " + "; ".join(problems) + ". Nothing saved.", file=sys.stderr)
        return 1
    path = path_of(top["calib_file"])
    with open(path, "w", encoding="utf-8") as fp:
        json.dump(out, fp, indent=1)
    print("saved %s  (copy %s)" % (path, sl.write_new(os.path.join(sl.data_dir(sess["date"]),
                                                                    "top_calib"), out)))
    return 0


def cmd_check(args, cfg, sess) -> int:
    top = top_cfg(cfg)
    row = row_of(sess)
    cal = load_calib(top)
    m_cal = tc.retarget(tc.TableModel(cal["k1"], *cal["model"], size=tuple(cal["size"])),
                        cal["row"], row)
    feats = tc.guide_a_features(cfg.get("layout.pitch_mm", float),
                                cfg.get("tiles.thickness_mm", float))
    g = gray(args.image)
    problems = exposure(g, top)
    max_mm = None
    if not problems:
        try:
            fit = tc.refine(g, feats, m_cal, windows=(12.0, 5.0),
                            min_contrast=top["min_contrast"], fix_k1=True)
            crosses = [(p, f) for p, f in fit.used if f.kind.startswith("cross")]
            if len(crosses) < 6:
                problems.append("only %d of 6 cross arms found (is the guide empty?)"
                                % len(crosses))
            else:
                max_mm = max(abs(float(m_cal.to_guide([p])[0][0 if f.coord == "s" else 1])
                                 - f.value) for p, f in crosses)
                if max_mm > top["recheck_max_mm"]:
                    problems.append("crosses %.2f mm from the calibration (max %.2f): camera, "
                                    "pose or guide moved" % (max_mm, top["recheck_max_mm"]))
            print("check fit: %s" % fit.report())
            print("lines found: %s" % overlay(args.image, fit))
        except tc.TopError as exc:
            problems.append(str(exc))
    rec = dict(date=sess["date"], at=time.strftime("%H:%M:%S"), image=args.image,
               ok=not problems, why="; ".join(problems) or None,
               max_mm=None if max_mm is None else round(max_mm, 3), calib_id=rp.calib_id(cal))
    save(top["check_file"], rec, sess["date"], "top_check")
    if not problems:
        print("CHECK PASSED: exposure OK, crosses within %.2f mm of the calibration" % max_mm)
        return 0
    print("CHECK FAILED: %s. The program uses the coordinates today." % rec["why"],
          file=sys.stderr)
    return 1


def cmd_locate(args, cfg, sess) -> int:
    top = top_cfg(cfg)
    row = row_of(sess)
    cal = load_calib(top)
    coords = sl.positions(sess)
    g = gray(args.image)
    problems = exposure(g, top)
    loc = None
    if not problems:
        try:
            loc = tc.locate(g, cal, row, top, cfg.get("layout.pitch_mm", float),
                            cfg.get("tiles.thickness_mm", float), cfg.get("tiles.height_mm", float),
                            coordinates_xy=coords)
            problems += loc.problems
        except tc.TopError as exc:
            problems.append(str(exc))
    rec = dict(date=sess["date"], at=time.strftime("%H:%M:%S"), image=args.image,
               calib_id=rp.calib_id(cal), row=[list(r) for r in row], problems=problems,
               coordinates_xy=[list(c) for c in coords])
    if loc is not None:
        from robot.actions import row_reach_problems
        reach = row_reach_problems(loc.centres_xy, cfg.get_vector("robot.row_reach_mm", 2))
        problems += reach
        rec.update(centres_xy=[list(c) for c in loc.centres_xy], fit=loc.fit.report(),
                   seams_s=loc.tops.seams_s, widths_mm=loc.tops.widths_mm,
                   width_sd_mm=round(loc.tops.width_sd(), 3))
        _, u, nf = tc.guide_axes(*row)
        print(" pos   camera X   camera Y   coord X   coord Y   along   across  (mm)")
        for k, (c, q) in enumerate(zip(loc.centres_xy, coords), 1):
            d = np.subtract(c, q)
            print("  %2d   %8.2f   %8.2f   %7.2f   %7.2f   %+5.2f   %+5.2f"
                  % (k, c[0], c[1], q[0], q[1], d @ u, d @ nf))
        print("guide fit %s; tile widths sd %.2f mm" % (loc.fit.report(), loc.tops.width_sd()))
        if not problems:
            rz = cfg.get("pick.grip_rz", float)
            rx, ry = cfg.get_vector("robot.tool_rx_ry", 2)
            z = cfg.get("robot.safe_z", float)
            print("accuracy test: arm above the camera position (then jog down and centre):")
            for k in top["accuracy_positions"]:
                x, y = loc.centres_xy[k - 1]
                print("  tile %2d: python3 tools/pick_test.py move %.2f %.2f %.1f %.2f %.2f %.2f"
                      % (k, x, y, z, rx, ry, rz))
    print("saved %s" % save(top["positions_file"], rec, sess["date"], "top_locate"))
    if problems:
        print("NOT USABLE: %s. The program uses the coordinates." % "; ".join(problems),
              file=sys.stderr)
        return 1
    print("usable (all checks passed)")
    return 0


def accuracy_entry(loc: dict, pos: int, jog=None, offset=None) -> dict:
    """Error of the camera position of tile `pos` along / across the row (camera - true)."""
    row = loc["row"]
    _, u, nf = tc.guide_axes(*row)
    cam = np.asarray(loc["centres_xy"][pos - 1], np.float64)
    if jog is not None:
        d = cam - np.asarray(jog, np.float64)
        along, across = float(d @ u), float(d @ nf)
    else:
        along, across = float(offset[0]), float(offset[1])
    return dict(camera_xy=[round(float(v), 2) for v in cam],
                jog_xy=None if jog is None else [float(v) for v in jog],
                along_mm=round(along, 2), across_mm=round(across, 2), at=time.strftime("%H:%M:%S"))


def cmd_accuracy(args, cfg, sess) -> int:
    top = top_cfg(cfg)
    cal = load_calib(top)
    with open(path_of(top["positions_file"]), encoding="utf-8") as fp:
        loc = json.load(fp)
    if loc.get("date") != sess["date"] or loc.get("problems") or "centres_xy" not in loc:
        raise tc.TopError("no usable row locate today: run tools/top_calib.py locate first")
    if loc.get("calib_id") != rp.calib_id(cal):
        raise tc.TopError("the row locate used another calibration: run locate again")
    want = list(top["accuracy_positions"])
    if args.pos not in want:
        raise tc.TopError("the accuracy test uses tiles %s" % want)
    if (args.jog is None) == (args.offset is None):
        raise tc.TopError("give either --jog X Y or --offset ALONG ACROSS")
    path = path_of(top["accuracy_file"])
    acc = None
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fp:
            acc = json.load(fp)
    if not acc or acc.get("calib_id") != rp.calib_id(cal) or acc.get("date") != sess["date"]:
        acc = dict(date=sess["date"], calib_id=rp.calib_id(cal), entries={}, passed=False,
                   why="not finished")
    e = accuracy_entry(loc, args.pos, args.jog, args.offset)
    acc["entries"][str(args.pos)] = e
    lim_a, lim_c = top["accuracy_along_mm"], top["accuracy_across_mm"]
    print("tile %d: camera (%.2f, %.2f), error along %+.2f mm (limit +-%.1f), across %+.2f mm "
          "(limit +-%.1f)" % (args.pos, e["camera_xy"][0], e["camera_xy"][1], e["along_mm"],
                              lim_a, e["across_mm"], lim_c))
    missing = [k for k in want if str(k) not in acc["entries"]]
    es = list(acc["entries"].values())
    acc["along_max_mm"] = max(abs(x["along_mm"]) for x in es)
    acc["across_max_mm"] = max(abs(x["across_mm"]) for x in es)
    bad = [k for k, x in acc["entries"].items()
           if abs(x["along_mm"]) > lim_a or abs(x["across_mm"]) > lim_c]
    if bad:
        acc["passed"], acc["why"] = False, ("tile(s) %s outside along +-%.1f / across +-%.1f mm"
                                            % (", ".join(sorted(bad, key=int)), lim_a, lim_c))
    elif missing:
        acc["passed"], acc["why"] = False, "not finished: tiles %s still to measure" % missing
    else:
        acc["passed"], acc["why"] = True, None
    save(top["accuracy_file"], acc, sess["date"], "top_accuracy")
    if acc["passed"]:
        print("ACCURACY TEST PASSED (along max %.2f, across max %.2f mm): camera positions may "
              "be used" % (acc["along_max_mm"], acc["across_max_mm"]))
    elif bad:
        print("ACCURACY TEST FAILED: %s. The program uses the coordinates." % acc["why"])
    else:
        print(acc["why"])
    return 0 if not bad else 1


def cmd_status(args, cfg, sess) -> int:
    pos, why = rp.guide_calib_positions(cfg, args.session, require_today=not args.any_day,
                                        session=sess)
    print("positions: %s\n%s" % (pos.source, why))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=DEFAULT_PATH)
    ap.add_argument("--session", default=sl.SESSION_PATH)
    ap.add_argument("--lab-values", default=sl.LAB_VALUES_PATH)
    ap.add_argument("--any-day", action="store_true", help="tests / offline: old session file")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--lo", required=True)
    f.add_argument("--hi", required=True)
    f.add_argument("--anchor", nargs=2, type=float, metavar=("X", "Y"),
                   help="image point of the tile-1 cross, only if the start is too far off")
    f.add_argument("--hi-is-top", action="store_true",
                   help="backup if TMflow refuses the higher pose: --hi is the top-pose image "
                        "and --lo was taken vision.top.dz_mm LOWER (Zc at the top pose = "
                        "Zc low + dz)")
    c = sub.add_parser("check")
    c.add_argument("--image", required=True)
    lo = sub.add_parser("locate")
    lo.add_argument("--image", required=True)
    a = sub.add_parser("accuracy")
    a.add_argument("--pos", type=int, required=True)
    a.add_argument("--jog", nargs=2, type=float, metavar=("X", "Y"))
    a.add_argument("--offset", nargs=2, type=float, metavar=("ALONG", "ACROSS"),
                   help="camera position minus tile centre, measured with a ruler [mm]")
    sub.add_parser("status")
    args = ap.parse_args(argv)
    try:
        cfg = sl.merged_config(Config.load(args.config), None, sl.load_lab_values(args.lab_values))
        sess = sl.load(args.session, require_today=not args.any_day)
        return {"fit": cmd_fit, "check": cmd_check, "locate": cmd_locate,
                "accuracy": cmd_accuracy, "status": cmd_status}[args.cmd](args, cfg, sess)
    except (tc.TopError, ConfigError, sl.SessionError, rp.PositionError) as exc:
        print("STOP: %s" % exc, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
