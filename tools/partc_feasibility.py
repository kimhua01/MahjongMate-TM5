"""Part C feasibility on the lab top-down images. Laptop only, nothing moves.

  .venv/bin/python tools/partc_feasibility.py --lab data/lab_1202
        uses (as the lab procedure saves them):
          camera/row_top_guide.png, camera/row_top_17.png, camera/row_top_gaps.png
          session_layout_*.json  (the newest one: the row taught that session)
          report.txt             row_top_pose -> TCP Z of the top-down pose
  options: --guide / --full / --gaps / --session  (other files than in --lab)
           --tcp-z Z      (instead of row_top_pose in report.txt)
           --zc Zc        (use this camera height instead of the estimate)
           --pos1 left|right  (image side of position 1, default left)
           --crosses FILE (JSON list of 17 [u, v] guide crosses, position 1 first,
                           if the automatic search fails)
           --out DIR      (default: <lab>/partc_HHMMSS, a new folder)

Camera height Zc above the table: estimated from the images (12/01), starting
from TCP Z - robot.table_z. The report prints offset = Zc_est - (TCP Z - table_z), the
camera's height above the TCP, to store once for part C. Writes report.txt, result.json,
row_top_17_marked.png, row_top_gaps_marked.png. Method: vision/row_top.py.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from common import session_layout as sl  # noqa: E402
from common.config import DEFAULT_PATH, Config, ConfigError  # noqa: E402
from tools import lab_files as lf  # noqa: E402
from tools import make_placement_guide as guide_pdf  # noqa: E402
from vision.row_top import N, RowTop, RowTopError, find_crosses  # noqa: E402

GAPS = [4, 9, 15]


def bar_starts():
    """Row coordinate (mm from tile 1) where each sheet's 100 mm bar starts, and its
    across position (face side), as tools/make_placement_guide.py prints them."""
    out = []
    for i, (s0, _, x0) in enumerate(guide_pdf.sheets()):
        bx = 40.0 if i == 0 else 40.0 + guide_pdf.CUT_X
        out.append(s0 + (bx - x0))
    return out, 35.0 - guide_pdf.ROW_Y


def tcp_z_from_report(lab: str) -> float:
    """TCP Z of the (first) row_top_pose in report.txt."""
    text = lf.report_value(lab, "row_top_pose")
    nums = re.findall(r"-?\d+(?:\.\d+)?", text)
    if len(nums) < 6:
        raise RowTopError("report.txt row_top_pose needs X Y Z RX RY RZ, got %r (or give "
                          "--tcp-z)" % text)
    if len(nums) > 6:
        print("note: row_top_pose has %d numbers (two poses?); the first pose is used"
              % len(nums))
    return float(nums[2])


def _read(path):
    img = cv2.imread(path)
    if img is None:
        raise RowTopError("%s could not be read" % path)
    return img


def _mark(img, rt: RowTop, res):
    out = img.copy()
    for u, v in rt.crosses:
        cv2.drawMarker(out, (int(round(u)), int(round(v))), (0, 0, 255), cv2.MARKER_CROSS, 12, 1)
    for p, r in res.pos.items():
        if r.present:
            u, v = rt.inverse_top(p, r, res.zc_mm)
            cv2.circle(out, (int(round(u)), int(round(v))), 5, (255, 0, 0), 2)
            cv2.putText(out, str(p), (int(u) - 6, int(v) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (255, 0, 0), 1, cv2.LINE_AA)
    return out


def _stats(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    return dict(max_abs=round(float(max(abs(v) for v in vals)), 2),
                rms=round(float(np.sqrt(np.mean(np.square(vals)))), 2), n=len(vals))


def analyse(cfg, session, guide, full, gaps, tcp_z=None, zc=None, pos1="left", crosses=None):
    taught = sl.positions(session)
    crosses = crosses or find_crosses(guide)
    h, w = full.shape[:2]
    rt = RowTop(cfg, taught, crosses, (w, h), pos1)
    table_z = cfg.get("robot.table_z", float)
    if zc is None and tcp_z is None:
        raise RowTopError("give --tcp-z (or row_top_pose in report.txt) or --zc")
    zc0 = zc if zc is not None else tcp_z - table_z
    est = rt.estimate(full, zc0)
    use_zc = zc if zc is not None else (est["zc_mm"] or zc0)
    nadir = est["nadir_along_px"] or 0.0
    r_c = rt.measure(full, use_zc)                       # image-centre correction
    r_n = rt.measure(full, use_zc, nadir)                # estimated-nadir correction
    r_g = rt.measure(gaps, use_zc, nadir)
    sep = rt.separated(use_zc, nadir)
    bars, bar_across = bar_starts()
    out = dict(zc_mm_used=round(use_zc, 1), zc_source="given" if zc is not None else (
        "estimate" if est["zc_mm"] else "TCP Z - table_z (estimate failed)"),
        tcp_z=tcp_z, table_z=table_z, estimate=est, image_size=[w, h], pos1=pos1,
        cross_fit=dict(mm_per_px=round(rt.fit.mm_per_px, 4), rms_mm=round(rt.fit.rms_mm, 2),
                       max_mm=round(rt.fit.max_mm, 2)),
        scales=rt.guide_scales(guide, bars, bar_across),
        separated=sep, separation_limit_mm=round(use_zc * rt.gap / rt.h, 1))
    if est["zc_mm"] and tcp_z is not None:
        out["camera_offset_mm"] = round(est["zc_mm"] - (tcp_z - table_z), 1)
    if est["nadir_along_px"] is not None:
        out["centre_vs_nadir_mm"] = round(abs(nadir) * rt.h / use_zc * rt.fit.mm_per_px, 2)
    pos = {}
    for p in range(1, N + 1):
        a, b = r_c.pos[p], r_n.pos[p]
        pos[p] = dict(present=b.present, separated=p in sep, merged=b.merged,
                      area_window_mm2=b.area_window_mm2, area_clip_mm2=b.area_clip_mm2,
                      along_window=b.along_window, along_clip=b.along_clip,
                      along_edge=b.along_edge, along_edge_image_centre=a.along_edge,
                      across_clip=b.across_clip)
    out["positions"] = pos
    out["across_minus_median"] = r_n.across_minus_median()
    a9 = pos[9]["area_window_mm2"]
    out["area_ratio_vs_9"] = {p: (round(float(pos[p]["area_window_mm2"] / a9), 2) if a9 else None)
                              for p in (1, 17)}
    good = [p for p in sep if pos[p]["present"] and not pos[p]["merged"]]
    out["usable"] = sorted(good)
    for name, key in (("window", "along_window"), ("clip", "along_clip"),
                      ("edge", "along_edge"), ("edge_image_centre", "along_edge_image_centre")):
        out["along_" + name] = dict(all=_stats([pos[p][key] for p in pos]),
                                    separated=_stats([pos[p][key] for p in good]))
    out["gaps"] = dict(empty=r_g.empty, expected_empty=GAPS, ok=r_g.empty == GAPS)
    return out, rt, r_n, r_g


def report_text(res: dict) -> str:
    est, sc, pos = res["estimate"], res["scales"], res["positions"]
    L = ["Part C feasibility",
         "Camera height Zc used: %.0f mm (%s); TCP Z %s, table Z %.1f"
         % (res["zc_mm_used"], res["zc_source"], res["tcp_z"], res["table_z"])]
    if est["zc_mm"]:
        L.append("  estimate from the images: Zc %.0f +- %.0f mm (1 sd of the fit; k %.4f), nadir "
                 "%.0f px from the image centre along the row, from positions %s"
                 % (est["zc_mm"], est["zc_sd_mm"], est["k"], est["nadir_along_px"], est["used"]))
    if "camera_offset_mm" in res:
        L.append("  camera height above the TCP: offset = Zc_est - (TCP Z - table Z) = %.1f +- "
                 "%.0f mm (store once for part C)" % (res["camera_offset_mm"], est["zc_sd_mm"]))
    if "centre_vs_nadir_mm" in res:
        L.append("  image-centre approximation: error about %.2f mm (|N - c| * H / Zc)"
                 % res["centre_vs_nadir_mm"])
    cf = res["cross_fit"]
    L.append("Cross fit (17 collinear crosses, mirrored similarity): %.4f mm/px, RMS %.2f, max "
             "%.2f mm" % (cf["mm_per_px"], cf["rms_mm"], cf["max_mm"]))
    L.append("Scale check (report only; the fit assumes across = along):")
    L.append("  box lines: along %s, across %s mm/px, across / along = %s"
             % (sc["boxes_along_mm_per_px"], sc["boxes_across_mm_per_px"],
                sc.get("across_over_along")))
    for b in sc["bars"]:
        if b["mm_per_px"]:
            L.append("  100 mm bar sheet %d: %.5f mm/px (cross fit / bar = %.4f; ticks within "
                     "%.2f px of a straight line)" % (b["sheet"], b["mm_per_px"],
                                                      cf["mm_per_px"] / b["mm_per_px"],
                                                      b["tick_resid_px"]))
        else:
            L.append("  100 mm bar sheet %d: %s" % (b["sheet"], b["why"]))
    L.append("Separated positions (gap still seen; limit %.0f mm from the nadir): %s"
             % (res["separation_limit_mm"], res["separated"]))
    r = res["area_ratio_vs_9"]
    L.append("Green area (window) vs position 9: pos 1 x%s, pos 17 x%s%s"
             % (r[1], r[17], "  -> back / end faces seen: use the clip values"
                if any(v and v > 1.15 for v in r.values()) else ""))
    L.append("Along the row = tile centre - taught position [mm] (the error if the tiles stand "
             "on their crosses):")
    for name, label in (("window", "window (+-pitch/2)"),
                        ("clip", "clip (top face + margin)"),
                        ("edge", "edge (far edge - W/2)"),
                        ("edge_image_centre", "edge, image centre instead of nadir")):
        st = res["along_" + name]
        L.append("  %-38s all %s; separated, not merged %s" % (label + ":", st["all"],
                                                              st["separated"]))
    L.append("  pos  sep  merged  area_win  area_clip  along_win  along_clip  along_edge  "
             "across  across-median")
    amm = res["across_minus_median"]
    for p in range(1, N + 1):
        q = pos[p]
        if q["present"]:
            edge = "merged" if q["along_edge"] is None else "%.2f" % q["along_edge"]
            L.append("  %3d  %-3s  %-6s  %8.0f  %9.0f  %9.2f  %10.2f  %10s  %6.2f  %8.2f"
                     % (p, "yes" if q["separated"] else "no", "yes" if q["merged"] else "no",
                        q["area_window_mm2"], q["area_clip_mm2"], q["along_window"],
                        q["along_clip"], edge, q["across_clip"], amm[p]))
        else:
            L.append("  %3d  %-3s  not found" % (p, "yes" if q["separated"] else "no"))
    g = res["gaps"]
    L.append("row_top_gaps: empty %s (expected %s): %s"
             % (g["empty"], g["expected_empty"], "OK" if g["ok"] else "NOT OK"))
    st = res["along_edge"]["separated"]
    L.append("Result: one pose measures positions %s (edge method: %s); the other positions "
             "need another pose (e.g. above 5 and 13)" % (res["usable"], st))
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lab", help="data/lab_MMDD folder as the lab procedure saves it")
    ap.add_argument("--guide")
    ap.add_argument("--full")
    ap.add_argument("--gaps")
    ap.add_argument("--session")
    ap.add_argument("--tcp-z", type=float)
    ap.add_argument("--zc", type=float, help="camera height above the table, mm (else estimated)")
    ap.add_argument("--pos1", choices=["left", "right"], default="left")
    ap.add_argument("--crosses", help="JSON file: 17 [u, v], position 1 first")
    ap.add_argument("--config", default=DEFAULT_PATH)
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    try:
        lab = args.lab
        if lab is None and not all((args.guide, args.full, args.gaps, args.session)):
            raise RowTopError("give --lab, or all of --guide --full --gaps --session")
        paths = dict(guide=args.guide or lf.camera(lab, "row_top_guide"),
                     full=args.full or lf.camera(lab, "row_top_17"),
                     gaps=args.gaps or lf.camera(lab, "row_top_gaps"),
                     session=args.session or lf.newest_session(lab))
        tcp_z = args.tcp_z
        if tcp_z is None and args.zc is None and lab:
            tcp_z = tcp_z_from_report(lab)
        cfg = Config.load(args.config)
        session = sl.load(paths["session"], require_today=False)
        crosses = None
        if args.crosses:
            with open(args.crosses, encoding="utf-8") as fp:
                crosses = json.load(fp)
            if args.pos1 == "right":
                crosses = crosses[::-1]          # RowTop expects left to right + pos1
        imgs = [_read(paths[k]) for k in ("guide", "full", "gaps")]
        res, rt, r17, rg = analyse(cfg, session, *imgs, tcp_z=tcp_z, zc=args.zc,
                                   pos1=args.pos1, crosses=crosses)
    except (RowTopError, lf.LabFileError, ConfigError, sl.SessionError, ValueError) as exc:
        print("STOP: %s" % exc, file=sys.stderr)
        return 1
    out = args.out or os.path.join(lab or os.path.dirname(os.path.abspath(paths["full"])),
                                   "partc_%s" % time.strftime("%H%M%S"))
    if os.path.exists(out):
        print("STOP: %s exists; choose another --out" % out, file=sys.stderr)
        return 1
    os.makedirs(out)
    text = report_text(res)
    with open(os.path.join(out, "report.txt"), "w", encoding="utf-8") as fp:
        fp.write(text + "\n")
    with open(os.path.join(out, "result.json"), "w", encoding="utf-8") as fp:
        json.dump(dict(res, session=os.path.abspath(paths["session"]),
                       images={k: os.path.abspath(paths[k]) for k in ("guide", "full", "gaps")}),
                  fp, indent=1)
    cv2.imwrite(os.path.join(out, "row_top_17_marked.png"), _mark(imgs[1], rt, r17))
    cv2.imwrite(os.path.join(out, "row_top_gaps_marked.png"), _mark(imgs[2], rt, rg))
    print(text)
    print("written: %s" % out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
