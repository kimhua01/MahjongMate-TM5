"""12/05: hand-row occupancy before (fixed ivory_v_min 140, blob) and after (relative to the
other tiles, geometric face windows; vision/hand_row.py). Run from the repo root:
  .venv/bin/python data/results/lab_1203/occupancy_1205.py

Real images: the six 12/03 images with the clicked-point placement (labels_A, labels_A_flip,
labels_B, labels_B_flip, row_17_retake, row_17_armpose) and the three 12/02 images (labels_A,
labels_B, row_17). In all of them every position 1-17 holds a standing tile (checked by eye
on the images): truth = 17 standing. 12/03 row_17.png is left out (taken before the webcam
was moved; the points do not fit it).
Geometry: 12/03 = the columns geometry stored in session_layout_163753_geo.json; 12/02 =
centres from the 12/02 session points, bottom from the 12/03 height / width ratio (the 排尺
hides the 12/02 bottoms), as in classify_1203.py.

No image has an EMPTY position. Stand-in ("hole"): a copy of the image where the front face
of position k is replaced by the scene one face height above it (warped quad to quad):
what is behind the row (rack, people, wall, objects), the other 16 tiles unchanged. This is
harder than a real empty box (which would show mostly the table and the guide paper just
behind the row), so it is a pessimistic check only. 17 holes per image, one at a time.
"""
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, ".")
import importlib.util  # noqa: E402

from common.config import DEFAULT_PATH, Config  # noqa: E402
from robot.positions import SessionLayoutPositions  # noqa: E402
from vision.face_geometry import FaceGeometry  # noqa: E402
from vision.hand_row import HandRowReader  # noqa: E402

HERE = "data/results/lab_1203"
spec = importlib.util.spec_from_file_location("c", os.path.join(HERE, "classify_1203.py"))
c = importlib.util.module_from_spec(spec)
sys.argv = [sys.argv[0], HERE]
spec.loader.exec_module(c)


def old_reader_class():
    """vision/hand_row.py as committed in ede8ec9 (before this change)."""
    import subprocess
    src = subprocess.run(["git", "show", "ede8ec9:vision/hand_row.py"], capture_output=True,
                         text=True, check=True).stdout
    for a in ("face_geometry", "row_points", "tile_reader"):
        src = src.replace("from .%s import" % a, "from vision.%s import" % a)
    mod = type(sys)("hand_row_old")
    sys.modules["hand_row_old"] = mod
    exec(compile(src, "hand_row_old.py", "exec"), mod.__dict__)
    return mod.HandRowReader


def setups():
    with open(os.path.join(HERE, "session_layout_163753_geo.json"), encoding="utf-8") as fp:
        s03 = json.load(fp)
    g03 = FaceGeometry.from_dict(s03["webcam"]["face_geometry"])
    ratio = [g03.height(k) / g03.widths[k] for k in range(17)]
    g02t = c.geometry("1202", bottom_from=(100.0, 0.0))       # centres / widths only
    u = [p[0] for p in g02t.centres]
    hb, ha = np.polyfit(u, [ratio[k] * g02t.widths[k] for k in range(17)], 1)
    g02 = c.geometry("1202", bottom_from=(ha, hb))
    with open("data/lab_1202/session_layout_210807.json", encoding="utf-8") as fp:
        s02 = json.load(fp)
    out = []
    for day, sess, geo, names in (
            ("1203", s03, g03, ["labels_A", "labels_A_flip", "labels_B", "labels_B_flip",
                                "row_17_retake", "row_17_armpose"]),
            ("1202", s02, g02, ["labels_A", "labels_B", "row_17"])):
        pts = SessionLayoutPositions(data=sess).xy()
        spacing = [float(np.hypot(a[0] - b[0], a[1] - b[1])) for a, b in zip(pts, pts[1:])]
        out.append((day, sess["webcam"], spacing, geo, names))
    return out


def hole(img, geo, k):
    q = np.float32(geo.quad(k))
    src = q - np.float32([0, geo.height(k)])
    H = cv2.getPerspectiveTransform(src, q)
    warped = cv2.warpPerspective(img, H, (img.shape[1], img.shape[0]))
    m = np.zeros(img.shape[:2], np.uint8)
    cv2.fillConvexPoly(m, np.round(q).astype(np.int32), 1)
    out = img.copy()
    out[m > 0] = warped[m > 0]
    return out


def fmt(standing):
    s = set(standing)
    return "".join("S" if p in s else "." for p in range(1, 18))


def main():
    cfg = Config.load(DEFAULT_PATH)
    Old = old_reader_class()
    lines = ["Hand-row occupancy, before (fixed ivory_v_min %d, blob) / after (relative, face "
             "windows: occ_rel_v %.2f-%.2f, occ_rel_s %.2f-%.2f, occ_min_face_frac %.2f, "
             "occ_min_group %d)"
             % (cfg.get("vision.hand_camera.ivory_v_min"),
                cfg.get("vision.hand_camera.occ_rel_v_min"),
                cfg.get("vision.hand_camera.occ_rel_v_max"),
                cfg.get("vision.hand_camera.occ_rel_s_min"),
                cfg.get("vision.hand_camera.occ_rel_s_max"),
                cfg.get("vision.hand_camera.occ_min_face_frac"),
                cfg.get("vision.hand_camera.occ_min_group")),
             "Per position 1 -> 17: S = standing, . = empty. Truth: all 17 standing.", ""]
    res = dict(real={}, holes={})
    tot = dict(old=0, new=0, n=0, old_hole=0, new_hole=0, nh=0)
    off_diff, times = [], []
    hole_fp = dict(old=[], new=[])
    for day, cam, spacing, geo, names in setups():
        old = Old(cfg, cam["points_px"], cam["size_px"], spacing)
        new = HandRowReader(cfg, cam["points_px"], cam["size_px"], spacing, None, geo)
        for name in names:
            img = cv2.imread("data/lab_%s/webcam/%s.png" % (day, name))
            ro = old.read(img)
            t0 = time.perf_counter()
            rn = new.read(img)
            times.append(time.perf_counter() - t0)
            occ = rn.occupancy
            lines.append("%s %-15s before %s %2d/17   after %s %2d/17   ref B %s S %s group %d"
                         % (day, name, fmt(ro.standing), len(ro.standing), fmt(rn.standing),
                            len(rn.standing), occ["reference"].get("B"),
                            occ["reference"].get("S"), len(occ["reference"]["group"])))
            low = sorted(occ["positions"], key=lambda d: d["cover"])[:2]
            lines.append("    after, per position b/B: %s" % " ".join(
                "%.2f" % d["b"] for d in occ["positions"]))
            lines.append("    after, per position s/S: %s" % " ".join(
                "%.2f" % d["s"] for d in occ["positions"]))
            lines.append("    after, face cover:       %s   (lowest %s)" % (
                " ".join("%.2f" % d["cover"] for d in occ["positions"]),
                ", ".join("pos %d %.2f" % (d["pos"], d["cover"]) for d in low)))
            both = sorted(set(ro.standing) & set(rn.standing))
            dd = [abs(ro.offsets[p] - rn.offsets[p]) for p in both]
            off_diff += dd
            lines.append("    offset before vs after (both standing, %d): max diff %.2f mm"
                         % (len(both), max(dd) if dd else float("nan")))
            lines.append("    offsets mm before: %s" % " ".join(
                "%.1f" % ro.offsets[p] if p in ro.offsets else "-" for p in range(1, 18)))
            lines.append("    offsets mm after:  %s" % " ".join(
                "%.1f" % rn.offsets[p] if p in rn.offsets else "-" for p in range(1, 18)))
            if day == "1203" and name == "row_17_armpose":
                vis = img.copy()
                for p in range(1, 18):
                    cv2.polylines(vis, [np.int32(geo.quad(p - 1))], True, (255, 0, 0), 1)
                    if p in ro.boxes:
                        x, y, w, h = ro.boxes[p]
                        cv2.rectangle(vis, (x, y + 2), (x + w, y + h), (0, 0, 255), 1)
                    if p in rn.boxes:
                        x, y, w, h = rn.boxes[p]
                        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 200, 0), 2)
                y0 = int(min(c[1] for c in geo.centres) - 140)
                cv2.imwrite(os.path.join(HERE, "occupancy_armpose_1205.png"),
                            vis[y0:y0 + 300])
            tot["old"] += len(ro.standing)
            tot["new"] += len(rn.standing)
            tot["n"] += 17
            res["real"]["%s/%s" % (day, name)] = dict(
                before=ro.standing, after=rn.standing, offsets_before=ro.offsets,
                offsets_after=rn.offsets, occupancy=occ)
            hb, ha = [], []
            for k in range(17):
                im = hole(img, geo, k)
                so, sn = old.read(im).standing, new.read(im).standing
                tot["nh"] += 1
                for key, st, lst in (("old", so, hb), ("new", sn, ha)):
                    if k + 1 in st:
                        tot[key + "_hole"] += 1
                        lst.append(k + 1)
                        hole_fp[key].append("%s/%s pos %d" % (day, name, k + 1))
                    missed = sorted(set(range(1, 18)) - set(st) - {k + 1})
                    if missed:
                        hole_fp[key].append("%s/%s hole %d: tile missed at %s"
                                            % (day, name, k + 1, missed))
            res["holes"]["%s/%s" % (day, name)] = dict(before=hb, after=ha)
            lines.append("    holes called standing: before %s, after %s" % (hb or "none",
                                                                             ha or "none"))
    lines += ["", "Picture: occupancy_armpose_1205.png (blue = geometric face, red = old blob box, "
              "green = new face span x face rows).",
              "Real images: standing found before %d/%d, after %d/%d"
              % (tot["old"], tot["n"], tot["new"], tot["n"]),
              "Offsets, positions standing in both: max |before - after| %.2f mm, median %.2f mm"
              % (max(off_diff), float(np.median(off_diff))),
              "Hole stand-in (one face replaced by the scene above it, %d cases): called "
              "standing before %d, after %d" % (tot["nh"], tot["old_hole"], tot["new_hole"]),
              "  before: " + ("; ".join(hole_fp["old"]) or "none"),
              "  after:  " + ("; ".join(hole_fp["new"]) or "none"),
              "Time, after (occupancy of 17 positions, no reads): %.3f-%.3f s"
              % (min(times), max(times))]
    with open(os.path.join(HERE, "occupancy_1205.json"), "w", encoding="utf-8") as fp:
        json.dump(res, fp, indent=1, ensure_ascii=False)
    with open(os.path.join(HERE, "occupancy_1205.txt"), "w", encoding="utf-8") as fp:
        fp.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
