"""Offline numbers of the guide-free mode (12/08-12/09). Writes guide_free_1208.txt.

Run: .venv/bin/python data/results/lab_1208/guide_free_1208.py
Inputs: data/lab_1207 (camera/top_touch_45.png, webcam/touch_1, touch_2, touch_gap),
config/top_calib_1207_single.json, config/mahjongmate.json. Synthetic images from
tests/cloth_synth.py. Nothing moves.
"""
import json
import math
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from tests import cloth_synth as cs  # noqa: E402
from vision import neighbour_check as nc  # noqa: E402
from vision import row_locate as rl  # noqa: E402
from vision import webcam_find as wf  # noqa: E402

OUT = []


def say(*a):
    OUT.append(" ".join(str(x) for x in a))
    print(*a)


cfgd = json.load(open(os.path.join(ROOT, "config", "mahjongmate.json"), encoding="utf-8"))
lim = cfgd["vision"]["top"]["free"]
cald = json.load(open(os.path.join(ROOT, "config", "top_calib_1207_single.json")))
cal = rl.Calib.from_json(cald)
img = cv2.imread(os.path.join(ROOT, "data", "lab_1207", "camera", "top_touch_45.png"))
P, T, H = 24.7, 19.3, 32.8
REF1, REF17 = (395.13, 615.93), (110.48, 337.85)   # guide-based locate (guide lines refitted)

say("== 1. calibration 1207_single: sanity checks ==")
say("source image top_touch_45.png %dx%d, pose %s (= vision.top.pose: %s)"
    % (img.shape[1], img.shape[0], cald["pose"], cald["pose"] == cfgd["vision"]["top"]["pose"]))
say("model: k1 %.5f, scale %.5f mm/px, fit rms on the old guide lines 0.20 mm (40 lines, max "
    "0.47; make_calib_1207_single.py)" % (cald["k1"], math.hypot(*cald["model"][:2])))
tcp = cald["pose"][:2]
say("nadir (ESTIMATED = image centre on the table) (%.1f, %.1f); TCP (%.1f, %.1f): camera "
    "%.0f mm from the fingertip axis" % (*cald["nadir_xy"], *tcp,
                                         math.dist(cald["nadir_xy"], tcp)))
say("Zc %.0f mm (ESTIMATED); TCP height above the table %.1f mm (682.27 - table_z 107.2); "
    "camera above the fingertip by Zc - that = %.0f mm"
    % (cald["zc_mm"], 682.27 - 107.2, cald["zc_mm"] - (682.27 - 107.2)))
ex = rl.locate_row(img, cal, P, T, H, lim)
say("exposure on the tile tops: %s -> %s" % (ex.exposure, ex.exposure_state))

say("\n== 2. guide-free locate (no guide lines) vs the guide-based result ==")
t0 = time.time()
r = rl.locate_row(img, cal, P, T, H, lim)
dt = time.time() - t0
say("tiles %s, seams %d/%d, width sd %.3f mm, line rms %.2f mm (max %.2f), row %.2f deg, "
    "%.2f s" % (rl._ranges(r.standing()), r.n_seams, r.n_seams_expected, r.width_sd(),
                r.line_resid_mm, r.max_line_dev_mm, r.row_deg, dt))
say("raw comb pitch %.3f mm -> row length %.1f mm (17 x 24.7 = 419.9): %+.2f %%"
    % (r.pitch_mm, r.row_length_mm(), 100 * (r.pitch_mm / P - 1)))
say("tile 1 %s vs guide-based %s: %.2f mm; tile 17 %s vs %s: %.2f mm"
    % (np.round(r.centres_xy[0], 2).tolist(), REF1, math.dist(r.centres_xy[0], REF1),
       np.round(r.centres_xy[16], 2).tolist(), REF17, math.dist(r.centres_xy[16], REF17)))
rs, cal2 = rl.locate_with_scale(img, cal, P, T, H, lim)
say("with the scale self-correction: factor %.4f, pitch after %.3f mm, tile 1 moves %.2f mm, "
    "tile 17 %.2f mm" % (cal2.scale, rs.pitch_mm, math.dist(rs.centres_xy[0], r.centres_xy[0]),
                         math.dist(rs.centres_xy[16], r.centres_xy[16])))
c9 = rs.centres_xy[8]
g9 = np.add(cfgd["layout"]["method_b_tile1_xy"], cfgd["layout"]["method_b_tile17_xy"]) / 2
say("tile 9 (%.1f, %.1f) vs guide-A box 9 (%.1f, %.1f): %.1f mm (the 12/07 row lay on the "
    "OLD spaced guide, not on guide A)" % (*c9, *g9, math.dist(c9, g9)))

say("\n== 3. synthetic bare cloth (paper -> cloth of the same image) ==")
cl = cs.top_cloth(cal, r.centres_st, r.info["dir_st"])
r2 = rl.locate_row(cl, cal, P, T, H, lim)
say("cloth: tiles %s, seams %d, max diff to the paper result %.2f mm"
    % (rl._ranges(r2.standing()), r2.n_seams,
       np.abs(np.subtract(r2.centres_xy, r.centres_xy)).max()))
gap = cs.remove_tile(cl, cal, r.centres_st[8], r.info["dir_st"])
r3 = rl.locate_row(gap, cal, P, T, H, lim)
say("cloth, tile 9 removed: tiles %s, seams %d of %d expected"
    % (rl._ranges(r3.standing()), r3.n_seams, r3.n_seams_expected))

say("\n== 4. scale self-correction on scaled images (about the image centre) ==")
for f in (0.98, 0.99, 1.01, 1.02, 1.04):
    im = cs.scaled(img, f)
    raw = rl.locate_row(im, cal, P, T, H, lim)
    res, c = rl.locate_with_scale(im, cal, P, T, H, lim)
    dn = np.linalg.norm(np.subtract(raw.centres_xy, rs.centres_xy), axis=1)
    ds = np.linalg.norm(np.subtract(res.centres_xy, rs.centres_xy), axis=1)
    say("x%.2f: without correction max %.2f mm; with: max %.2f mean %.2f mm; pitch error %s %% "
        "-> %s %%; problems %s" % (f, dn.max(), ds.max(), ds.mean(),
                                   res.info.get("scale_error_pct"),
                                   res.info.get("scale_error_after_pct"), res.problems or "none"))

say("\n== 5. webcam auto-find (no click) vs the 12/07 clicks ==")
gt = np.array(json.load(open(os.path.join(ROOT, "data", "results", "lab_1207",
                                          "touch_webcam_1207.json")))["points_touch"])
web = os.path.join(ROOT, "data", "lab_1207", "webcam")
for name in ("touch_1", "touch_2"):
    for kind, im in (("paper", cv2.imread(os.path.join(web, name + ".png"))),
                     ("cloth (synthetic)", cs.webcam_cloth(name))):
        t0 = time.time()
        pts, rep = wf.find_faces(im)
        d = np.asarray(pts) - gt
        say("%s %s: %s, seams %d/16, fit %.2f px, |du| max %.1f px (pitch 75.6 px), mean du "
            "%+.1f, |dv| max %.1f px, %.2f s" % (name, kind, rep["found_by"], rep["seams_found"],
                                                 rep["resid_px"], np.abs(d[:, 0]).max(),
                                                 d[:, 0].mean(), np.abs(d[:, 1]).max(),
                                                 time.time() - t0))
try:
    wf.find_faces(cv2.imread(os.path.join(web, "touch_gap.png")))
    say("touch_gap: FOUND (wrong)")
except wf.FindError as e:
    say("touch_gap (row with a gap): refused -> click fallback (%s)" % str(e)[:80])

say("\n== 6. neighbour check after a pick (NCC of the neighbour faces) ==")
a, b, g = (cv2.imread(os.path.join(web, n + ".png")) for n in ("touch_1", "touch_2", "touch_gap"))
pts, _ = wf.find_faces(a)
s_same = nc.neighbour_scores(a, b, pts, range(1, 18))
s_gap = nc.neighbour_scores(a, g, pts, range(1, 18))
say("same row, two images: min %.3f; touch_gap: slots 6 / 12 (changed) %.3f / %.3f, others "
    "min %.3f; threshold 0.90 (PROPOSED)"
    % (min(s_same.values()), s_gap[6], s_gap[12],
       min(v for k, v in s_gap.items() if k not in (6, 12))))

say("\n== 7. what offline data cannot prove ==")
for line in (
        "- the true tile positions on the table: every number above compares the camera with "
        "itself or with the guide-based result, which shares Zc 700 and the nadir; only the "
        "lab B accuracy test (arm at the tile-top centre) measures the error;",
        "- the camera height (scale) and the nadir: the row as a ruler fixes the scale per "
        "look; an offset of the whole row (nadir, camera mounting) is invisible in the image "
        "and is set only by the accuracy test;",
        "- the bare black cloth: no image of tiles on the cloth exists from either camera; "
        "the synthetic cloth keeps the real tiles but not the real shading, shadows or edges;",
        "- the center-area outline at the photo pose: predicted from the top-pose calibration "
        "(same Z and tilt, RZ 45 -> 135), never measured;",
        "- the neighbour threshold 0.90: from two 12/07 images; arm vibration, light changes "
        "and real small pushes are not in the data;",
        "- light at the demo, other teams' changes of job1, a row placed far from the 12/07 "
        "area (checked: +-50 mm of the tested area after the accuracy test)."):
    say(line)

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "guide_free_1208.txt"), "w",
          encoding="utf-8") as fp:
    fp.write("\n".join(OUT) + "\n")
