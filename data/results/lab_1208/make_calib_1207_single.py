"""Writes config/top_calib_1207_single.json (and config/top_calib.json if missing): the
guide-free calibration "1207_single" (12/08).

Source: data/lab_1207/camera/top_touch_45.png, snapped at vision.top.pose over the old
spaced guide placed by method B (old_row = layout tile 1 / tile 17 of 12/02-12/07). The table
model = vision.top.prior (k1 + similarity, refitted here on the old guide lines; fit rms
0.20 mm). Frame = old_row, so the model maps image -> robot X, Y on the table plane.
ESTIMATED, not measured: Zc 700 mm (camera height above the table, from the 420 mm row with
another lens fit) and the nadir = the table point at the image centre.

Run: .venv/bin/python data/results/lab_1208/make_calib_1207_single.py
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from vision import top_calib as tc  # noqa: E402

cfg = json.load(open(os.path.join(ROOT, "config", "mahjongmate.json"), encoding="utf-8"))
top = cfg["vision"]["top"]
p = top["prior"]
img = os.path.join(ROOT, "data", "lab_1207", "camera", "top_touch_45.png")
g = cv2.cvtColor(cv2.imread(img), cv2.COLOR_BGR2GRAY).astype(np.float32)
start = tc.TableModel(p["k1"], p["a"], p["b"], p["tx"], p["ty"], tuple(p["size"]))
fit = tc.refine(g, tc.spaced_features(), start)
m = fit.model
w, h = m.size
nadir_st = m.to_guide([[w / 2.0, h / 2.0]])[0]
old = p["old_row"]
out = dict(
    calib_id="1207_single",
    _comment=("Guide-free calibration: one image (data/lab_1207/camera/"
              "top_touch_45.png) at vision.top.pose over the old method-B guide. row = the "
              "reference frame in robot X, Y (old method-B tile 1 / tile 17), not a guide on "
              "the table. ESTIMATED: zc_mm (camera height above the table) and the nadir "
              "(table point below the camera, assumed at the image centre). The per-look "
              "scale self-correction (the touching row as a ruler) and the lab B accuracy test "
              "(offset) correct both; the refined calibration gets a new calib_id."),
    date="2026-12-07", made_at="20:25:50", source_image="data/lab_1207/camera/top_touch_45.png",
    pose=top["pose"], k1=m.k1, model=[m.a, m.b, m.tx, m.ty], size=list(m.size),
    row=[list(r) for r in old],
    nadir_xy=[float(v) for v in tc.guide_to_robot([nadir_st], *old)[0]],
    nadir_guide=[float(v) for v in nadir_st], zc_mm=700.0,
    estimated=["zc_mm", "nadir_xy"],
    fit=fit.report(),
    post=dict(d_st=[0.0, 0.0], f=1.0),
)
path = os.path.join(ROOT, "config", "top_calib_1207_single.json")
with open(path, "w", encoding="utf-8") as fp:
    json.dump(out, fp, indent=1)
print("wrote", path, fit.report())
live = os.path.join(ROOT, "config", "top_calib.json")
if not os.path.exists(live):
    with open(live, "w", encoding="utf-8") as fp:
        json.dump(out, fp, indent=1)
    print("wrote", live)
