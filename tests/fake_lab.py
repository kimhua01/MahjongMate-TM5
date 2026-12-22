"""A fake data/lab_MMDD/ folder laid out exactly as the teammates save it in the lab.

  report.txt                       = tests/fixtures/report_template_short.txt (cp -n), with
                                     the lines the tools read filled in (row_top_pose)
  session_layout_101500.json       copy from `session_setup.py teach` (no webcam points)
  session_layout_103000.json       copy from `session_setup.py columns` (webcam points)
  webcam/row_17.png, labels_A.png, labels_B.png       (webcam_grab.py grab --name ...)
  camera/row_top_guide.png, row_top_17.png, row_top_gaps.png   (pick_test.py snap --name ...)
Images are synthetic (tests/synth.py, tests/top_synth.py): webcam 1920 x 1080, TM camera
2592 x 2006 (HW3 size) at about 0.25 mm/px. The camera is CAMERA_OFFSET_MM above the TCP,
so the TCP Z written in row_top_pose is Zc + table Z - offset.
"""
import json
import os

import cv2

from common import session_layout as sl
from tests import synth
from tests.top_synth import TopCamera
from tools import make_webcam_templates as mwt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATE = "2026-12-02"
ZC, CAMERA_OFFSET_MM, TABLE_Z = 560.0, 80.0, 107.2
TCP_Z = ZC + TABLE_Z - CAMERA_OFFSET_MM
ALONG = [1.5, -2.0, 0.5, 0.0, 1.0, -1.0, 2.0, 0.0, -0.5, 1.5, -1.5, 0.5, 2.0, -2.0, 0.0, 1.0, -1.0]


def build(data_root: str, date: str = DATE) -> str:
    """Write the fake folder data_root/lab_MMDD/ and return its path."""
    lab = os.path.join(data_root, "lab_%s%s" % (date[5:7], date[8:10]))
    os.makedirs(os.path.join(lab, "webcam"))
    os.makedirs(os.path.join(lab, "camera"))
    # record sheet, as `cp -n report_template.txt data/lab_MMDD/report.txt` + filled lines
    tpl = open(os.path.join(ROOT, "tests", "fixtures", "report_template_short.txt"),
               encoding="utf-8").read().splitlines()
    pos9 = sl.positions(synth.session(date))[8]
    filled = {"row_top_pose": "%.2f %.2f %.1f 180 0 135" % (pos9[0], pos9[1], TCP_Z),
              "row_top_all17": "yes", "labels_saved": "yes / yes", "columns_pos1": "left"}
    out = []
    for line in tpl:
        for key, val in filled.items():
            if line.startswith(key + "（") and line.rstrip().endswith("："):
                line = line.rstrip() + val
        out.append(line)
    with open(os.path.join(lab, "report.txt"), "w", encoding="utf-8") as fp:
        fp.write("\n".join(out) + "\n")
    # session layout copies: teach (no webcam), then columns (webcam points)
    teach = sl.new_layout(synth.T1, synth.T17, sl.SPACED_PITCH_MM, date=date)
    for name, data in (("session_layout_101500.json", teach),
                       ("session_layout_103000.json", synth.session(date))):
        with open(os.path.join(lab, name), "w", encoding="utf-8") as fp:
            json.dump(data, fp, indent=1, ensure_ascii=False)
    # webcam images
    row = {p: (3 * p) % 34 for p in range(1, 18)}
    cv2.imwrite(os.path.join(lab, "webcam", "row_17.png"), synth.hand_image(row))
    for which in ("A", "B"):
        cv2.imwrite(os.path.join(lab, "webcam", "labels_%s.png" % which),
                    synth.hand_image({p: t for p, t in enumerate(mwt.ORDER[which], 1)}))
    # top-down TM images above position 9
    cam = TopCamera(taught=sl.positions(teach), size=(2592, 2006), f=ZC / 0.25, zc=ZC,
                    pp_off=(30.0, -20.0))
    cv2.imwrite(os.path.join(lab, "camera", "row_top_guide.png"), cam.guide())
    cv2.imwrite(os.path.join(lab, "camera", "row_top_17.png"), cam.tiles(along=ALONG))
    cv2.imwrite(os.path.join(lab, "camera", "row_top_gaps.png"),
                cam.tiles(skip=(4, 9, 15), along=ALONG))
    return lab
