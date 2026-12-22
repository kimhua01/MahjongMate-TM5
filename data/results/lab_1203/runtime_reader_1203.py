"""12/04: the runtime reader (vision/hand_row.HandRowReader + hand_tile_reader, the real
config/mahjongmate.json) on the 12/03 webcam images, as app/main.py builds it.

Run from the repo root:
  .venv/bin/python data/results/lab_1203/runtime_reader_1203.py

Session = data/results/lab_1203/session_layout_163753_geo.json (the 12/03 session file +
the face geometry that tools/session_setup.py columns computes from row_17_retake.png).
Templates = vision/templates/webcam_1203 (face_margin 0.14, cut with that geometry).
Since 12/05 the webcam has its own vision.hand_camera.min_margin (0.05); a read is
`accepted` only at or above it. Truth orders as in classify_1203.py (what the images show).
"""
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, ".")
from common.config import DEFAULT_PATH, Config  # noqa: E402
from mahjong.tiles import parse_tiles, tile_name  # noqa: E402
from robot.positions import SessionLayoutPositions  # noqa: E402
from vision.face_geometry import FaceGeometry  # noqa: E402
from vision.hand_row import HandRowReader, hand_tile_reader  # noqa: E402

OUT = "data/results/lab_1203"
SESSION = os.path.join(OUT, "session_layout_163753_geo.json")
ROW17 = parse_tiles("87654321p") + parse_tiles("987654321m")
LAB_B = parse_tiles("9p 123456789s ESWNCFP")
TESTS = {"row_17_retake": ROW17, "labels_A_flip": ROW17, "labels_B_flip": LAB_B,
         "row_17_armpose": LAB_B}


def main():
    cfg = Config.load(DEFAULT_PATH)
    with open(SESSION, encoding="utf-8") as fp:
        session = json.load(fp)
    pos = SessionLayoutPositions(data=session)
    pts = pos.xy()
    spacing = [float(np.hypot(a[0] - b[0], a[1] - b[1])) for a, b in zip(pts, pts[1:])]
    cam = session["webcam"]
    reader = HandRowReader(cfg, cam["points_px"], cam["size_px"], spacing, hand_tile_reader(cfg),
                           FaceGeometry.from_dict(cam["face_geometry"]))
    lines = ["Runtime reader on the 12/03 images (12/04, min_margin 12/05): face_margin %.2f, "
             "read_border_px %d, min_margin %.2f, templates %s, geometry from columns on "
             "row_17_retake.png"
             % (cfg.get("vision.hand_camera.face_margin"),
                cfg.get("vision.hand_camera.read_border_px"),
                cfg.get("vision.hand_camera.min_margin"),
                cfg.get("vision.hand_camera.templates_dir"))]
    res, total, times1 = {}, 0, []
    for name, truth in TESTS.items():
        img = cv2.imread("data/lab_1203/webcam/%s.png" % name)
        t0 = time.perf_counter()
        r = reader.read(img, list(range(1, 18)))
        dt = time.perf_counter() - t0
        t1 = time.perf_counter()
        reader.read(img, [17])
        times1.append(time.perf_counter() - t1)
        rows = []
        for p in range(1, 18):
            rd = r.reads.get(p)
            rows.append(dict(pos=p, truth=tile_name(truth[p - 1]),
                             read=None if rd is None else tile_name(rd.label),
                             ok=rd is not None and rd.label == truth[p - 1],
                             accepted=rd is not None and rd.accepted,
                             margin=None if rd is None else round(rd.margin, 3),
                             runner_up=None if rd is None or rd.runner_up is None
                             else tile_name(rd.runner_up)))
        ok = sum(x["ok"] for x in rows)
        total += ok
        good = [x for x in rows if x["ok"]]
        low = sorted(good, key=lambda x: x["margin"])[:3]
        wrong = ["%d:%s->%s" % (x["pos"], x["truth"], x["read"]) for x in rows if not x["ok"]]
        acc = sum(x["ok"] and x["accepted"] for x in rows)
        rej = ["%d:%s %.3f" % (x["pos"], x["truth"], x["margin"]) for x in rows
               if x["read"] is not None and not x["accepted"]]
        lines.append("  %-15s standing %2d/17, read %2d/17, accepted %2d/17%s, lowest margins %s, "
                     "wrong %s, %.2f s (17 reads)"
                     % (name, len(r.standing), ok, acc,
                        " (rejected " + ", ".join(rej) + ")" if rej else "",
                                            ", ".join("%s/%s %.3f" % (x["truth"], x["runner_up"],
                                                                      x["margin"]) for x in low),
                                            ", ".join(wrong) or "none", dt))
        res[name] = dict(standing=r.standing, rows=rows, seconds_17=round(dt, 3))
    lines.append("  total %d/68; one read (position 17 only, incl. occupancy): %.3f-%.3f s"
                 % (total, min(times1), max(times1)))
    with open(os.path.join(OUT, "runtime_reader_1203.json"), "w", encoding="utf-8") as fp:
        json.dump(res, fp, indent=1, ensure_ascii=False)
    with open(os.path.join(OUT, "runtime_reader_1203.txt"), "w", encoding="utf-8") as fp:
        fp.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
