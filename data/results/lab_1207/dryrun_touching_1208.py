"""12/08: FakeArm dry run on the touching row with the 12/07 data.

  .venv/bin/python data/results/lab_1207/dryrun_touching_1208.py

Session: today's row from the shipped config (method B, touching, layout.pitch_mm), webcam
points = the 17 touching points predicted from the 12/07 row_A clicks (lab B clicks them),
face geometry built by vision/face_geometry.build on touch_1 + touch_2. Lab values: the
teammates' 12/07 file (lab_values_203846.json, S1 speeds, push values with 314.33).
Runs: (1) app.main dry run, webcam files touch_1 then touch_gap-like images, 2 steps;
(2) tools/pick_test.py dry-run picks at positions 1, 9 and 17; (3) push at 9 and 17 and the
17-tile reveal with robot.push_rz 43.53. Nothing moves (FakeArm)."""
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, ".")
import cv2  # noqa: E402

from common import session_layout as sl  # noqa: E402
from common.config import DEFAULT_PATH, Config  # noqa: E402
from vision import face_geometry as fg  # noqa: E402

LAB = "data/lab_1207"
OUT = "data/results/lab_1207/dryrun_touching_1208.txt"
ROW = "8p 7p 6p 5p 4p 3p 2p 1p 9m 8m 7m 6m 5m 4m 3m 2m 1m"


def main():
    cfg = Config.load(DEFAULT_PATH)
    with open("data/results/lab_1207/touch_webcam_1207.json", encoding="utf-8") as fp:
        pts = json.load(fp)["points_touch"]
    imgs = [cv2.imread(os.path.join(LAB, "webcam", n + ".png")) for n in ("touch_1", "touch_2")]
    data = sl.method_b_layout(cfg)
    geo = fg.build(imgs, pts, cfg.get("tiles.width_mm", float), sl.pitch(data))
    data["webcam"] = {"image": "data/lab_1207/webcam/touch_1.png", "date": data["date"],
                      "size_px": list(geo.size_px), "pos1_side": "left",
                      "method": "predicted from the 12/07 row_A clicks",
                      "points_px": [[round(u, 1), round(v, 1)] for u, v in pts],
                      "face_geometry": geo.as_dict()}
    tmp = tempfile.mkdtemp()
    sess = os.path.join(tmp, "session_layout.json")
    sl.save(data, sess, keep_copy=False)
    lv = os.path.join(LAB, "lab_values_203846.json")
    lines = ["Dry run (FakeArm), touching row from the shipped config:",
             "  tile 1 %s, tile 17 %s, pitch %.3f mm" % (data["tile1_xy"], data["tile17_xy"],
                                                       sl.pitch(data)),
             "  face geometry top used %s, bottom used %s"
             % (geo.info["top_used"], geo.info["bottom_used"]), ""]
    run = lambda *a: subprocess.run([sys.executable, *a], capture_output=True, text=True,  # noqa
                                    timeout=300, input="")
    out = run("-m", "app.main", "--dry-run", "--session", sess, "--lab-values", lv,
              "--webcam-files", os.path.join(LAB, "webcam", "touch_[12].png"),
              "--row", ROW, "--steps", "2")
    keep = [l for l in out.stdout.splitlines()
            if not l.startswith("[script]") and not l.startswith("[fake]")]
    lines += ["== app.main --dry-run --steps 2 on touch_1 / touch_2 (exit %d)" % out.returncode]
    lines += keep[-25:] + ([out.stderr.strip()] if out.returncode else []) + [""]
    for pos in (1, 9, 17):
        o = run("tools/pick_test.py", "--session", sess, "--lab-values", lv, "--dry-run", "pick",
                "--pos", str(pos), "--spot", "1")
        first = [l for l in o.stdout.splitlines() if l.startswith("[script]")][:3]
        lines += ["== pick_test --dry-run pick --pos %d (exit %d)" % (pos, o.returncode)]
        lines += first + [l for l in o.stdout.splitlines() if "commands" in l]
        if o.returncode:
            lines.append(o.stderr.strip())
        lines.append("")
    # push / reveal with the gripper turned 90 deg (the lab procedure sets 43.53)
    with open(lv, encoding="utf-8") as fp:
        vals = json.load(fp)
    vals["values"]["robot.push_rz"] = 43.53
    lv43 = os.path.join(tmp, "lab_values_43.json")
    with open(lv43, "w", encoding="utf-8") as fp:
        json.dump(vals, fp)
    for args in (["push", "--pos", "9"], ["push", "--pos", "17"], ["reveal"]):
        o = run("tools/pick_test.py", "--session", sess, "--lab-values", lv43, "--dry-run", *args)
        lines += ["== pick_test --dry-run %s, robot.push_rz 43.53 (exit %d)"
                  % (" ".join(args), o.returncode)]
        lines += [l for l in o.stdout.splitlines() if l.startswith(("push direction",
                  "fingertips", "  position  9", "  position 17", "  position  1:"))
                  or "commands" in l]
        if o.returncode:
            lines.append(o.stderr.strip())
        lines.append("")
    text = "\n".join(lines)
    with open(OUT, "w", encoding="utf-8") as fp:
        fp.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
