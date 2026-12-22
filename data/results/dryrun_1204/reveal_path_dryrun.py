"""12/04 (later): dry run of the new fingertip reveal path (fast way back = move back at the
normal Line speed, low path = push.low_path, sideways at the push height) at the
speed steps S0 / S1 / S2 (config speed_steps). Run from the repo root:
  .venv/bin/python data/results/dryrun_1204/reveal_path_dryrun.py

Config = config/mahjongmate.json + the 12/03 lab values + the 12/03 session (method-B row)
+ the FAKE push and nod values of config/dryrun_example.json (direction 135, approach 30, through
12, hover clearance 30, push_rz 135; the real ones are measured in lab A). Times = the
configured fixed waits (FakeArm), not measured motion. Then app.main runs the self-drawn win
of minimum_dryrun.py (B') once at S1 with the low path, to show the whole program uses it.
"""
import copy
import json
import os
import sys
import tempfile

sys.path.insert(0, ".")
from common import session_layout as sl  # noqa: E402
from common.config import Config  # noqa: E402
from robot.actions import Actions  # noqa: E402
from robot.arm import FakeArm  # noqa: E402
from robot.positions import SessionLayoutPositions  # noqa: E402

OUT = "data/results/dryrun_1204"
SESSION = "data/results/lab_1203/session_layout_163753_geo.json"
LAB = "data/lab_1203/lab_values_170320.json"


def config(step, low_path):
    real = json.load(open("config/mahjongmate.json", encoding="utf-8"))
    fake = json.load(open("config/dryrun_example.json", encoding="utf-8"))
    d = copy.deepcopy(real)
    d["push"] = dict(fake["push"], low_path=low_path)
    d["robot"]["push_rz"] = fake["robot"]["push_rz"]
    d["nod"] = fake["nod"]                  # FAKE too; app.main needs it (no nod here)
    lab = sl.load_lab_values(LAB)
    lab.update(real["speed_steps"][step])
    return d, sl.merged_config(Config(d, "real+FAKE push"), None, lab)


def main():
    pos = SessionLayoutPositions(SESSION, require_today=False)
    lines = ["# Reveal path dry run (12/04)", "",
             "FakeArm, fixed waits; real config + 12/03 lab values + method-B row + FAKE push "
             "values. Seconds from the photo pose back to the photo pose.", "",
             "| Step | Reveal 17, old path (5 Lines/tile) | Reveal 17, new path (3 Lines/tile) "
             "| Push 1 tile (pos 9), low path | Discard pos 8 |", "|---|---|---|---|---|"]
    for step in ("S0", "S1", "S2"):
        row = [step]
        for low, what in ((False, "reveal"), (True, "reveal"), (True, "push"), (True, "pick")):
            _, cfg = config(step, low)
            arm = FakeArm(cfg, echo=False)
            act = Actions(arm, cfg, need_push=True, need_nod=False, positions=pos)
            act.go_photo()
            t0, n0 = arm.sim_time_s, len(arm.log)
            if what == "reveal":
                act.reveal(list(range(1, 18)))
            elif what == "push":
                act.push([9])
            else:
                act.pick_discard(8, 0)
            row.append("%.1f s (%d commands)" % (arm.sim_time_s - t0, len(arm.log) - n0))
        lines.append("| " + " | ".join(row) + " |")
    # app.main self-drawn win at S1 with the low path
    import importlib.util
    spec = importlib.util.spec_from_file_location("md", os.path.join(OUT, "minimum_dryrun.py"))
    md = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(md)
    md.record_patch()
    tmp = tempfile.mkdtemp(prefix="mm_rev_")
    sl.DATA_ROOT = os.path.join(tmp, "data")
    d, _ = config("S1", True)
    labd = json.load(open(LAB, encoding="utf-8"))
    labd["values"].update(d["speed_steps"]["S1"])
    lab_path = os.path.join(tmp, "lab_values_S1.json")
    json.dump(labd, open(lab_path, "w", encoding="utf-8"))
    cfg_path = os.path.join(tmp, "config.json")
    json.dump(d, open(cfg_path, "w", encoding="utf-8"))
    import cv2
    img = cv2.imread(md.IMG)
    h17 = md.hole17(img)
    md.LAB = lab_path
    rc, rec, ev = md.run(tmp, "W", [h17, h17, img, img],
                         "2m 3m 4m 5m 6m 7m 8m 9m 9m 9m 1p 2p 3p 4p 5p 6p -", cfg_path,
                         ["--draw-position", "17"])
    gm = [e for e in ev if e.get("source") == "game"]
    t_out, tot = md.table(rec, "app.main self-drawn win at S1, low path (first PTP to the photo "
                               "pose included)")
    lines += ["", "app.main exit %d; game events: %s; %d commands, %.1f s." % (
        rc, "; ".join("%s %s" % (e["event"], e.get("reason", "")) for e in gm), len(rec), tot)]
    lines += t_out
    with open(os.path.join(OUT, "reveal_path_dryrun_1204.md"), "w", encoding="utf-8") as fp:
        fp.write("\n".join(lines) + "\n")
    print("\n".join(lines[:12]))
    print(lines[12] if len(lines) > 12 else "")


if __name__ == "__main__":
    main()
