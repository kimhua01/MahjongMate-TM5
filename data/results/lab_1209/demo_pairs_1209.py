"""12/09 17:40: which tiles / pairs most often get a low webcam margin
(-> a CHECK and, after ui.ask_after_checks looks, a question to the teammate).

Inputs (offline results already in the repo, current reader setting face_margin 0.14):
  data/results/lab_1203/min_margin_1203.json  ["0.14"]: 187 reads, 12/02 + 12/03 images
      (spaced row, own-day and cross-day templates)
  data/results/lab_1207/touch_webcam_1207.json  images: 12/07 touching row (row_A, row_A_2,
      touch_1, touch_2, touch_gap) + one synthetic 180-degree image
A read below vision.hand_camera.min_margin (0.05) is not accepted (a doubtful read); 0.10 is used
here as "close" (twice the limit). Run: .venv/bin/python data/results/lab_1209/demo_pairs_1209.py
"""
import json
import os
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
MIN_MARGIN, CLOSE = 0.05, 0.10


def reads():
    d = json.load(open(os.path.join(ROOT, "data/results/lab_1203/min_margin_1203.json")))
    for r in d["0.14"]:
        yield dict(src=r["image"], pos=r["pos"], truth=r["truth"], read=r["read"],
                   margin=r["margin"], runner=r["runner_up"], ok=r["ok"])
    d = json.load(open(os.path.join(ROOT, "data/results/lab_1207/touch_webcam_1207.json")))
    for name, im in d["images"].items():
        for r in im["rows"]:
            if not r.get("standing") or r.get("read") is None:
                continue
            yield dict(src="12/07 " + name, pos=r["pos"], truth=r["truth"], read=r["read"],
                       margin=r["margin"], runner=r["runner_up"], ok=r["read"] == r["truth"])


def main():
    rows = list(reads())
    by_tile = defaultdict(list)
    by_pair = defaultdict(list)
    by_pos = defaultdict(list)
    for r in rows:
        by_tile[r["truth"]].append(r)
        by_pos[r["pos"]].append(r)
        if r["margin"] < CLOSE or not r["ok"]:
            by_pair[tuple(sorted((r["truth"], r["runner"] if r["ok"] else r["read"])))].append(r)
    out = ["%d reads (%d from 12/02-12/03, %d from 12/07); wrong reads: %d"
           % (len(rows), sum(1 for r in rows if not r["src"].startswith("12/07")),
              sum(1 for r in rows if r["src"].startswith("12/07")),
              sum(1 for r in rows if not r["ok"])),
           "", "Pairs with a read below %.2f (or wrong), most first:" % CLOSE]
    for pair, rs in sorted(by_pair.items(), key=lambda kv: (-len(kv[1]),
                                                            min(r["margin"] for r in kv[1]))):
        low = sum(1 for r in rs if r["margin"] < MIN_MARGIN or not r["ok"])
        out.append("  %-7s %2d reads < %.2f (%d < %.2f = question), lowest %.3f, positions %s"
                   % ("/".join(pair), len(rs), CLOSE, low, MIN_MARGIN,
                      min(r["margin"] for r in rs), sorted({r["pos"] for r in rs})))
    out += ["", "Per tile: reads, lowest margin, share below %.2f:" % CLOSE]
    for t, rs in sorted(by_tile.items(), key=lambda kv: min(r["margin"] for r in kv[1])):
        out.append("  %-3s %3d  %.3f  %3.0f %%" % (t, len(rs), min(r["margin"] for r in rs),
                                                  100.0 * sum(r["margin"] < CLOSE for r in rs) / len(rs)))
    out += ["", "Per position: reads, share below %.2f:" % CLOSE]
    for p, rs in sorted(by_pos.items()):
        out.append("  %2d %3d  %3.0f %%" % (p, len(rs), 100.0 * sum(r["margin"] < CLOSE for r in rs) / len(rs)))
    text = "\n".join(out)
    print(text)
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "demo_pairs_1209.txt"), "w",
              encoding="utf-8") as fp:
        fp.write(text + "\n")


if __name__ == "__main__":
    main()
