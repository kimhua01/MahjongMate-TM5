"""12/05: margins (best score - second best) of every correct and every wrong webcam read,
to choose the hand camera's min_margin. Run from the repo root:
  .venv/bin/python data/results/lab_1203/min_margin_1203.py

Reads:
  S  12/03 same-session: the 34 templates of labels_A / labels_B (12/03) on row_17_retake,
     labels_A_flip, labels_B_flip, row_17_armpose; geometry = what session_setup.py columns
     computes from row_17_retake (session_layout_163753_geo.json); all 17 positions read
     (also box 1 of armpose, which the blob occupancy missed).
  D  cross-session (test d): 12/03 templates -> 12/02 row_17 / labels_A / labels_B and
     12/02 templates -> the four 12/03 images; templates = upper 85 % of the face
     (12/02 排尺), queries = whole face (as in classify_1203.py).
Settings: face_margin 0.14 / shift 10 = the current config (main result); 0.06 / 10 and
0.10 / 10 only to see what the margins of WRONG reads look like (at 0.14 there are none).
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, ".")
import importlib.util  # noqa: E402

from vision.face_geometry import FaceGeometry  # noqa: E402

HERE = "data/results/lab_1203"
spec = importlib.util.spec_from_file_location("c", os.path.join(HERE, "classify_1203.py"))
c = importlib.util.module_from_spec(spec)
sys.argv = [sys.argv[0], HERE]
spec.loader.exec_module(c)


def geometries():
    with open(os.path.join(HERE, "session_layout_163753_geo.json"), encoding="utf-8") as fp:
        g03 = FaceGeometry.from_dict(json.load(fp)["webcam"]["face_geometry"])
    ratio = [g03.height(k) / g03.widths[k] for k in range(17)]
    g02t = c.geometry("1202", bottom_from=(100.0, 0.0))     # centres / widths only
    u = [p[0] for p in g02t.centres]
    hb, ha = np.polyfit(u, [ratio[k] * g02t.widths[k] for k in range(17)], 1)
    return g03, c.geometry("1202", bottom_from=(ha, hb))


def reads(margin, border):
    c.MARGIN, c.BORDER = margin, border
    g03, g02 = geometries()
    geo = {"1203": g03, "1202": g02}
    out = []
    clf, _ = c.classifier("1203", g03)
    for name, truth in c.SETS["1203"]["tests"].items():
        rows, _ = c.read_image(clf, c.img("1203", name), g03, truth)
        out += [dict(r, test="S", image="12/03 " + name) for r in rows]
    for src, day in (("1203", "1202"), ("1202", "1203")):
        clf, _ = c.classifier(src, geo[src], c.D_KEEP)
        for name, truth in c.SETS[day]["tests"].items():
            rows, _ = c.read_image(clf, c.img(day, name), geo[day], truth)
            out += [dict(r, test="D", image="%s/%s tmpl -> %s/%s %s" % (
                src[:2], src[2:], day[:2], day[2:], name)) for r in rows]
    return out


def main():
    res, lines = {}, []
    for margin in (0.14, 0.06, 0.10):
        rs = reads(margin, 10)
        res["%.2f" % margin] = rs
        ok = sorted(r["margin"] for r in rs if r["ok"])
        bad = sorted((r for r in rs if not r["ok"]), key=lambda r: -r["margin"])
        lines.append("\n=== face_margin %.2f, shift 10: %d reads, %d correct, %d wrong ==="
                     % (margin, len(rs), len(ok), len(bad)))
        for t in ("S", "D"):
            o = sorted(r["margin"] for r in rs if r["ok"] and r["test"] == t)
            lines.append("  %s correct (%d): %s" % (t, len(o), " ".join("%.3f" % m for m in o)))
        lines.append("  wrong (%d):" % len(bad))
        for r in bad:
            lines.append("    margin %.3f  %s pos %d: %s read as %s (truth %.3f behind)"
                         % (r["margin"], r["image"], r["pos"], r["truth"], r["read"],
                            r["truth_gap"]))
        lowest = sorted((r for r in rs if r["ok"]), key=lambda r: r["margin"])[:8]
        lines.append("  lowest correct: " + "; ".join(
            "%.3f %s pos %d %s/%s" % (r["margin"], r["image"], r["pos"], r["truth"],
                                      r["runner_up"]) for r in lowest))
    all_bad = [r["margin"] for rs in res.values() for r in rs if not r["ok"]]
    cur = res["0.14"]
    lines.append("\n=== thresholds on the current setting (0.14 / 10), all %d reads ===" % len(cur))
    lines.append("largest margin of any wrong read (all three settings): %.3f" % max(all_bad))
    for th in (0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.10):
        kept = [r for r in cur if r["margin"] >= th]
        lines.append("  min_margin %.2f: correct kept %d/%d (S %d/%d, D %d/%d), wrong kept %d; "
                     "wrong reads of all settings kept %d/%d"
                     % (th, sum(r["ok"] for r in kept), sum(r["ok"] for r in cur),
                        sum(r["ok"] for r in kept if r["test"] == "S"),
                        sum(r["ok"] for r in cur if r["test"] == "S"),
                        sum(r["ok"] for r in kept if r["test"] == "D"),
                        sum(r["ok"] for r in cur if r["test"] == "D"),
                        sum(not r["ok"] for r in kept), sum(m >= th for m in all_bad),
                        len(all_bad)))
    with open(os.path.join(HERE, "min_margin_1203.json"), "w", encoding="utf-8") as fp:
        json.dump(res, fp, indent=1, ensure_ascii=False)
    with open(os.path.join(HERE, "min_margin_1203.txt"), "w", encoding="utf-8") as fp:
        fp.write("\n".join(lines).lstrip("\n") + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
