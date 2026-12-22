"""Lab 12/02: how much of each face the flat red 排尺 hides in the webcam images (v2).
hidden_k = base line at the tile (straight line through the visible tile bases of
positions 1, 2 and the right part of 17) - top of the ruler (first row of a >= 10-row
run with >= 80 % red pixels in the tile's central strip). H_k (full face height in px)
from 1/H linear in k (pinhole, straight row) through positions 1, 2, 17 of row_17.
Offline analysis only; run from the repo root."""
import json, sys
import cv2, numpy as np
sys.path.insert(0, ".")
from common.config import Config
from tools.make_webcam_templates import reader_for

LAB = "data/lab_1202"
OUT = sys.argv[1]
sess = json.load(open(LAB + "/session_layout_210807.json"))
reader = reader_for(Config.load("config/mahjongmate.json"), sess)

def red_frac(hsv, y, x0, x1):
    h = hsv[y, x0:x1]
    return float(((h[:, 1] > 90) & ((h[:, 0] < 12) | (h[:, 0] > 165))).mean())

def ruler_top(hsv, x0, x1, y_from, y_to, run=10, thr=0.8):
    n = 0
    for y in range(y_from, y_to):
        n = n + 1 if red_frac(hsv, y, x0, x1) >= thr else 0
        if n >= run:
            return y - run + 1
    return None

def base(hsv, x0, x1, y_from, y_to):
    v = lambda y: hsv[y, x0:x1, 2].mean()
    for y in range(y_from, y_to):
        if v(y) > 230 and hsv[y, x0:x1, 1].mean() < 25:   # first white-paper row
            return min(range(y - 6, y), key=v)            # base = shadow row just above
    raise SystemExit("no paper below the tile")

def top_outline(hsv, x0, x1, y_from, y_to):
    """uppermost dark row (tile outline) followed by 3 bright face rows"""
    v = lambda y: hsv[y, x0:x1, 2].mean()
    for y in range(y_from, y_to):
        if v(y) < 70 and all(v(y + i) > 110 for i in (2, 3, 4)):
            return y + 1
    raise SystemExit("no outline")

def load(name):
    img = cv2.imread("%s/webcam/%s.png" % (LAB, name))
    return img, cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(int), reader.read(img).boxes

def ref_points(hsv, boxes):
    pts = {}
    for k, (a, b) in ((1, (-0.25, 0.05)), (2, (-0.25, 0.05)), (17, (0.2, 0.45))):
        bx, by, bw, bh = boxes[k]
        x0, x1 = int(bx + bw / 2 + a * bw), int(bx + bw / 2 + b * bw)
        yb = base(hsv, x0, x1, by + 90, by + 140)
        pts[k] = ((x0 + x1) / 2.0, None, yb)
    return pts

# full face heights read by hand on row_17 column profiles (dark outline row -> base
# shadow row): pos 1 852 -> 960, pos 2 851 -> 959, pos 17 784 -> 882 (right part)
Hs = {1: 108, 2: 108, 17: 98}
print("H references (row_17, by hand):", Hs)
ks = np.array(sorted(Hs), float)
A = np.vstack([ks, np.ones_like(ks)]).T
coef, *_ = np.linalg.lstsq(A, np.array([1.0 / Hs[k] for k in sorted(Hs)]), rcond=None)
H = {k: 1.0 / (coef[0] * k + coef[1]) for k in range(1, 18)}
print("1/H fit residual px:", [round(Hs[k] - H[k], 2) for k in sorted(Hs)])

table = {}
for name in ("row_17", "labels_A", "labels_B"):
    img, hsv, boxes = load(name)
    rp = ref_points(hsv, boxes)
    xs = np.array([rp[k][0] for k in sorted(rp)]); ys = np.array([rp[k][2] for k in sorted(rp)])
    line = np.polyfit(xs, ys, 1)
    res = ys - np.polyval(line, xs)
    print("%s base line: y = %.4f x + %.1f, residuals %s px" % (name, line[0], line[1], np.round(res, 1).tolist()))
    vis = img.copy()
    for k in range(1, 18):
        bx, by, bw, bh = boxes[k]
        cx = bx + bw / 2.0; half = max(6, int(0.15 * bw))
        x0, x1 = int(cx - half), int(cx + half)
        yb = float(np.polyval(line, cx))
        ry = ruler_top(hsv, x0, x1, int(yb - 0.6 * H[k]), int(yb + 40))
        hid = 0.0 if ry is None else max(0.0, yb - ry)
        table.setdefault(k, {})[name] = dict(hidden_px=round(hid, 1), pct=round(100 * hid / H[k], 1),
                                             ruler=ry is not None)
        cv2.line(vis, (x0, int(round(yb))), (x1, int(round(yb))), (255, 0, 0), 1)
        cv2.line(vis, (x0, int(round(yb - H[k]))), (x1, int(round(yb - H[k]))), (0, 255, 0), 1)
        if ry is not None:
            cv2.line(vis, (x0, ry), (x1, ry), (0, 255, 255), 1)
    cv2.imwrite("%s/ruler2_%s.png" % (OUT, name), vis[760:1000])

print("\npos  H_px  hidden px (% of face):  row_17        labels_A      labels_B")
for k in range(1, 18):
    s = "%3d %5.1f" % (k, H[k])
    for name in ("row_17", "labels_A", "labels_B"):
        d = table[k][name]
        s += "   %5.1f (%4.1f %%)%s" % (d["hidden_px"], d["pct"], " " if d["ruler"] else "-")
    print(s)
json.dump(dict(H_px={k: round(v, 1) for k, v in H.items()}, table=table),
          open(OUT + "/ruler_hidden.json", "w"), indent=1)
