"""12/08: tile-top detection in the TM top view of the touching row.

Run from the repo root:
  .venv/bin/python data/results/lab_1207/top_view_1207.py

Image: data/lab_1207/camera/top_touch_45.png (2592 x 1944), TCP (252.83, 478.28, 682.27,
-179.99, 0, 45) = above box 9 (move_204657 / move_202532), 17 touching tiles, 9m on box 9.

MEASURED in the image (px):
  - guide crosses of boxes 1, 2, 16, 17 (x from the vertical cross arm, y from the row
    centre line); the other 13 crosses are under the tiles;
  - the 33 ticks of the three printed 100 mm bars (10 mm apart), 70 mm from the row line
    on the face side (tools/make_placement_guide.py: bar at page y 35, row at 105);
  - the tile tops: back top edge (grey back face -> green strip), front top edge (ivory ->
    dark contact line), both fitted as lines; the 16 seams between touching tiles in the
    plain ivory part of the tops (local minima, subpixel).
MODEL (fitted, not measured): image -> table plane = radial distortion about the image
  centre (x_u = c + (x_d - c) / (1 + k1 r^2)) + similarity to the guide frame (s along the
  row from box 1, t across, + toward the face side). Data: 4 crosses (s = (k-1) * 35.80,
  t = 0) and the bar ticks (t = +70 mm, face side; s known up to one offset per bar,
  because the bar-to-box offsets on the taped sheets differ from the generator by ~2 mm).
ESTIMATED: camera height Zc above the table (from the row length 420 mm, record sheet) and
  the nadir (assumed at the image centre); tile tops are at h = 32.76 mm, so a top point
  seen at table-plane position p lies at N + (p - N) (Zc - h) / Zc.
Ground truth is thin: the row length 420 mm (teammates' ruler), 9m placed on box 9 by eye,
3 / 3 picks at box 9 (so box 9 was within the pick tolerance +-3.4 along / +-6 across).
"""
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, ".")
from vision.face_geometry import robust_line  # noqa: E402

IMG = "data/lab_1207/camera/top_touch_45.png"
OUT = "data/results/lab_1207"
PITCH_GUIDE = 35.80
TILE_H, TILE_T, TILE_W = 32.76, 19.12, 24.73
ROW_LENGTH_MM = 420.0
BAR_T = 70.0                     # bar line distance from the row line, face side (page mm)
BARS = {"bar1": (50, 560), "bar2": (1180, 1665), "bar3": (2085, 2560)}
CROSS_ROUGH = {1: (70, 1388), 2: (223, 1388), 16: (2314, 1402), 17: (2466, 1404)}
TILE1_XY, TILE17_XY = (457.65, 678.37), (48.02, 278.20)   # method-B row (robot frame)


def sm(p):
    q = np.convolve(p, np.ones(3) / 3, "same")
    q[:2] = 1e9
    q[-2:] = 1e9
    return q


def sub(p, i):
    if 0 < i < len(p) - 1:
        a, b, c = p[i - 1], p[i], p[i + 1]
        den = a - 2 * b + c
        return i + ((a - c) / (2 * den) if den else 0.0)
    return float(i)


def minima(p, n, mind):
    q, idx = p.copy(), []
    for _ in range(n):
        i = int(np.argmin(q))
        idx.append(i)
        q[max(0, i - mind):i + mind + 1] = 1e9
    return sorted(sub(p, i) for i in idx)


def bar_ticks(G, x0, x1):
    yl = 1640 + int(np.argmin(np.median(G[1640:1740, x0:x1], axis=1)))
    p = np.convolve(np.median(G[yl - 7:yl - 1, x0:x1], axis=0), np.ones(3) / 3, "same")
    p[:4], p[-4:] = 1e9, 1e9
    t = np.array(minima(p, 11, 25)) + x0
    d = np.diff(t)
    ok = np.abs(d - np.median(d)) <= 5
    return yl, t, bool(ok.all())


def cross(G, cx, cy):
    cy = int(cy)
    cols = np.r_[max(cx - 45, 12):cx - 20, cx + 20:cx + 45]
    rp = sm(np.median(G[cy - 60:cy + 60][:, cols], axis=1))
    yc = cy - 15 + sub(rp[45:75], int(np.argmin(rp[45:75])))
    arm = sm(np.median(G[np.r_[cy - 12:cy - 5, cy + 5:cy + 12], cx - 25:cx + 25], axis=0))
    xc = cx - 25 + sub(arm, int(np.argmin(arm)))
    return float(xc), float(yc)


class Model:
    """image (x, y) <-> guide frame (s, t) on the table plane."""

    def __init__(self, k1, a, b, tx, ty, c=(1296.0, 972.0)):
        self.k1, self.a, self.b, self.tx, self.ty, self.c = k1, a, b, tx, ty, np.asarray(c)

    def undist(self, p):
        p = np.atleast_2d(np.asarray(p, float))
        d = p - self.c
        r2 = (d ** 2).sum(axis=1, keepdims=True) / 1296.0 ** 2
        return self.c + d / (1 + self.k1 * r2)

    def to_st(self, p):
        u = self.undist(p)
        s = self.a * u[:, 0] - self.b * u[:, 1] + self.tx
        t = self.b * u[:, 0] + self.a * u[:, 1] + self.ty
        return np.stack([s, t], axis=1)


def fit_model(crosses, bars):
    """Gauss-Newton on (k1, a, b, tx, ty, off_bar1..3)."""
    def resid(v):
        m = Model(*v[:5])
        r = []
        for k, p in crosses.items():
            st = m.to_st(p)[0]
            r += [st[0] - (k - 1) * PITCH_GUIDE, st[1] - 0.0]
        for j, (pts) in enumerate(bars):
            st = m.to_st(pts)
            r += list(st[:, 0] - (v[5 + j] + np.arange(len(pts)) * 10.0))
            r += list(st[:, 1] - BAR_T)
        return np.array(r)
    k0, k9 = min(crosses), max(crosses)
    p1, p17 = np.asarray(crosses[k0]), np.asarray(crosses[k9])
    d = p17 - p1
    sc = (k9 - k0) * PITCH_GUIDE / np.linalg.norm(d)
    ang = -np.arctan2(d[1], d[0])
    a0, b0 = sc * np.cos(ang), sc * np.sin(ang)
    v = np.array([0.0, a0, b0, (k0 - 1) * PITCH_GUIDE - (a0 * p1[0] - b0 * p1[1]),
                  -(b0 * p1[0] + a0 * p1[1]),
                  5.6, 272.7, 487.5])
    for _ in range(30):
        r = resid(v)
        J = np.zeros((len(r), len(v)))
        for i in range(len(v)):
            e = np.zeros(len(v))
            e[i] = 1e-6 * max(1.0, abs(v[i]))
            J[:, i] = (resid(v + e) - r) / e[i]
        step = np.linalg.lstsq(J, -r, rcond=None)[0]
        v = v + step
        if np.abs(step).max() < 1e-9:
            break
    return v, resid(v)


def main():
    im = cv2.imread(IMG)
    G = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(float)
    V = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)[..., 2].astype(float)
    L = ["12/08: tile tops in the TM top view %s" % IMG, ""]

    # ---- measured: bars and crosses
    bars, bar_info = [], {}
    for name, (x0, x1) in BARS.items():
        yl, t, ok = bar_ticks(G, x0, x1)
        bar_info[name] = dict(y=yl, ticks=[round(x, 1) for x in t], regular=ok)
        if ok:
            bars.append(np.stack([t, np.full_like(t, yl + 0.5)], axis=1))
            fit = np.polyfit(np.arange(11) * 10.0, t, 1)
            L.append("MEASURED %s: line y %d, 11 ticks, %.4f px/mm along x, tick residual max "
                     "%.2f px" % (name, yl, fit[0], np.abs(t - np.polyval(fit, np.arange(11) * 10.0)).max()))
        else:
            L.append("MEASURED %s: ticks not regular (a tick missed), not used: %s"
                     % (name, bar_info[name]["ticks"]))
    crosses = {k: cross(G, *c) for k, c in CROSS_ROUGH.items()}
    L.append("MEASURED crosses (px): %s" % {k: (round(x, 1), round(y, 1)) for k, (x, y) in crosses.items()})
    d12 = np.hypot(*np.subtract(crosses[2], crosses[1]))
    d1617 = np.hypot(*np.subtract(crosses[17], crosses[16]))
    d216 = np.hypot(*np.subtract(crosses[16], crosses[2]))
    L.append("  plain scale: box 1-2 %.3f px/mm, box 16-17 %.3f, box 2-16 %.3f (edges vs middle: the "
             "lens is not uniform)" % (d12 / PITCH_GUIDE, d1617 / PITCH_GUIDE, d216 / (14 * PITCH_GUIDE)))

    # ---- model fit
    v, r = fit_model(crosses, bars)
    m = Model(*v[:5])
    nc = 2 * len(crosses)
    L.append("FIT image -> table: k1 %.4f (radial, r normalised by 1296 px), scale %.4f mm/px, "
             "rotation %.3f deg; bar offsets s %s mm (generator 5.6 / 272.7 / 487.5)"
             % (v[0], np.hypot(v[1], v[2]), np.degrees(np.arctan2(v[2], v[1])),
                [round(x, 2) for x in v[5:]]))
    L.append("  residuals: crosses max %.2f mm (s, t: %s), bar ticks rms %.2f mm, max %.2f mm"
             % (np.abs(r[:nc]).max(), [round(x, 2) for x in r[:nc]],
                float(np.sqrt(np.mean(r[nc:] ** 2))), np.abs(r[nc:]).max()))
    # leave-one-out on the crosses (s only): how well an unseen cross is predicted
    loo = []
    for k in crosses:
        cr = {j: p for j, p in crosses.items() if j != k}
        vv, _ = fit_model(cr, bars)
        st = Model(*vv[:5]).to_st(crosses[k])[0]
        loo.append((k, round(st[0] - (k - 1) * PITCH_GUIDE, 2), round(st[1], 2)))
    L.append("  leave-one-cross-out (s, t error of the left-out cross, mm): %s" % loo)
    # no-distortion comparison: refit with k1 fixed 0 by a quick linear similarity on crosses
    P = np.array([crosses[k] for k in crosses])
    S = np.array([[(k - 1) * PITCH_GUIDE, 0.0] for k in crosses])
    A = []
    for (x, y), (s, t) in zip(P, S):
        A.append([x, -y, 1, 0, s])
        A.append([y, x, 0, 1, t])
    A = np.array(A)
    sol = np.linalg.lstsq(A[:, :4], A[:, 4], rcond=None)[0]
    lin = Model(0.0, *sol)
    bar_err = []
    for pts in bars:
        st = lin.to_st(pts)
        bar_err.append(float((st[-1, 0] - st[0, 0]) - 100.0))
    L.append("  without the distortion term (similarity on the 4 crosses): bars read as 100 mm %s "
             "-> errors %s mm" % ("", [round(e, 2) for e in bar_err]))

    # ---- measured: tile-top edges
    Vc = cv2.blur(V, (7, 1))
    def step(col, y):
        return np.median(col[y + 2:y + 9]) - np.median(col[y - 8:y - 1])
    xs = np.arange(360, 2230, 4)
    back, front = [], []
    for x in xs:
        col = Vc[:, x]
        back.append(1350 + int(np.argmin([step(col, y) for y in range(1350, 1400)])))
        front.append(1425 + int(np.argmin([step(col, y) for y in range(1425, 1470)])))
    ba, bb, bk = robust_line(xs, back, 2.5, 20)
    fa, fb, fk = robust_line(xs, front, 2.5, 20)
    L.append("")
    L.append("MEASURED tile-top edges: back top edge y = %.2f + %.5f x (%d of %d columns within "
             "2.5 px, sd %.2f px); front top edge y = %.2f + %.5f x (%d of %d, sd %.2f px)"
             % (ba, bb, len(bk), len(xs), np.std(np.array(back)[bk] - (ba + bb * xs[bk])),
                fa, fb, len(fk), len(xs), np.std(np.array(front)[fk] - (fa + fb * xs[fk]))))

    # ---- measured: seams in the ivory part of the tops
    gl = lambda x: 1371.73 + 0.01059 * x         # green -> ivory line (fitted the same way)
    xx = np.arange(250, 2350)
    prof = np.array([np.median(V[int(gl(x)) + 8:int(fa + fb * x) - 6, x]) for x in xx])
    prof = np.convolve(prof, np.ones(3) / 3, "same")
    base = np.array([np.percentile(prof[max(0, i - 40):i + 40], 80) for i in range(len(prof))])
    depth = base - prof
    cand = [i for i in range(3, len(prof) - 3) if prof[i] == prof[i - 3:i + 4].min() and depth[i] > 6]
    cx = [xx[0] + sub(prof, i) for i in cand]
    # the 16 seams: a regular chain inside the row (the guide box lines outside are dropped)
    best = None
    for i0 in range(len(cx)):
        chain = [cx[i0]]
        for x in cx[i0 + 1:]:
            if 95 < x - chain[-1] < 122:
                chain.append(x)
            elif x - chain[-1] >= 122:
                break
        if best is None or len(chain) > len(best):
            best = chain
    chain = np.array(best)
    L.append("MEASURED boundaries: %d regular minima, x = %s" % (len(chain), [round(s, 1) for s in chain]))
    L.append("  spacing px: %s" % [round(d, 1) for d in np.diff(chain)])
    if len(chain) == 18:          # the two row ends are minima too; keep the 16 seams
        L.append("  = the 2 row ends + 16 seams. Ends not used (the right end includes the end face "
                 "/ shadow: last spacing %.1f px vs %.1f mean)" % (chain[-1] - chain[-2],
                                                                     np.mean(np.diff(chain[1:-1]))))
        seams = chain[1:-1]
    elif len(chain) == 16:
        seams = chain
    else:
        raise SystemExit("expected 16 seams (+ 2 ends), found %d" % len(chain))

    # ---- to the table frame (apparent), then height correction
    ymid = lambda x: ((ba + bb * x) + (fa + fb * x)) / 2.0
    seam_app = m.to_st(np.stack([seams, ymid(seams)], axis=1))[:, 0]
    pitch_app = float(np.polyfit(np.arange(len(seams)), seam_app, 1)[0])
    N_st = m.to_st([[1296.0, 972.0]])[0]
    k = pitch_app / (ROW_LENGTH_MM / 17)
    Zc = TILE_H * k / (k - 1)
    L.append("")
    L.append("ESTIMATED: apparent tile pitch at the top %.3f mm (table-plane mm) -> k = Zc / (Zc - h) "
             "= %.4f with the 420 mm row -> Zc = %.0f mm above the table (TCP Z 682.27 - table 107.2 = "
             "575 mm at the fingertips; the camera sits higher on the flange)" % (pitch_app, k, Zc))
    for dl in (-2.0, 2.0):
        kk = pitch_app / ((ROW_LENGTH_MM + dl) / 17)
        L.append("  if the row were %.0f mm: Zc = %.0f mm" % (ROW_LENGTH_MM + dl, TILE_H * kk / (kk - 1)))
    # top depth check
    xm = np.array([800.0, 1300.0, 1800.0])
    bk_st = m.to_st(np.stack([xm, ba + bb * xm], axis=1))
    fr_st = m.to_st(np.stack([xm, fa + fb * xm], axis=1))
    depth_app = fr_st[:, 1] - bk_st[:, 1]
    L.append("  check: apparent top depth (front - back edge) %s mm vs tile thickness %.2f x k = %.2f mm"
             % ([round(d, 2) for d in depth_app], TILE_T, TILE_T * k))
    L.append("  nadir ASSUMED at the image centre (1296, 972) -> guide frame s %.1f, t %.1f mm"
             % tuple(N_st))

    def correct(st, zc):
        kk = zc / (zc - TILE_H)
        return N_st + (st - N_st) / kk

    # tile centres: interior from seam pairs, tiles 1 and 17 from the outer seams +- pitch
    bounds_x = np.concatenate([[seams[0] - np.mean(np.diff(seams))], seams,
                               [seams[-1] + np.mean(np.diff(seams))]])
    cen_x = (bounds_x[:-1] + bounds_x[1:]) / 2
    cen_app = m.to_st(np.stack([cen_x, ymid(cen_x)], axis=1))
    cen = correct(cen_app, Zc)
    seam_true = correct(m.to_st(np.stack([seams, ymid(seams)], axis=1)), Zc)[:, 0]
    widths = np.diff(seam_true)
    P = ROW_LENGTH_MM / 17
    nominal_s = 8 * PITCH_GUIDE + (np.arange(17) - 8) * P
    L.append("")
    L.append("TILE CENTRES (guide frame, after the height correction with Zc %.0f; tiles 1 and 17 "
             "from the outer seams + one mean pitch, so they are ESTIMATED):" % Zc)
    L.append("  tile  s_cam   s_nominal  along_err   t_cam (across, + face side)")
    for j in range(17):
        L.append("  %4d  %7.2f  %7.2f   %+6.2f     %+6.2f" % (j + 1, cen[j, 0], nominal_s[j],
                                                         cen[j, 0] - nominal_s[j], cen[j, 1]))
    L.append("  individual tile widths between seams (mm): %s" % [round(w, 2) for w in widths])
    L.append("  width mean %.3f, sd %.3f mm (one seam position: sd / sqrt 2 = %.2f mm)"
             % (widths.mean(), widths.std(ddof=1), widths.std(ddof=1) / np.sqrt(2)))
    L.append("  tile 9 (9m, placed on box 9 by eye; 3/3 picks there): along %+.2f mm, across %+.2f mm "
             "from box 9" % (cen[8, 0] - 8 * PITCH_GUIDE, cen[8, 1]))
    # sensitivity
    L.append("")
    L.append("SENSITIVITY of the tile-9 / tile-1 / tile-17 position (mm):")
    for label, zc, dn in (("Zc - 100", Zc - 100, (0, 0)), ("Zc + 100", Zc + 100, (0, 0)),
                          ("nadir +50 mm along", Zc, (50, 0)), ("nadir +50 mm across", Zc, (0, 50))):
        Nn = N_st + np.array(dn)
        kk = zc / (zc - TILE_H)
        c2 = Nn + (cen_app - Nn) / kk
        dd = c2 - cen
        L.append("  %-22s tile 1 (%+.2f, %+.2f)  tile 9 (%+.2f, %+.2f)  tile 17 (%+.2f, %+.2f)"
                 % (label, dd[0, 0], dd[0, 1], dd[8, 0], dd[8, 1], dd[16, 0], dd[16, 1]))
    nocorr = cen_app - cen
    L.append("  no height correction at all: tile 1 (%+.2f, %+.2f)  tile 9 (%+.2f, %+.2f)  tile 17 "
             "(%+.2f, %+.2f)" % (nocorr[0, 0], nocorr[0, 1], nocorr[8, 0], nocorr[8, 1],
                                  nocorr[16, 0], nocorr[16, 1]))

    # robot frame
    t1, t17 = np.array(TILE1_XY), np.array(TILE17_XY)
    u = (t17 - t1) / np.linalg.norm(t17 - t1)
    n_face = np.array([np.cos(np.radians(134.33)), np.sin(np.radians(134.33))])
    rob = [t1 + s * u + t * n_face for s, t in cen]
    L.append("")
    L.append("ROBOT XY of the camera tile centres (method-B guide frame; + across = 134.33 deg = "
             "face side): %s" % [[round(a, 1), round(b, 1)] for a, b in rob])

    vis = im.copy()
    for x in seams:
        cv2.line(vis, (int(round(x)), int(ba + bb * x) - 10), (int(round(x)), int(fa + fb * x) + 10),
                 (0, 0, 255), 2)
    cv2.line(vis, (300, int(ba + bb * 300)), (2300, int(ba + bb * 2300)), (255, 0, 0), 1)
    cv2.line(vis, (300, int(fa + fb * 300)), (2300, int(fa + fb * 2300)), (255, 0, 0), 1)
    for kx, (x, y) in crosses.items():
        cv2.drawMarker(vis, (int(round(x)), int(round(y))), (0, 0, 255), cv2.MARKER_CROSS, 30, 2)
    for x, (s, t) in zip(cen_x, cen_app):
        cv2.circle(vis, (int(round(x)), int(round(ymid(x)))), 5, (0, 160, 0), -1)
    cv2.imwrite(os.path.join(OUT, "top_touch_45_seams.jpg"), vis[1250:1560, :],
                [cv2.IMWRITE_JPEG_QUALITY, 85])
    with open(os.path.join(OUT, "top_view_1207.txt"), "w", encoding="utf-8") as fp:
        fp.write("\n".join(L) + "\n")
    with open(os.path.join(OUT, "top_view_1207.json"), "w", encoding="utf-8") as fp:
        json.dump(dict(bars=bar_info, crosses=crosses, model=list(map(float, v)),
                       residuals=list(map(float, r)), seams_px=list(map(float, seams)),
                       back_edge=[ba, bb], front_edge=[fa, fb], Zc=float(Zc), k=float(k),
                       centres_guide=cen.tolist(), centres_robot=[list(map(float, p)) for p in rob],
                       widths_mm=widths.tolist()), fp, indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
