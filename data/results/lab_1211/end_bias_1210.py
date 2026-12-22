"""Does the TM top-view locate put the end slots inward? (12/11) Offline.

For each undrawn TM image: the outer top edges of tiles 1 and 17 (half of the ivory level, on
the tile tops) against the outer edges the locate implies (slot centre -+ half a tile). Both
are along-row mm at the tile-top plane, so no arm data is used. + bias = the slot centre is
inward (toward tile 9). Also: the seam 1/2 and 16/17 against an equal 24.7 mm comb through all
16 seams. Run: .venv/bin/python data/results/lab_1211/end_bias_1210.py
"""
import os, sys
import cv2
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
from common.config import Config, DEFAULT_PATH
from app import row_camera as rcm
from vision import row_locate as rl
import json

cfg = Config.load(DEFAULT_PATH)
lim = rcm.free_cfg(cfg)
W, T, H = (cfg.get("tiles.%s_mm" % k, float) for k in ("width", "thickness", "height"))
PITCH = cfg.get("layout.pitch_mm", float)


def edges(dbg, res):
    """Outer edge positions (strip s, mm) of tile 1 and tile 17: 50 % crossing of the tops."""
    strip, sp, tp, green = dbg["strip"], dbg["sp"], dbg["tp"], dbg["green"]
    g = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY).astype(float)
    d = np.asarray(res.info["dir_st"]); n = np.array([-d[1], d[0]])
    o = np.asarray(res.info["origin_st"])
    out = []
    for k, sign in ((0, -1), (16, 1)):
        c = np.asarray(res.centres_st[k]) - o
        s0, t0 = float(c @ d), float(c @ n)
        rows = (tp >= t0 - 1.0) & (tp <= t0 + 5.0)          # ivory part of the top
        prof = g[rows].mean(axis=0)
        level = np.median(prof[np.abs(sp - s0) <= 6.0])
        dark = np.median(prof[(sign * (sp - s0) >= 18) & (sign * (sp - s0) <= 26)])
        half = (level + dark) / 2
        x = sp[sign * (sp - s0) >= 0]; y = prof[sign * (sp - s0) >= 0]
        if sign < 0:
            x, y = x[::-1], y[::-1]
        i = int(np.flatnonzero(y < half)[0])
        e = x[i - 1] + (x[i] - x[i - 1]) * (y[i - 1] - half) / (y[i - 1] - y[i])
        out.append((s0, float(e)))
    return out


def main():
    print("image                      pitch   tile 1: edge-centre  bias | tile 17: edge-centre  bias "
          "| edges 1-17  row 17 x 24.7 | seams: rms, first, last resid")
    for calfile, files in (("config/top_calib_1207_single_acc1210.json",
                            ["data/lab_1210/camera/top_ok_153513.png",
                             "data/lab_1210/camera/top_ok_160042.png"]),):
        cal = rl.Calib.from_json(json.load(open(os.path.join(ROOT, calfile))))
        for f in files:
            img = cv2.imread(os.path.join(ROOT, f))
            for fixed in (True, False):
                res, cal2 = rl.locate_with_scale(img, cal, PITCH, T, H, lim, fixed=fixed)
                dbg = {}
                res = rl.locate_row(img, cal2, PITCH, T, H, lim, debug=dbg)
                (s1, e1), (s17, e17) = edges(dbg, res)
                sm = np.asarray(res.info["seams_sp"])
                inner = sm[(sm > s1 + 6) & (sm < s17 - 6)]
                k = np.arange(len(inner))
                A = np.stack([np.ones(len(k)), k], 1)
                co = np.linalg.lstsq(A, inner, rcond=None)[0]
                r = inner - A @ co
                h1, h17 = s1 - e1, e17 - s17
                print("%-26s %6.3f  %6.2f %+5.2f | %6.2f %+5.2f | %.2f %.2f | n %d rms %.2f first %+.2f last %+.2f fixed=%s"
                      % (os.path.basename(f), res.pitch_mm, h1, h1 - W / 2, h17, h17 - W / 2,
                         e17 - e1, 17 * PITCH, len(inner), np.sqrt((r**2).mean()), r[0], r[-1], fixed))


main()
