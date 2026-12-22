"""Synthetic TM-camera top views of guide A and the touching row (tests/test_top_calib.py).

World = guide frame (s, t, z up), table at z 0. Pinhole camera at (Ns, Nt, Zc), looking
down with a small tilt and a turn about the vertical, then the radial lens term of
vision/top_calib.TableModel (so the model can fit it exactly). The guide lines are the
line ops of tools/make_placement_guide.page_ops_a (text left out); tiles are boxes with a
green back 40 % and an ivory front 60 % of the top, a grey back face and dark seams.
"""
import math

import cv2
import numpy as np

from tools import make_placement_guide as g

PAPER, LINE, CLOTH = 235, 35, 70
IVORY, GREEN, BACK, SEAM = 215, 95, 150, 50


class CamA:
    def __init__(self, nadir=(190.0, -100.0), zc=700.0, f=2900.0, k1=0.016,
                 tilt_deg=(0.8, -0.5), yaw_deg=-0.4, size=(2592, 1944)):
        self.N = np.array(nadir, float)
        self.zc, self.f, self.k1, self.size = zc, f, k1, size
        ax, ay = (math.radians(v) for v in tilt_deg)
        yz = math.radians(yaw_deg)
        Rx = np.array([[1, 0, 0], [0, math.cos(ax), -math.sin(ax)], [0, math.sin(ax), math.cos(ax)]])
        Ry = np.array([[math.cos(ay), 0, math.sin(ay)], [0, 1, 0], [-math.sin(ay), 0, math.cos(ay)]])
        Rz = np.array([[math.cos(yz), -math.sin(yz), 0], [math.sin(yz), math.cos(yz), 0], [0, 0, 1]])
        self.R = Rz @ Ry @ Rx                     # columns: camera x, y, z (z = viewing dir)
        self.R[:, 2] = -self.R[:, 2] if self.R[2, 2] > 0 else self.R[:, 2]
        self.c = np.array([size[0] / 2.0, size[1] / 2.0])
        self.pp = self.c + np.array([18.0, -11.0])

    def higher(self, dz):
        cam = CamA(tuple(self.N), self.zc + dz, self.f, self.k1, size=self.size)
        cam.R, cam.pp = self.R, self.pp
        return cam

    def proj(self, st, h=0.0):
        st = np.atleast_2d(np.asarray(st, float))
        d = np.c_[st - self.N, np.full(len(st), h - self.zc)]
        xc, yc, zc = d @ self.R[:, 0], d @ self.R[:, 1], d @ self.R[:, 2]
        u = self.pp + self.f * np.stack([xc / zc, yc / zc], 1)
        p = u.copy()
        for _ in range(30):
            r2 = ((p - self.c) ** 2).sum(1, keepdims=True) / (self.size[0] / 2.0) ** 2
            p = self.c + (u - self.c) * (1 + self.k1 * r2)
        return p

    def _seg(self, img, a, b, h=0.0, color=LINE, width=1):
        n = max(2, int(np.linalg.norm(np.subtract(b, a)) / 2.0) + 1)
        pts = self.proj(np.linspace(a, b, n), h)
        cv2.polylines(img, [np.int32(np.round(pts * 16))], False, color, width, cv2.LINE_AA, 4)

    def _poly(self, img, st, h, color):
        cv2.fillPoly(img, [np.int32(np.round(self.proj(st, h) * 16))], color, cv2.LINE_AA, 4)

    def guide(self, sheet2_shift=(0.0, 0.0)):
        img = np.full((self.size[1], self.size[0]), CLOTH, np.uint8)
        self._poly(img, [(-40, -100), (450, -100), (450, 100), (-40, 100)], 0, PAPER)
        for i, (s0, s1, x0) in enumerate(g.sheets_a()):
            sh = np.array(sheet2_shift if i == 1 else (0.0, 0.0))
            for op in g.page_ops_a(i):
                if op[0] != "line":
                    continue
                a = np.array([s0 + op[1] - x0, g.ROW_Y - op[2]]) + sh
                b = np.array([s0 + op[3] - x0, g.ROW_Y - op[4]]) + sh
                if i == 0 and min(a[0], b[0]) > g.CUT_A:       # hidden under sheet 2
                    continue
                self._seg(img, a, b)
        return img

    def row(self, pitch=24.70, tile_t=19.12, tile_h=32.76, shift=(0.0, 0.0), widths=None,
            base=None):
        img = self.guide() if base is None else base.copy()
        n = 17
        w = np.full(n, pitch) if widths is None else np.asarray(widths, float)
        edges = np.concatenate([[0.0], np.cumsum(w)]) - pitch / 2 + shift[0]
        t0, t1 = -tile_t / 2 + shift[1], tile_t / 2 + shift[1]
        # back faces, then the tops (the camera is on the back side: no front face visible)
        for k in range(n):
            a, b = edges[k], edges[k + 1]
            q = [self.proj([(a, t0)], 0)[0], self.proj([(b, t0)], 0)[0],
                 self.proj([(b, t0)], tile_h)[0], self.proj([(a, t0)], tile_h)[0]]
            cv2.fillPoly(img, [np.int32(np.round(np.array(q) * 16))], BACK, cv2.LINE_AA, 4)
        self._poly(img, [(edges[0], t0), (edges[-1], t0), (edges[-1], t1), (edges[0], t1)],
                   tile_h, SEAM)
        gs = t0 + 0.4 * tile_t
        for k in range(n):
            a, b = edges[k] + 0.2, edges[k + 1] - 0.2
            self._poly(img, [(a, t0), (b, t0), (b, gs), (a, gs)], tile_h, GREEN)
            self._poly(img, [(a, gs), (b, gs), (b, t1 - 0.3), (a, t1 - 0.3)], tile_h, IVORY)
        centres = (edges[:-1] + edges[1:]) / 2
        return img, [(float(c), float((t0 + t1) / 2)) for c in centres]
