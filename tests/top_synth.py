"""Synthetic top-down TM images of the hand row, for the part C tests and the fake lab folder.

Pinhole camera looking straight down from Zc above the table, ground point G (nadir),
principal point pp. The guide (paper, row line, dashed box-edge lines, 17 boxes with
crosses, three 100 mm bars with 10 mm ticks on the face side, as
tools/make_placement_guide.py draws them) lies on the table. Standing tiles are
boxes 24.7 (along) x 19.3 (across) x 32.8 mm: ivory face side (-n), green back layer
(the back 40 % of the thickness, +n). Faces turned toward the camera are drawn with
the painter's method (tiles farthest from the nadir first), so visible end and back
faces and the gaps they cover look as from a real camera above position 9.
`aniso` < 1 shrinks the image across the row (a tilted camera), for the scale check.
"""
import math

import cv2
import numpy as np

from common import session_layout as sl

T1, T17 = [455.26, 665.0], [50.26, 260.0]
TILE_W, TILE_T, TILE_H = 24.7, 19.3, 32.8
BOX_W, BOX_T = 24.73, 19.12
GREEN_FRAC = 0.4
IVORY, IVORY_SIDE = (205, 222, 232), (175, 190, 200)
GREEN, GREEN_SIDE = (60, 140, 40), (45, 115, 30)
PAPER, LINE, CLOTH = (245, 245, 245), (20, 20, 20), (30, 28, 32)
BARS_S = (5.635, 272.7, 487.5)              # bar start along the row (mm from tile 1)
BAR_ACROSS = -70.0


class TopCamera:
    def __init__(self, taught=None, size=(1296, 1003), f=900.0, zc=560.0, pp_off=(24.0, -16.0),
                 g_along=10.0, g_across=30.0, aniso=1.0):
        self.taught = taught or sl.positions(sl.new_layout(T1, T17, sl.SPACED_PITCH_MM, date="2026-12-02"))
        u = np.array(self.taught[-1]) - np.array(self.taught[0])
        self.u = u / np.linalg.norm(u)
        self.n = np.array([-self.u[1], self.u[0]])
        self.size, self.f, self.zc, self.aniso = size, f, zc, aniso
        self.pp = np.array([size[0] / 2 + pp_off[0], size[1] / 2 + pp_off[1]])
        self.G = np.array(self.taught[8]) + g_along * self.u + g_across * self.n

    def pt(self, k, along, across):
        return np.array(self.taught[k]) + along * self.u + across * self.n

    def row_pt(self, s, across):
        return np.array(self.taught[0]) + s * self.u + across * self.n

    def proj(self, p, h=0.0):
        d = np.asarray(p, float) - self.G
        s = self.f / (self.zc - h)
        return self.pp + s * np.array([d @ self.u, -(d @ self.n) * self.aniso])

    # ---- drawing helpers (1/16 px corners) --------------------------------------------
    @staticmethod
    def _poly(img, pts, color):
        cv2.fillPoly(img, [np.int32(np.round(16 * np.array(pts)))], color, cv2.LINE_8, shift=4)

    def _line(self, img, a, b, width_px=2):
        pa, pb = self.proj(a), self.proj(b)
        cv2.line(img, tuple(int(round(16 * v)) for v in pa), tuple(int(round(16 * v)) for v in pb),
                 LINE, width_px, cv2.LINE_8, shift=4)

    def guide(self):
        img = np.full((self.size[1], self.size[0], 3), CLOTH, np.uint8)
        self._poly(img, [self.proj(self.row_pt(s, c)) for s, c in
                         ((-40, -90), (613, -90), (613, 45), (-40, 45))], PAPER)
        rp = self.row_pt
        self._line(img, rp(-35, 0), rp(608, 0))
        for c in (BOX_T / 2, -BOX_T / 2):
            s = -35.0
            while s < 608:
                self._line(img, rp(s, c), rp(s + 1.5, c))
                s += 3.0
        for k in range(17):
            pt = lambda a, c: self.pt(k, a, c)
            cs = [pt(-BOX_W / 2, -BOX_T / 2), pt(BOX_W / 2, -BOX_T / 2), pt(BOX_W / 2, BOX_T / 2),
                  pt(-BOX_W / 2, BOX_T / 2)]
            for i in range(4):
                self._line(img, cs[i], cs[(i + 1) % 4])
            self._line(img, pt(-3, 0), pt(3, 0))
            self._line(img, pt(0, -3), pt(0, 3))
        for s0 in BARS_S:                                      # 100 mm bar, ticks toward the row
            self._line(img, rp(s0, BAR_ACROSS), rp(s0 + 100, BAR_ACROSS))
            for t in range(11):
                h = 4.0 if t % 5 == 0 else 2.0
                self._line(img, rp(s0 + 10 * t, BAR_ACROSS), rp(s0 + 10 * t, BAR_ACROSS + h))
        return img

    def tiles(self, skip=(), along=None, across=None, sides=True, img=None):
        """Guide + standing tiles (positions not in `skip`); offsets in mm per position."""
        img = self.guide() if img is None else img
        along = along or [0.0] * 17
        across = across or [0.0] * 17
        order = sorted((k for k in range(17) if k + 1 not in skip),
                       key=lambda k: -abs((np.array(self.taught[k]) - self.G) @ self.u))
        w, t, H = TILE_W / 2, TILE_T / 2, TILE_H
        split = t - GREEN_FRAC * TILE_T                      # ivory | green boundary (across)
        for k in order:
            a0, c0 = along[k], across[k]
            P = lambda a, c, h: self.proj(self.pt(k, a0 + a, c0 + c), h)
            g = (self.G - np.array(self.taught[k])) @ self.u - a0     # camera along, tile frame
            gc = (self.G - np.array(self.taught[k])) @ self.n - c0
            if sides:
                for end in (-w, w):                          # end faces, two layers
                    if (end > 0 and g > end) or (end < 0 and g < end):
                        self._poly(img, [P(end, -t, 0), P(end, split, 0), P(end, split, H),
                                         P(end, -t, H)], IVORY_SIDE)
                        self._poly(img, [P(end, split, 0), P(end, t, 0), P(end, t, H),
                                         P(end, split, H)], GREEN_SIDE)
                if gc > t:                                   # back face (green)
                    self._poly(img, [P(-w, t, 0), P(w, t, 0), P(w, t, H), P(-w, t, H)],
                               GREEN_SIDE)
                if gc < -t:                                  # face side
                    self._poly(img, [P(-w, -t, 0), P(w, -t, 0), P(w, -t, H), P(-w, -t, H)],
                               IVORY_SIDE)
            self._poly(img, [P(-w, -t, H), P(w, -t, H), P(w, split, H), P(-w, split, H)], IVORY)
            self._poly(img, [P(-w, split, H), P(w, split, H), P(w, t, H), P(-w, t, H)], GREEN)
        return img
