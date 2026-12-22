"""Stricter webcam reads for the free start (`app.main --free`, 12/17); scenario files do
not use it.

`CheckedReader.read_quad` = the normal webcam read (same templates, search width and min_margin)
plus two checks:
  - wide check: the face is matched again with a wider shift search (`wide_border_px`). Another
    tile there -> not accepted (doubtful: look again / question). Reason: on the 12/02 row a 9p
    cut about 6 px off its place was read as 6p with margin 0.072 and accepted; the wider search
    reads 9p. Only the label is compared, the wide margin is too small for 4s / 2s.
  - numeral check for the 萬 tiles, as vision/tm_discard.measure does for the TM camera: a read
    below min_margin is accepted when the numeral alone, matched against the nine numerals, gives
    the same tile clearly (score > 0.80, numeral score > 0.80, gap > 0.12). Reason: 3m against 2m
    has a margin of only 0.038-0.049 in the 12/10 rows.
A read is never changed to another tile here, only accepted or not. Works on image files.
"""
from __future__ import annotations

import cv2
import numpy as np

from common.config import ConfigError
from .tile_reader import Read, TileReader, face_query

NUM_SCORE, NUM_GAP, READ_SCORE = 0.80, 0.12, 0.80       # as vision/tm_discard.measure


class CheckedReader(TileReader):
    def __init__(self, base: TileReader, wide_border_px: int):
        self.__dict__.update(base.__dict__)              # the same templates and limits
        if isinstance(wide_border_px, bool) or wide_border_px <= self.border:
            raise ConfigError("vision.hand_camera.free.wide_border_px must be larger than "
                              "read_border_px (%d)" % self.border)
        self.wide = int(wide_border_px)

    def numeral(self, img: np.ndarray, quad, label: int):
        """(numeral label 0..8, its score, gap to the second) of a 萬 tile's upper half."""
        q = face_query(img, quad, self.face_size, self.margin, self.border)
        if self.clf.scores(q)[label][1]:
            q = cv2.rotate(q, cv2.ROTATE_180)
        b, (w, h) = self.border, (int(v) for v in self.face_size)
        band = q[b:b + h, b:b + w][:h // 2].astype(np.float32)
        s = []
        for k in range(9):
            t = min((v[0] for v in self.clf.templates[k]), key=lambda v: abs(len(v) - h))
            digit = t[4:len(t) // 2 - 4, 4:-4]
            s.append((float(cv2.matchTemplate(band, digit, cv2.TM_CCOEFF_NORMED).max()), k))
        s.sort(reverse=True)
        return s[0][1], s[0][0], s[0][0] - s[1][0]

    def read_quad(self, img: np.ndarray, quad) -> Read:
        r = super().read_quad(img, quad)
        ok = r.accepted
        if not ok and r.label < 9 and r.score > READ_SCORE:
            lab, score, gap = self.numeral(img, quad, r.label)
            ok = lab == r.label and score > NUM_SCORE and gap > NUM_GAP
        if ok:
            wide = self.clf.predict(face_query(img, quad, self.face_size, self.margin,
                                               self.wide))
            ok = wide.label == r.label
        return Read(r.label, r.score, r.margin, r.runner_up, bool(ok))
