"""Template matching classifier for tile faces (from the vision prototype).

Each class has one template (the face crop, face_size). A query is cropped
with `border` extra pixels on each side; cv2.matchTemplate with normalized
correlation (TM_CCOEFF_NORMED) slides the template over it, so shifts up to
`border` px are tolerated. Every template is also tried rotated by 180 deg
(a tile standing upside down). Colour mode matches all three BGR channels
(red vs green dots and bamboo differ in colour); gray mode uses gray only.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class Match:
    label: int
    score: float
    rotated: bool                 # best match was the 180-deg template
    runner_up: Optional[int]      # best other label
    runner_up_score: float

    @property
    def margin(self) -> float:
        return self.score - self.runner_up_score


class TemplateClassifier:
    """`scales`: template sizes tried (1.0 = as cut); each must fit in the query."""

    def __init__(self, border: int, color: bool = True, scales=(1.0,)):
        if border < 0:
            raise ValueError("border must be >= 0")
        self.border = border
        self.color = color
        self.scales = tuple(scales)
        self.templates: Dict[int, List[Tuple[np.ndarray, np.ndarray]]] = {}

    def _prep(self, img: np.ndarray) -> np.ndarray:
        if not self.color and img.ndim == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return img.astype(np.float32)

    def add(self, label: int, face: np.ndarray) -> None:
        t = self._prep(face)
        h, w = t.shape[:2]
        variants = []
        for s in self.scales:
            ts = t if s == 1.0 else cv2.resize(t, (int(round(w * s)), int(round(h * s))),
                                               interpolation=cv2.INTER_AREA)
            variants.append((ts, cv2.rotate(ts, cv2.ROTATE_180)))
        self.templates[label] = variants

    def scores(self, query: np.ndarray) -> Dict[int, Tuple[float, bool]]:
        """label -> (best score, rotated). `query` = face crop with the border."""
        q = self._prep(query)
        out = {}
        for label, variants in self.templates.items():
            best = (-2.0, False)
            for t, t180 in variants:
                if q.shape[0] < t.shape[0] or q.shape[1] < t.shape[1]:
                    raise ValueError("query %s smaller than template %s"
                                     % (q.shape[:2], t.shape[:2]))
                s0 = float(cv2.matchTemplate(q, t, cv2.TM_CCOEFF_NORMED).max())
                s1 = float(cv2.matchTemplate(q, t180, cv2.TM_CCOEFF_NORMED).max())
                cand = (s1, True) if s1 > s0 else (s0, False)
                if cand[0] > best[0]:
                    best = cand
            out[label] = best
        return out

    def predict(self, query: np.ndarray, labels: Optional[List[int]] = None) -> Match:
        sc = self.scores(query)
        if labels is not None:
            sc = {k: v for k, v in sc.items() if k in labels}
        ranked = sorted(sc.items(), key=lambda kv: -kv[1][0])
        (best, (s, rot)) = ranked[0]
        ru, (rs, _) = ranked[1] if len(ranked) > 1 else (None, (-1.0, False))
        return Match(best, s, rot, ru, rs)
