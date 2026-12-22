"""Synthetic distortions of a tile region, for robustness tests (vision prototype).

Each function takes the full image and a tile box and returns a distorted
copy of the image plus the box where the tile now is, so the face can be
cropped exactly as in normal use (the crop itself is part of the test).
Only the area around the box is processed.
"""
from __future__ import annotations

from typing import Callable, Dict, Tuple

import cv2
import numpy as np

Box = Tuple[int, int, int, int]


def _patch(img: np.ndarray, box: Box, pad: float = 0.35):
    """Tile with context: returns patch and the box inside the patch."""
    x, y, w, h = box
    px, py = int(w * pad), int(h * pad)
    H, W = img.shape[:2]
    x0, y0 = max(0, x - px), max(0, y - py)
    x1, y1 = min(W, x + w + px), min(H, y + h + py)
    return img[y0:y1, x0:x1].copy(), (x - x0, y - y0, w, h)


def _warp(img, box, M):
    patch, b = _patch(img, box)
    h, w = patch.shape[:2]
    if M.shape == (2, 3):
        out = cv2.warpAffine(patch, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    else:
        out = cv2.warpPerspective(patch, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    return out, b


def rotate(img, box, deg):
    """Rotation about the tile centre; the box stays (crop sees the rotated tile)."""
    patch, b = _patch(img, box)
    cx, cy = b[0] + b[2] / 2, b[1] + b[3] / 2
    M = cv2.getRotationMatrix2D((cx, cy), deg, 1.0)
    return _warp(img, box, M)


def rotate180(img, box):
    patch, b = _patch(img, box)
    h, w = patch.shape[:2]
    out = cv2.rotate(patch, cv2.ROTATE_180)
    x, y, bw, bh = b
    return out, (w - x - bw, h - y - bh, bw, bh)


def scale(img, box, f):
    """Tile appears f times larger / smaller, but the crop box is unchanged."""
    patch, b = _patch(img, box)
    cx, cy = b[0] + b[2] / 2, b[1] + b[3] / 2
    M = cv2.getRotationMatrix2D((cx, cy), 0.0, f)
    return _warp(img, box, M)


def shift(img, box, dx, dy):
    """Crop box misplaced by (dx, dy) px."""
    patch, b = _patch(img, box)
    return patch, (b[0] + dx, b[1] + dy, b[2], b[3])


def tilt(img, box, top_scale):
    """Perspective: top edge of the tile `top_scale` x as wide (camera looking at an angle)."""
    patch, b = _patch(img, box)
    x, y, w, h = b
    d = w * (1 - top_scale) / 2
    src = np.float32([[x, y], [x + w, y], [x + w, y + h], [x, y + h]])
    dst = np.float32([[x + d, y], [x + w - d, y], [x + w, y + h], [x, y + h]])
    M = cv2.getPerspectiveTransform(src, dst)
    return _warp(img, box, M)


def blur(img, box, sigma):
    patch, b = _patch(img, box)
    return cv2.GaussianBlur(patch, (0, 0), sigma), b


def brightness(img, box, gain, offset):
    patch, b = _patch(img, box)
    out = np.clip(patch.astype(np.float32) * gain + offset, 0, 255).astype(np.uint8)
    return out, b


def noise(img, box, sigma, seed=0):
    patch, b = _patch(img, box)
    rng = np.random.default_rng(seed)
    out = np.clip(patch.astype(np.float32) + rng.normal(0, sigma, patch.shape), 0, 255)
    return out.astype(np.uint8), b


def jpeg(img, box, quality):
    patch, b = _patch(img, box)
    ok, enc = cv2.imencode(".jpg", patch, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR), b


def warm_light(img, box, k):
    """Colour cast: more red, less blue (warm lamp)."""
    patch, b = _patch(img, box)
    out = patch.astype(np.float32)
    out[..., 2] *= 1 + k
    out[..., 0] *= 1 - k
    return np.clip(out, 0, 255).astype(np.uint8), b


# name -> function(img, box) -> (image, box)
DISTORTIONS: Dict[str, Callable] = {
    "none": lambda i, b: _patch(i, b),
    "rot180": rotate180,
    "rot+5": lambda i, b: rotate(i, b, 5),
    "rot-5": lambda i, b: rotate(i, b, -5),
    "rot+10": lambda i, b: rotate(i, b, 10),
    "scale0.9": lambda i, b: scale(i, b, 0.9),
    "scale1.1": lambda i, b: scale(i, b, 1.1),
    "shift(4,3)": lambda i, b: shift(i, b, 4, 3),
    "shift(-6,-5)": lambda i, b: shift(i, b, -6, -5),
    "tilt0.85": lambda i, b: tilt(i, b, 0.85),
    "tilt0.7": lambda i, b: tilt(i, b, 0.7),
    "blur1.5": lambda i, b: blur(i, b, 1.5),
    "blur3": lambda i, b: blur(i, b, 3.0),
    "dark0.6": lambda i, b: brightness(i, b, 0.6, 0),
    "bright+40": lambda i, b: brightness(i, b, 1.0, 40),
    "lowcontrast": lambda i, b: brightness(i, b, 0.6, 60),
    "noise12": lambda i, b: noise(i, b, 12),
    "jpeg30": lambda i, b: jpeg(i, b, 30),
    "warm0.2": lambda i, b: warm_light(i, b, 0.2),
    "blur2+dark+shift": lambda i, b: shift(*blur(*brightness(i, b, 0.7, 0), 2.0), 3, -3),
}
