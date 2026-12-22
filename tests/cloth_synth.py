"""SYNTHETIC bare-cloth images made from the real 12/07 images.

No image of tiles on the bare black cloth exists yet from either camera (lab B starts with
photos). These stand-ins keep the real tiles and replace the white guide paper by the real
black cloth of the same image:
  webcam  touch_1 / touch_2: paper pixels (bright, low saturation) below the faces' bottom
          line -> cloth texture copied from the bottom rows of the same image;
  TM      top_touch_45: everything outside the 17 tile tops (+ the visible back faces) ->
          cloth texture copied from the top part of the same image (black cloth).
What they cannot show: the real shading of the cloth next to a tile, shadows, the real edge
between an ivory face and the cloth. Image files only.
"""
import os

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LAB = os.path.join(ROOT, "data", "lab_1207")


def have(*names) -> bool:
    return all(os.path.exists(os.path.join(LAB, n)) for n in names)


def _tile(tex: np.ndarray, shape) -> np.ndarray:
    reps = (shape[0] // tex.shape[0] + 1, shape[1] // tex.shape[1] + 1, 1)
    return np.tile(tex, reps)[:shape[0], :shape[1]]


def webcam_cloth(name: str, bottom_line=None) -> np.ndarray:
    """touch_1 / touch_2 with the guide paper replaced by the black cloth."""
    img = cv2.imread(os.path.join(LAB, "webcam", name + ".png"))
    h, w = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    a, b = bottom_line or (963.3, -0.0299)      # face bottom ~ y = a + b u (12/07, find_faces)
    yy, xx = np.mgrid[0:h, 0:w]
    low = (hsv[..., 1] < 70) & (hsv[..., 2] > 120) & (yy < 1040)
    # below the faces, and beside the row (the paper strip runs past both ends of the row;
    # 12/07 faces span u 352..1638)
    paper = low & ((yy > a + b * xx + 3) | (((xx < 345) | (xx > 1645)) & (yy > 860)))
    paper = cv2.dilate(paper.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    paper &= (yy > a + b * xx + 1) | (xx < 340) | (xx > 1650)
    cloth = _tile(img[1045:1080], img.shape)
    out = img.copy()
    out[paper] = cloth[paper]
    return out


def top_cloth(cal, centres_st, dir_st, tile_w=24.7, tile_t=19.3, tile_h=32.8,
              img=None) -> np.ndarray:
    """top_touch_45 with everything but the tile tops (+ back faces) replaced by cloth."""
    if img is None:
        img = cv2.imread(os.path.join(LAB, "camera", "top_touch_45.png"))
    d = np.asarray(dir_st, np.float64)
    nrm = np.array([-d[1], d[0]])
    keep = np.zeros(img.shape[:2], np.uint8)
    for c in centres_st:
        c = np.asarray(c, np.float64)
        q = [c + sa * (tile_w / 2 + 0.4) * d + sb * nrm
             for sa, sb in ((-1, -tile_t / 2 - 6.0), (1, -tile_t / 2 - 6.0),
                            (1, tile_t / 2 + 0.3), (-1, tile_t / 2 + 0.3))]
        px = cal.top_to_image(np.array(q), tile_h).astype(np.int32)
        cv2.fillConvexPoly(keep, px, 1)
    cloth = _tile(img[60:420], img.shape)
    out = img.copy()
    out[keep == 0] = cloth[keep == 0]
    return out


def remove_tile(img, cal, centre_st, dir_st, tile_w=24.7, tile_t=19.3, tile_h=32.8):
    """A cloth image with one tile taken away (its slot -> cloth)."""
    d = np.asarray(dir_st, np.float64)
    nrm = np.array([-d[1], d[0]])
    c = np.asarray(centre_st, np.float64)
    q = [c + sa * (tile_w / 2 + 0.2) * d + sb * nrm
         for sa, sb in ((-1, -tile_t / 2 - 6.5), (1, -tile_t / 2 - 6.5),
                        (1, tile_t / 2 + 1.0), (-1, tile_t / 2 + 1.0))]
    m = np.zeros(img.shape[:2], np.uint8)
    cv2.fillConvexPoly(m, cal.top_to_image(np.array(q), tile_h).astype(np.int32), 1)
    cloth = _tile(img[60:420], img.shape)
    out = img.copy()
    out[m > 0] = cloth[m > 0]
    return out


def scaled(img: np.ndarray, f: float) -> np.ndarray:
    """The image scaled by f about its centre (a focus / height change of the camera)."""
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 0.0, f)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def rotated(img: np.ndarray, deg: float, centre_px) -> np.ndarray:
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D(tuple(float(v) for v in centre_px), deg, 1.0)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def loose_row(img, cal, centres_st, dir_st, gap_mm=0.5, pitch=None, tile_t=19.3, tile_h=32.8,
              keep_slot=8, cloth=None):
    """The row with a gap of gap_mm between every two tiles (12/09): each tile k
    (0-based) is cut out of `img` (its top + back faces, exactly one pitch wide, so the cuts
    tile the row) and moved (k - keep_slot) * gap_mm along the row; tile keep_slot + 1 stays.
    The background is the cloth (top_cloth). True moved centres: centres + (k - keep) gap d."""
    if cloth is None:
        cloth = top_cloth(cal, centres_st, dir_st, img=img)
    d = np.asarray(dir_st, np.float64)
    nrm = np.array([-d[1], d[0]])
    cs = np.asarray(centres_st, np.float64)
    if pitch is None:
        pitch = float(np.linalg.norm(cs[-1] - cs[0])) / (len(cs) - 1)
    bg = _tile(img[60:420], img.shape)
    out = cloth.copy()
    # clear the old tiles: everything of the row band -> cloth
    band = np.zeros(img.shape[:2], np.uint8)
    for c in cs:
        q = [c + sa * (pitch / 2 + 0.6) * d + sb * nrm
             for sa, sb in ((-1, -tile_t / 2 - 6.5), (1, -tile_t / 2 - 6.5),
                            (1, tile_t / 2 + 1.0), (-1, tile_t / 2 + 1.0))]
        cv2.fillConvexPoly(band, cal.top_to_image(np.array(q), tile_h).astype(np.int32), 1)
    out[band > 0] = bg[band > 0]
    h, w = img.shape[:2]
    for k, c in enumerate(cs):
        q = [c + sa * (pitch / 2) * d + sb * nrm
             for sa, sb in ((-1, -tile_t / 2 - 6.0), (1, -tile_t / 2 - 6.0),
                            (1, tile_t / 2 + 0.3), (-1, tile_t / 2 + 0.3))]
        m = np.zeros(img.shape[:2], np.uint8)
        cv2.fillConvexPoly(m, cal.top_to_image(np.array(q), tile_h).astype(np.int32), 1)
        shift = (k - keep_slot) * gap_mm * d
        p0, p1 = cal.top_to_image(np.array([c, c + shift]), tile_h)
        M = np.float32([[1, 0, p1[0] - p0[0]], [0, 1, p1[1] - p0[1]]])
        moved = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR)
        mm = cv2.warpAffine(m, M, (w, h), flags=cv2.INTER_NEAREST)
        out[mm > 0] = moved[mm > 0]
    return out
