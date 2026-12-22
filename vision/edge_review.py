"""Retry only an ambiguous discard at the photo pose. Never update the baseline here."""
import cv2 as cv
import numpy as np
from .tm_discard import new_light


def retry_edge(det, base, frame, original):
    if original.get('reason') != 'multiple changes' or original.get('accepted'):
        return original
    if original.get('regions') != 2 or original.get('lost_px', 0) > 500*(frame.shape[1]/2592.)**2:
        return original
    f = frame.copy()
    f[det.ignore] = base[det.ignore]
    if original.get('wall_tiles'):
        f, _ = det._without_melds(base, f)
    h, w = f.shape[:2]
    scale = w/2592.
    cs = cv.findContours(new_light(base, f), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[-2]
    cs = [c for c in cs if cv.contourArea(c) > 1800*scale**2]
    if len(cs) != 2:
        return original
    small, tile = sorted(cs, key=cv.contourArea)
    x, y, width, height = cv.boundingRect(small)
    if (min(x, y, w-x-width, h-y-height) >= 20*scale
            or min(cv.minAreaRect(small)[1]) >= 55*scale
            or cv.contourArea(small) >= 4000*scale**2):
        return original
    # A partially visible real tile at the table boundary must not be erased.
    quad = det.geo.to_robot(cv.boxPoints(cv.minAreaRect(small)))
    if not all(cv.pointPolygonTest(det.play_area, tuple(map(float, p)), True) < -3 for p in quad):
        return original
    tx, ty, tw, th = cv.boundingRect(tile)
    if max(x-tx-tw, tx-x-width, y-ty-th, ty-y-height) < 35*scale:
        return original
    out = frame.copy()
    at = cv.drawContours(np.zeros((h,w), np.uint8), [small], -1, 255, -1)
    at = cv.dilate(at, np.ones((7,7), np.uint8)) > 0
    out[at] = base[at]
    result = det.check(base, out)
    if (not result.get('accepted') or result.get('seat_check') != 'ok'
            or result.get('regions') != 1 or result.get('score',0) < .80
            or result.get('margin',0) < .12):
        return original
    result['ignored_edge'] = [x, y, width, height]
    return result
