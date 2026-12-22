"""Webcam auto-find of the 17 touching faces.

Real images: data/lab_1207/webcam/touch_1 / touch_2 (guide paper) and touch_gap (a gap in
the row: must be refused). Synthetic: touch_1 / touch_2 with the paper replaced by the black
cloth (tests/cloth_synth.py). Reference: the 17 points clicked by eye on 12/07
(data/results/lab_1207/touch_webcam_1207.json "points_touch"); the clicks are not exact, so
the tolerance is a fifth of the pitch (75.6 px).
"""
import json
import os

import cv2
import numpy as np
import pytest

from tests import cloth_synth as cs
from vision import face_geometry as fg
from vision import webcam_find as wf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEB = os.path.join(ROOT, "data", "lab_1207", "webcam")
GT = os.path.join(ROOT, "data", "results", "lab_1207", "touch_webcam_1207.json")

pytestmark = pytest.mark.skipif(not (os.path.exists(GT) and os.path.exists(
    os.path.join(WEB, "touch_1.png"))), reason="12/07 webcam images missing")


@pytest.fixture(scope="module")
def clicks():
    with open(GT, encoding="utf-8") as fp:
        return np.array(json.load(fp)["points_touch"])


def _image(name, kind):
    return cv2.imread(os.path.join(WEB, name + ".png")) if kind == "paper" else \
        cs.webcam_cloth(name)


@pytest.mark.parametrize("name", ["touch_1", "touch_2"])
@pytest.mark.parametrize("kind", ["paper", "cloth"])
def test_auto_find_matches_the_clicks(clicks, name, kind):
    pts, rep = wf.find_faces(_image(name, kind))
    d = np.asarray(pts) - clicks
    assert rep["seams_found"] >= 15 and rep["resid_px"] < 1.5
    assert np.abs(d[:, 0]).max() < 15.0 and abs(d[:, 0].mean()) < 2.0
    assert np.abs(d[:, 1]).max() < 15.0
    # position 1 is the left end
    assert pts[0][0] < pts[16][0]


@pytest.mark.parametrize("name", ["touch_1", "touch_2"])
def test_face_geometry_bottom_edge_on_cloth(name):
    img = cs.webcam_cloth(name)
    pts, _ = wf.find_faces(img)
    geo = fg.build([img], pts, 24.7, 24.7)
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(float)
    assert fg.table_kind(g, np.array(geo.centres), np.array(geo.widths)) == "down"
    assert len(geo.info["bottom_used"]) >= 15


def test_a_row_with_a_gap_is_refused():
    img = cv2.imread(os.path.join(WEB, "touch_gap.png"))
    with pytest.raises(wf.FindError):
        wf.find_faces(img)


def test_an_empty_scene_is_refused():
    img = np.full((1080, 1920, 3), 30, np.uint8)
    with pytest.raises(wf.FindError):
        wf.find_faces(img)


# ---- 12/10 (lab B): bare cloth, ceiling lamp in view; the old search found 0 of these ----------
B10 = os.path.join(ROOT, "data", "lab_1210", "webcam")
B10_LAYOUT = os.path.join(ROOT, "data", "lab_1210", "session_layout_172725.json")
B10_NAMES = ["minimum_9a_172247_1.png", "minimum_9a_172247_5.png", "check_game_172318_1_1.jpg",
             "check_game_172318_3_1.jpg", "gap_fill.png", "row_rot_1.png", "row_rot_2.png"]
lab_b = pytest.mark.skipif(not all(os.path.exists(p) for p in
                                   [B10_LAYOUT] + [os.path.join(B10, n) for n in B10_NAMES]),
                           reason="12/10 webcam images missing")


def _b10(name="minimum_9a_172247_1.png"):
    with open(B10_LAYOUT, encoding="utf-8") as fp:
        ref = np.array(json.load(fp)["webcam"]["points_px"])
    return cv2.imread(os.path.join(B10, name)), ref


@lab_b
@pytest.mark.parametrize("name", B10_NAMES)
def test_lab_b_images_match_the_clicks(name):
    img, ref = _b10(name)
    pts, rep = wf.find_faces(img)
    d = np.asarray(pts) - ref
    assert rep["found_by"] == "row"
    assert np.abs(d[:, 0]).max() < 15.0 and np.abs(d[:, 1]).max() < 15.0


def _cover(img, u0, u1, value=38):
    out = img.copy()
    out[700:880, int(u0):int(u1)] = value
    return out


@lab_b
@pytest.mark.parametrize("missing", [1, 2, 9, 16, 17])
@pytest.mark.parametrize("half_px", [36, 40, 44])
def test_lab_b_row_of_16_is_refused(missing, half_px):
    img, ref = _b10()
    u = ref[missing - 1][0]
    with pytest.raises(wf.FindError):
        wf.find_faces(_cover(img, u - half_px, u + half_px))


@lab_b
@pytest.mark.parametrize("side", [-1, 1])
def test_lab_b_row_of_18_is_refused(side):
    img, ref = _b10()
    end, p = (ref[0] if side < 0 else ref[16]), 75
    out = img.copy()
    x = int(end[0] - 37)
    out[700:850, x + side * p:x + side * p + p] = img[700:850, x:x + p]
    with pytest.raises(wf.FindError):
        wf.find_faces(out)


@pytest.mark.parametrize("name", ["row_A.png", "row_A_2.png"])
def test_an_unusable_image_is_refused_without_a_crash(name):
    img = cv2.imread(os.path.join(WEB, name))
    if img is None:
        pytest.skip("image missing")
    with pytest.raises(wf.FindError):
        wf.find_faces(img)


def _flat_tiles(gap_px, behind):
    img, ref = _b10()
    out = img.copy()
    u0 = int(ref[16][0] + 38 + gap_px)
    if behind is not None:
        out[640:744, u0:u0 + 3 * 75] = behind
    out[744:789, u0:u0 + 3 * 75] = (120, 126, 124)
    return out, ref


@lab_b
@pytest.mark.parametrize("gap_px", [0, 92])
def test_lab_b_flat_meld_tiles_beyond_tile_17_are_ignored(gap_px):
    """Flat tiles (0.6 of a face tall) beside tile 17, touching or ~3 cm off."""
    out, ref = _flat_tiles(gap_px, 38)
    pts, rep = wf.find_faces(out)
    assert np.abs((np.asarray(pts) - ref)[:, 0]).max() < 15.0


@lab_b
def test_flat_tiles_with_something_bright_behind_are_never_a_wrong_row():
    out, ref = _flat_tiles(0, None)              # white paper and a mouse lie behind there
    with pytest.raises(wf.FindError):            # -> the old webcam points stay (loop)
        wf.find_faces(out)
