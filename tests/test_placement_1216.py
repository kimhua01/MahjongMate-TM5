"""12/16: finding the tiles does not depend on the 50 mm rule, 16 or 17 tiles, the
pale tiles at the tile-1 end, and a row that was pushed along its line. Real 12/15 images. The
place_* images were saved with the boxes drawn on them: the drawn pixels are painted out first
(the tiles missed that day had no boxes, their pixels are the camera's)."""
import glob
import json
import os

import cv2
import numpy as np
import pytest

from app import row_camera as rcm
from common.config import DEFAULT_PATH, Config
from robot.arm import FakeArm
from vision import face_geometry as fg
from vision import row_locate as rl
from vision import webcam_find as wf
from vision.center_camera import FileFrames
from vision.hand_row import HandRowReader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAM = os.path.join(ROOT, "data", "lab_1215", "camera")
WEB = os.path.join(ROOT, "data", "lab_1215", "webcam")
CFG = Config.load(DEFAULT_PATH)
CAL, LIM = rcm.load_calib(CFG), rcm.free_cfg(CFG)
pytestmark = pytest.mark.skipif(not os.path.exists(os.path.join(CAM, "place_220141.jpg")),
                                reason="12/15 lab images not here")


def undrawn(name):
    img = cv2.imread(os.path.join(CAM, name + ".jpg"))
    b, g, r = [img[..., k].astype(int) for k in range(3)]
    m = ((g - np.maximum(b, r) > 55) | (r - np.maximum(b, g) > 90)).astype(np.uint8)
    m = cv2.dilate(m, np.ones((3, 3), np.uint8))
    m[:60] = 0
    return cv2.inpaint(img, m, 3, cv2.INPAINT_TELEA)


def locate(img, **kw):
    return rl.locate_with_scale(img, CAL, 24.7, 19.3, 32.8, LIM, fixed=True, **kw)[0]


@pytest.mark.parametrize("name", ["place_220141", "place_220244", "place_220343", "place_220448",
                                  "place_220702", "place_fail_220259", "place_fail_220322"])
def test_pale_tiles_at_the_tile_1_end_are_found(name):
    """The light is redder at the left image border: green backs with hue 28-32 (rule 30..)."""
    assert locate(undrawn(name)).standing() == list(range(1, 18))


def test_a_row_of_15_stays_15():
    res = locate(undrawn("place_211037"))
    assert res.standing() == list(range(1, 16))
    ok, lines, det = rcm.placement_advice(res, CFG, LIM, None, CAL, (1944, 2592, 3))
    assert not ok and "只找到 15 張牌" in lines[0] and "16 張（莊家 17 張）" in lines[-1]


def game(t):
    return cv2.imread(os.path.join(CAM, "game_top_%s.jpg" % t))


def test_game_215321_first_look_keeps_slot_1():
    """Tile 1 was missed in the first look, every later look then had "a tile before slot 1".
    The row itself had moved 0.2 mm, not 3 tiles."""
    st = [1, 2, 3, 4, 5, 6, 7, 9, 10, 12]
    first = locate(game("215333"))
    assert first.standing() == st
    for t in ("215403", "215408", "215413"):
        assert locate(game(t), ref_slot1_st=first.info["slot1_st"]).standing() == st


def camera(images, tmp_path, **kw):
    said, log = [], []
    rc = rcm.RowCamera(CFG, FakeArm(CFG, echo=False), FileFrames(images), say=said.append,
                       log=log.append, folder=str(tmp_path), **kw)
    return rc, said, log


@pytest.mark.parametrize("tiles", [-3, 3, 1])
def test_a_pushed_row_is_numbered_again(tmp_path, tiles):
    """The same image, slot 1 remembered `tiles` away = the whole row was pushed."""
    f = os.path.join(CAM, "game_top_215403.jpg")
    rc, said, log = camera([f, f], tmp_path)
    st = [1, 2, 3, 4, 5, 6, 7, 9, 10, 12]
    good = rc.look(expected=st)
    d = np.asarray(good.info["dir_st"])
    rc.ref_slot1 = list(np.asarray(good.info["slot1_st"]) - tiles * 24.8 * d)
    again = rc.look(expected=st)
    assert again.standing() == st
    assert np.allclose(again.centres_xy, good.centres_xy, atol=0.3)
    ev = [e for e in log if e.get("event") == "slot1_anchored"]
    assert len(ev) == 1 and ev[0]["row_moved_tiles"] == pytest.approx(tiles, abs=0.1)
    assert np.allclose(rc.ref_slot1, good.info["slot1_st"], atol=0.3)


def test_an_empty_slot_1_at_the_start_is_numbered_from_the_game_state(tmp_path):
    f = os.path.join(CAM, "game_top_215403.jpg")
    rc, said, log = camera([f], tmp_path)
    assert rc.look(expected=[2, 3, 4, 5, 6, 7, 8, 10, 11, 13]).standing()[0] == 2


def test_another_pattern_is_not_forced(tmp_path):
    f = os.path.join(CAM, "game_top_215403.jpg")
    rc, said, log = camera([f] * 3, tmp_path)
    with pytest.raises(rcm.CameraStop, match="expected 1-8, 10, 12"):
        rc.look(expected=[1, 2, 3, 4, 5, 6, 7, 8, 10, 12])


def test_too_far_row_says_which_way(tmp_path):
    rc, said, log = camera([os.path.join(CAM, "game_top_215403.jpg")], tmp_path)
    res = rc.look()
    xy = np.asarray(res.centres_xy)
    u = (xy[16] - xy[0]) / np.linalg.norm(xy[16] - xy[0])
    res.centres_xy = [tuple(q) for q in xy - 75.0 * u]
    text = rc._move_back(res)
    assert text[0].startswith("認得到全部的牌，但手臂不能去那裡（離參考位置太遠）")
    assert "整排往機器人底座方向（第 17 張那一端）移大約" in text[1]
    probs = ["a slot is 75 mm from the area of the accuracy test (max 50): move the row back"]
    assert rcm.fixable(probs) and rcm.fix_message(res, probs) == ("", [])


# ---- placement messages --------------------------------------------------------------------
def _with(res, n, gap=None):
    import copy
    out = copy.deepcopy(res)
    out.occupied = [k < n and k + 1 != gap for k in range(17)]
    return out


def test_sixteen_or_seventeen_tiles_side_by_side():
    res = locate(cv2.imread(os.path.join(CAM, "setup_top_raw_212106.jpg")))
    shape = (1944, 2592, 3)
    tested = rcm.tested_area(CFG, CAL)
    for n in (16, 17):
        ok, lines, det = rcm.placement_advice(_with(res, n), CFG, LIM, tested, CAL, shape)
        assert ok and lines == [], (n, lines)
    ok, lines, det = rcm.placement_advice(_with(res, 17, gap=5), CFG, LIM, tested, CAL, shape)
    assert not ok and det["gaps"] == [5] and "第 5 格空著" in lines[0]


def test_motion_limits_have_their_own_message():
    res = locate(cv2.imread(os.path.join(CAM, "setup_top_raw_212106.jpg")))
    xy = np.asarray(res.centres_xy)
    u = (xy[16] - xy[0]) / np.linalg.norm(xy[16] - xy[0])
    far = _with(res, 16)
    far.centres_xy = [tuple(q) for q in xy + 60 * np.array([u[1], -u[0]])]
    ok, lines, det = rcm.placement_advice(far, CFG, LIM, rcm.tested_area(CFG, CAL), CAL,
                                          (1944, 2592, 3))
    assert not ok and det["fails"] == ["far"]
    assert lines[0].startswith("認得到全部 16 張牌，但手臂不能去那裡（離參考位置太遠）")
    assert "張牌寬" in lines[1]


# ---- webcam --------------------------------------------------------------------------------
def test_webcam_finds_sixteen_faces_and_box_17():
    """No real photo of a bare 16-tile row exists: tile 17 is covered with the cloth."""
    img = cv2.imread(os.path.join(WEB, "webcam_setup_raw_212111.jpg"))
    full = np.asarray(wf.find_faces(img)[0])
    pw = (full[16] - full[14])[0] / 2
    x0, y0, h = int(full[16][0] - pw / 2), int(full[16][1] - pw), int(1.8 * pw)
    img[y0:y0 + h, x0:] = cv2.GaussianBlur(img[y0 + h:y0 + 2 * h, x0:], (9, 9), 0)
    with pytest.raises(wf.FindError):
        wf.find_faces(img)
    pts, rep = wf.find_faces(img, n=16)
    assert len(pts) == 17 and np.abs(np.asarray(pts) - full)[:, 0].max() < 2.0
    fg.build([img], pts, 24.72, 24.7)


@pytest.mark.parametrize("tiles", [-3.0, -1.4, 2.3])
def test_webcam_boxes_follow_a_pushed_row(tiles):
    ref = cv2.imread(os.path.join(WEB, "webcam_place_raw_220729.jpg"))
    pts = wf.find_faces(ref)[0]
    hand = HandRowReader(CFG, pts, (1920, 1080), [24.7] * 16, None,
                         fg.build([ref], pts, 24.72, 24.7))
    img = cv2.imread(os.path.join(WEB, "game_221002_step004_reveal.jpg"))
    st = hand.read(img).standing
    assert st == [1, 2, 3, 4, 5, 6, 7, 9, 10, 12]
    push = cv2.warpAffine(img, np.float32([[1, 0, tiles * 76.4], [0, 1, 0]]), (1920, 1080),
                          borderMode=cv2.BORDER_REPLICATE)
    assert hand.read(push).standing != st
    s = hand.find_shift(push, lambda r: r.standing == st)
    assert s == pytest.approx(tiles, abs=0.2)
    assert hand.shifted(s).read(push).standing == st
    assert hand.find_shift(push, lambda r: r.standing == [1, 2, 4, 5, 8]) is None


def test_the_loop_moves_its_webcam_boxes_with_the_row():
    from types import SimpleNamespace as NS
    from app.loop import MainLoop
    ref = cv2.imread(os.path.join(WEB, "webcam_place_raw_220729.jpg"))
    pts = wf.find_faces(ref)[0]
    hand = HandRowReader(CFG, pts, (1920, 1080), [24.7] * 16, None,
                         fg.build([ref], pts, 24.72, 24.7))
    img = cv2.imread(os.path.join(WEB, "game_221002_step004_reveal.jpg"))
    push = cv2.warpAffine(img, np.float32([[1, 0, 152.8], [0, 1, 0]]), (1920, 1080),
                          borderMode=cv2.BORDER_REPLICATE)
    st, log, said = [1, 2, 3, 4, 5, 6, 7, 9, 10, 12], [], []
    loop = MainLoop.__new__(MainLoop)
    loop.perception = NS(hand=hand)
    loop.game = NS(occupied=lambda: st, closed={8, 11})
    loop.frames, loop.relocate, loop.pushed_key = [push], lambda *a: "", None
    loop.neighbour_check, loop.log, loop.say = dict(points=pts), NS(write=log.append), said.append
    assert loop._row_pushed(NS(standing=hand.read(push).standing))
    assert loop.perception.hand.read(push).standing == st
    assert log[-1]["event"] == "webcam_row_shift" and log[-1]["tiles"] == pytest.approx(2, abs=.2)
    assert loop.neighbour_check["points"][0][0] == pytest.approx(pts[0][0] + 152.8, abs=15)
    # a tile that is simply missing: nothing moves, no second search for the same pattern
    loop.frames, loop.game = [img], NS(occupied=lambda: st + [13], closed=set())
    assert not loop._row_pushed(NS(standing=st))
