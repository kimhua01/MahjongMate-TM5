"""Lab 12/14 problems, tested offline on the real images of that day (data/lab_1214/,
images not in Git: skipped when missing).

game_203228: tiles 3 and 4 lay flat after the chow push, the webcam counted them standing.
game_203707: tile 12 stood 4.8-4.9 mm off the row in all 3 looks -> CameraStop. Since 12/15
    such a look asks 請把牌推緊 + Enter and the next look follows.
"""
import copy
import glob
import os

import cv2
import pytest

from app import row_camera as rcm
from common.config import Config
from robot.arm import FakeArm
from vision import face_geometry as fg
from vision import webcam_find as wf
from vision.center_camera import FileFrames
from vision.hand_row import HandRowReader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LAB = os.path.join(ROOT, "data", "lab_1214")
CFG = Config.load(os.path.join(ROOT, "config", "mahjongmate.json"))
need = pytest.mark.skipif(not os.path.exists(os.path.join(LAB, "webcam",
                                                          "check_game_203228_31_1.jpg")),
                          reason="12/14 lab images not here")


def reader():
    full = cv2.imread(os.path.join(LAB, "webcam", "game_203228_step004_discard.jpg"))
    pts, _ = wf.find_faces(full)
    return HandRowReader(CFG, pts, (1920, 1080), [24.7] * 16, None,
                         fg.build([full], pts, 24.72, 24.7))


@need
def test_flat_chow_tiles_are_not_standing():
    r = reader()
    files = sorted(glob.glob(os.path.join(LAB, "webcam", "check_game_203228_*.jpg")))
    assert len(files) == 20
    for f in files:
        st = r.read(cv2.imread(f)).standing
        assert 3 not in st and 4 not in st and len(st) == 14, f


@need
def test_standing_rows_of_the_day_are_unchanged():
    r = reader()
    for name in ("game_203228_step030_chow.jpg", "game_204720_step024_chow.jpg",
                 "webcam_setup_202734.jpg", "game_203707_step006_discard.jpg"):
        st = r.read(cv2.imread(os.path.join(LAB, "webcam", name))).standing
        assert len(st) >= 16, name


def top_camera(images, answers):
    d = copy.deepcopy(CFG._data)
    d["vision"]["top"]["calib_file"] = "config/top_calib_1207_single_acc1210.json"
    d["vision"]["top"]["accuracy_file"] = "config/top_accuracy_1210.json"
    cfg = Config(d, "test")
    arm = FakeArm(cfg, echo=False)
    asked, said = [], []

    def ask(q):
        asked.append(q)
        return answers.pop(0) if answers else ""
    rc = rcm.RowCamera(cfg, arm, FileFrames(images), ask=ask, say=said.append,
                       folder=os.path.join(os.environ.get("TMPDIR", "/tmp"), "mm_test_cam"))
    return rc, asked, said


EXPECTED = [p for p in range(1, 18) if p != 13]
FAIL = [os.path.join(LAB, "camera", "game_top_%s.jpg" % t) for t in ("204015", "204020", "204025")]
OK = os.path.join(LAB, "camera", "game_top_204906.jpg")       # 20:49 look before the push: passed


@need
def test_off_row_look_asks_to_push_together_then_stops():
    rc, asked, said = top_camera(list(FAIL), [])
    with pytest.raises(rcm.CameraStop):
        rc.look(EXPECTED)
    assert len(asked) == 2 and all("請把牌推緊" in q and "第 12 張" in q for q in asked)


@need
def test_off_row_look_then_a_good_look_goes_on():
    rc, asked, said = top_camera([FAIL[0], OK], [])
    res = rc.look(EXPECTED)
    assert len(asked) == 1 and res.count() == 16


@need
def test_off_row_q_stops():
    rc, asked, said = top_camera(list(FAIL), ["q"])
    with pytest.raises(rcm.CameraStop, match="stopped with q"):
        rc.look(EXPECTED)


def test_off_row_only_parser():
    p = "tile 12 is 4.9 mm off the row (max 3.0): tile tilted or not touching?"
    assert rcm.off_row_only([p]) == [(12, 4.9)]
    assert rcm.off_row_only([p, "TM camera sees tiles at 1-16, expected 1-17"]) == []
    assert rcm.off_row_only([]) == []
