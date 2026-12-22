"""Touching hand row (12/08) on the real 12/07 images.

touch_1 / touch_2 / touch_gap (data/lab_1207/webcam/): 17 touching tiles, 8p..1p 9m..1m,
the webcam not moved since the row_A clicks. The 17 touching points were predicted from
those clicks (data/results/lab_1207/touch_webcam_1207.json, points_touch): lab B clicks
them on the real row."""
import json
import math
import os

import cv2
import numpy as np
import pytest

from common import session_layout as sl
from common.config import DEFAULT_PATH, Config, ConfigError
from mahjong.tiles import tile_index
from robot.actions import Actions, CheckNeeded
from robot.arm import FakeArm
from robot.positions import FixedPositions, SessionLayoutPositions
from tests.helpers import make_spaced
from vision import face_geometry as fg
from vision.hand_row import HandRowReader, hand_tile_reader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LAB = os.path.join(ROOT, "data", "lab_1207")
RES = os.path.join(ROOT, "data", "results", "lab_1207", "touch_webcam_1207.json")
ROW = "8p 7p 6p 5p 4p 3p 2p 1p 9m 8m 7m 6m 5m 4m 3m 2m 1m".split()
P = 420.0 / 17                                           # 12/07 row_length_mm 420

need = pytest.mark.skipif(not os.path.exists(os.path.join(LAB, "webcam", "touch_1.png")),
                          reason="12/07 lab images not here")


def img(name):
    return cv2.imread(os.path.join(LAB, "webcam", name + ".png"))


def points():
    with open(RES, encoding="utf-8") as fp:
        return json.load(fp)["points_touch"]


@need
def test_face_geometry_builds_on_the_touching_row():
    """12/08: the old pitch-scaled edge windows raised GeometryError (11 of 17 tops)."""
    cfg = Config.load(DEFAULT_PATH)
    geo = fg.build([img("touch_1"), img("touch_2")], points(), cfg.get("tiles.width_mm", float), P)
    assert len(geo.info["top_used"]) >= 15 and len(geo.info["bottom_used"]) >= 15
    assert 70 < geo.widths[8] < 78                                # face width ~ pitch in px
    assert 1.15 < geo.height(8) / geo.widths[8] < 1.8


@need
def test_spaced_row_geometry_is_unchanged_by_the_fix():
    """The windows now scale with the face width x 35.80 / 24.70 = the old pitch windows."""
    with open(os.path.join(LAB, "session_layout_195313.json"), encoding="utf-8") as fp:
        cam = json.load(fp)["webcam"]
    old = cam["face_geometry"]
    geo = fg.build([img("row_A")], cam["points_px"], 24.7,
                   sl.pitch(json.load(open(os.path.join(LAB, "session_layout_195313.json")))))
    assert abs(geo.top[0] + geo.top[1] * 960 - (old["top"][0] + old["top"][1] * 960)) < 1.5
    assert abs(geo.bottom[0] + geo.bottom[1] * 960
               - (old["bottom"][0] + old["bottom"][1] * 960)) < 1.5


@need
@pytest.mark.parametrize("name,empty", [("touch_1", ()), ("touch_2", ()), ("touch_gap", (6, 12))])
def test_runtime_reader_reads_the_touching_row(name, empty):
    cfg = Config.load(DEFAULT_PATH)
    pts = points()
    geo = fg.build([img("touch_1"), img("touch_2")], pts, cfg.get("tiles.width_mm", float), P)
    reader = HandRowReader(cfg, pts, geo.size_px, [P] * 16, hand_tile_reader(cfg), geo)
    r = reader.read(img(name), list(range(1, 18)))
    for k in range(1, 18):
        if k in empty:
            assert k not in r.standing, k
        else:
            assert k in r.standing, k
            assert r.reads[k].label == tile_index(ROW[k - 1]) and r.reads[k].accepted, k
            assert abs(r.offsets.get(k, 0.0)) < 1.0                # touching: about 0


def touching_cfg(**layout):
    cfg = Config.load(DEFAULT_PATH)
    d = json.loads(json.dumps(cfg._data))
    d["robot"]["photo_pose"] = [252.83, 478.28, 682.27, -179.99, 0.0, 45.0]
    d["layout"].update(layout)
    return Config(d, "touching test")


def touching_actions(cfg=None, positions=None):
    cfg = cfg or touching_cfg()
    pos = positions or SessionLayoutPositions(data=sl.method_b_layout(cfg))
    return Actions(FakeArm(cfg), cfg, need_push=False, positions=pos)


def test_touching_row_checks_and_offsets():
    act = touching_actions()
    assert act.touching and abs(act.pitch - 24.7) < 0.02
    # a webcam offset is checked (CHECK above push.max_offset_mm) but not added
    assert act.centre_xy(9, 2.0) == act.centre_xy(9, 0.0)
    with pytest.raises(CheckNeeded):
        act.centre_xy(9, 6.0)
    # the fingers cannot go into gaps that do not exist
    cfg = touching_cfg()
    cfg._data["pick"]["grip_axis"] = "sides"
    with pytest.raises(ConfigError, match="grip_axis"):
        touching_actions(cfg)


def test_touching_flag_refuses_a_spaced_row_and_the_reverse():
    cfg = touching_cfg()
    spaced = make_spaced(json.loads(json.dumps(cfg._data)))
    rows = sl.method_b_layout(Config(spaced, "spaced"))
    with pytest.raises(ConfigError, match="must equal the tile width"):
        touching_actions(cfg, SessionLayoutPositions(data=rows))
    spaced["layout"]["touching"] = False
    s_cfg = Config(spaced, "spaced")
    with pytest.raises(ConfigError, match="half the gap"):          # touching row, spaced rules
        touching_actions(s_cfg, SessionLayoutPositions(data=sl.method_b_layout(cfg)))
    touching_actions(s_cfg, SessionLayoutPositions(data=rows))      # spaced + spaced: fine


def test_measured_touching_points_may_differ_by_up_to_one_mm():
    """Camera seams (12/08) gave single tile widths 24.48 .. 24.94 mm."""
    cfg = touching_cfg()
    row = sl.positions(sl.method_b_layout(cfg))
    u = np.subtract(row[-1], row[0]) / math.dist(row[0], row[-1])
    pts = [list(np.add(p, u * (-0.25 if k % 2 else 0.0))) for k, p in enumerate(row)]
    touching_actions(cfg, FixedPositions(pts, "camera"))             # min spacing 24.46
    pts[5] = list(np.add(row[5], u * -1.5))                          # 23.2 mm to position 5
    with pytest.raises(ConfigError, match="must equal the tile width"):
        touching_actions(cfg, FixedPositions(pts, "camera"))


def test_grip_height_18_and_release_z_129():
    """Grip 3 mm higher. 12/11: 36 deg -> the check needs >= 129.02;
    release_z 175 is tried first, 129.1 also passes."""
    act = touching_actions()
    assert act.grip_z == pytest.approx(125.2) and act.release_z == 130.0   # lab 12/14
    assert act.min_release_z() == pytest.approx(129.02, abs=0.01)
    low = touching_cfg()
    low._data["pick"]["release_z"] = 129.1
    touching_actions(low)
    assert act.body_gap() >= 5.0
    cfg = touching_cfg()
    cfg._data["pick"]["release_z"] = 127.0                      # the old value now fails
    with pytest.raises(ConfigError, match="release_z 127.0 too low"):
        touching_actions(cfg)
