"""--auto-center (12/15) and, since 12/16, a discard on a seat boundary is asked for, not only
logged. Real images of the 12/15 zone test tmzones3_194851 (16 placements)."""
import json
import os
from types import SimpleNamespace as NS

import cv2
import pytest

from app import attention, auto_center
from common.config import DEFAULT_PATH, Config
from mahjong.game import Phase

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAM = os.path.join(ROOT, "data", "lab_1215", "camera", "tmzones3_194851_375623_%s.png")
RES = os.path.join(ROOT, "data", "lab_1215", "tmzones3_194851_375623", "%02d", "result.json")
pytestmark = pytest.mark.skipif(not os.path.exists(CAM % "base"), reason="12/15 images not here")


@pytest.fixture
def cfg():
    """The detector with the photo pose of that day (config/lab_values.json is not in git)."""
    cfg = Config.load(DEFAULT_PATH)
    with open(RES % 1, encoding="utf-8") as fp:
        cfg._data["robot"]["photo_pose"] = json.load(fp)["photo_pose"]
    cfg._data["vision"]["top"]["calib_file"] = os.path.join(ROOT, "config", "top_calib.json")
    return cfg


class Camera:
    def __init__(self, names):
        self.names = list(names)

    def grab(self, arm):
        name = self.names.pop(0)
        if name is None:
            raise RuntimeError("no image")
        return cv2.imread(CAM % name)


def auto(cfg, names, tmp_path, monkeypatch):
    said, log, opened = [], [], []

    class Watch:
        def __init__(self, message, *a):
            self.message, self.ticks, self.open = message, 0, True
            opened.append(self)

        def tick(self):
            self.ticks += 1

        def close(self):
            self.open = False
    monkeypatch.setattr(attention, "watch", Watch)
    ac = auto_center.AutoCenter(cfg, Camera(names), None, log.append, str(tmp_path),
                                say=said.append)
    ac.attach(NS(phase=Phase.WAITING, start_flowers=False), NS(queue=[]))
    return ac, log, opened


def before(k):
    with open(RES % k, encoding="utf-8") as fp:
        return os.path.basename(json.load(fp)["inputs"][0])[len("tmzones3_194851_375623_"):-4]


@pytest.mark.parametrize("k", [6, 7, 8, 14])
def test_a_tile_on_a_boundary_is_asked_for_once(cfg, tmp_path, monkeypatch, k):
    n = "%02d" % k
    ac, log, opened = auto(cfg, [before(k), n + "a", n + "b", n + "a", n + "b"], tmp_path,
                           monkeypatch)
    assert ac.poll() is None and ac.poll() is None and not opened        # one image: not yet
    assert ac.poll() is None and len(opened) == 1
    assert "請把剛出的牌往自己那家的中間移一點" in opened[0].message
    assert ac.poll() is None and ac.poll() is None
    assert len(opened) == 1 and opened[0].ticks == 2 and opened[0].open  # the clap goes on


def test_the_moved_tile_is_taken_without_enter(cfg, tmp_path, monkeypatch):
    """Case 8 (9m between R and A), then the same tile clearly in R (case 9 of that day)."""
    ac, log, opened = auto(cfg, [before(8), "08a", "08b", "09a", "09b"], tmp_path, monkeypatch)
    out = [ac.poll() for _ in range(5)]
    assert out == [None, None, None, None, "9m R"]
    assert len(opened) == 1 and not opened[0].open


def test_typed_by_hand_ends_the_question_and_is_not_seen_twice(cfg, tmp_path, monkeypatch):
    ac, log, opened = auto(cfg, [before(8), "08a", "08b", "08a", "08b"], tmp_path, monkeypatch)
    lines = [None, None, None, "9m R", None, None]
    poll = ac.poll_with(lambda: lines.pop(0))
    assert [poll() for _ in range(6)] == [None, None, None, "9m R", None, None]
    assert not opened[0].open and len(opened) == 1


def test_accepted_discards_are_unchanged(cfg, tmp_path, monkeypatch):
    """All 16 placements of 12/15: the same tiles and seats as that day."""
    from vision.tm_discard import DiscardDetector, LETTER
    from mahjong.tiles import tile_name
    det = DiscardDetector(cfg)
    det.set_first_baseline(cv2.imread(CAM % "base"))
    got = {}
    for k in range(1, 17):
        i = det.check(cv2.imread(CAM % before(k)), cv2.imread(CAM % ("%02db" % k)))
        got[k] = (tile_name(i["label"]), LETTER[i["seat"]]) if i["accepted"] else None
    assert got == {1: ("7m", "L"), 2: ("3p", "A"), 3: ("5s", "R"), 4: ("C", "L"), 5: ("E", "A"),
                   6: None, 7: None, 8: None, 9: ("9m", "R"), 10: None, 11: ("F", "L"),
                   12: ("7m", "A"), 13: None, 14: None, 15: ("5s", "L"), 16: None}


# ---- 12/16: a discard leaves the table (pong / chow of another seat) ------------------------
def tile_gone(name, centre, half=75):
    """The image with one tile painted out (the dark table beside it)."""
    img = cv2.imread(CAM % name)
    x, y = int(centre[0]), int(centre[1])
    img[y - half:y + half, x - half:x + half] = img[y - half:y + half, x - 3 * half:x - half]
    return img


def test_after_a_pong_the_next_discard_is_still_seen(cfg, tmp_path, monkeypatch):
    """7m L (case 1) is ponged and leaves; 3p A (case 2) is laid at once. Before 12/16: "scene
    moved" until the robot's next action, and 3p A was never reported."""
    ac, log, opened = auto(cfg, ["base", "01a", "01b"], tmp_path, monkeypatch)
    assert [ac.poll() for _ in range(3)][-1] == "7m L"
    c = ac.placed[0]["center"]
    with_3p = [tile_gone("02a", c), tile_gone("02b", c)]
    frames = [with_3p[0], with_3p[1], with_3p[0], with_3p[1]]
    ac.camera.grab = lambda arm: frames.pop(0)
    assert [ac.poll() for _ in range(4)] == [None, "3p A", None, None]   # both images checked again (12/17)
    assert [e["tiles"] for e in log if e["event"] == "tiles_left_the_table"] == [["7m"]]


def test_a_covered_tile_that_comes_back_is_not_a_new_discard(cfg, tmp_path, monkeypatch):
    ac, log, _ = auto(cfg, ["base", "01a", "01b"], tmp_path, monkeypatch)
    for _ in range(3):
        ac.poll()
    gone = tile_gone("01b", ac.placed[0]["center"])
    back = cv2.imread(CAM % "01b")
    frames = [gone, gone, back, back, back]
    ac.camera.grab = lambda arm: frames.pop(0)
    assert [ac.poll() for _ in range(5)] == [None] * 5
    assert [e["tile"] for e in log if e["event"] == "tile_back"] == ["7m"]


def test_lab_case_16_tiles_taken_away(cfg, tmp_path, monkeypatch):
    """12/15 placement 16: "scene moved" twice. Now the still image becomes the baseline."""
    ac, log, _ = auto(cfg, [before(16), "16a", "16b", "16b"], tmp_path, monkeypatch)
    assert [ac.poll() for _ in range(4)] == [None] * 4
    assert [e["event"] for e in log].count("tiles_left_the_table") == 1


@pytest.mark.parametrize("line,stale", [("x", False), ("v 4m 5m", False), ("7m L", True)])
def test_only_a_typed_discard_takes_a_new_baseline(cfg, tmp_path, monkeypatch, line, stale):
    ac, _, _ = auto(cfg, ["base"], tmp_path, monkeypatch)
    ac.poll()
    assert ac.poll_with(lambda: line)() == line
    assert (ac.typed_n is not None) == stale                # decided at the next look


def test_a_second_copy_at_the_same_place_later_is_a_new_discard(cfg, tmp_path, monkeypatch):
    ac, log, _ = auto(cfg, ["base", "01a", "01b"], tmp_path, monkeypatch)
    for _ in range(3):
        ac.poll()
    gone, again = tile_gone("01b", ac.placed[0]["center"]), cv2.imread(CAM % "01b")
    frames = [gone] * 13 + [again] * 2
    ac.camera.grab = lambda arm: frames.pop(0)
    assert [ac.poll() for _ in range(15)][-1] == "7m L"
