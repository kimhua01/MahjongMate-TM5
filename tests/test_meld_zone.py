"""12/16: other seats' melds at their walls. Real tile faces of 12/15 pasted into the
real 12/15 images; real melds are not tested yet."""
import cv2
import numpy as np
import pytest

from mahjong.tiles import tile_index as ti
from mahjong.tiles import tile_name
from tests.test_auto_center import CAM, auto, before, cfg, pytestmark, tile_gone  # noqa: F401
from vision.meld_zone import is_meld, read_meld
from vision.tm_discard import DiscardDetector

W, H = 103, 137                               # a lying tile in pixels at the photo pose
WALLS = [("A", 700), ("R", 1300), ("L", 1500)]


@pytest.fixture
def det(cfg):
    d = DiscardDetector(cfg)
    d.set_first_baseline(cv2.imread(CAM % "base"))
    return d


def face(det, k):
    """The face of the accepted 12/15 placement k, upright."""
    img = cv2.imread(CAM % ("%02db" % k))
    q = np.float32(det.check(cv2.imread(CAM % before(k)), img)["quad"])
    if np.linalg.norm(q[1] - q[0]) > np.linalg.norm(q[2] - q[1]):
        q = np.roll(q, -1, 0)
    m = cv2.getPerspectiveTransform(q, np.float32([[0, 0], [W, 0], [W, H], [0, H]]))
    return cv2.warpPerspective(img, m, (W, H))


def lay(img, faces, wall, at, gap=0):
    out, m = img.copy(), np.hstack(faces)
    if wall == "A":
        m = cv2.rotate(m, cv2.ROTATE_90_CLOCKWISE)
        x, y = 2171 - gap - m.shape[1], at
    elif wall == "R":
        x, y = at, 1735 - gap - m.shape[0]
    else:
        m = cv2.rotate(m, cv2.ROTATE_180)
        x, y = at, 55 + gap
    out[y:y + m.shape[0], x:x + m.shape[1]] = m
    return out


@pytest.mark.parametrize("wall,at", WALLS)
@pytest.mark.parametrize("gap", [0, 12, 30])
def test_a_meld_at_a_wall_does_not_block_the_next_discard(det, wall, at, gap):
    base, c = cv2.imread(CAM % "base"), face(det, 4)
    assert det.check(base, lay(base, [c] * 3, wall, at, gap))["reason"] == "no new tile"
    i = det.check(base, lay(cv2.imread(CAM % "01b"), [c] * 3, wall, at, gap))
    assert i["accepted"] and tile_name(i["label"]) == "7m" and i["seat"] == "left"


@pytest.mark.parametrize("wall,at", WALLS)
def test_reads_the_two_other_tiles_of_a_pong(det, wall, at):
    base = cv2.imread(CAM % "base")
    for k, t in ((4, "C"), (5, "E"), (1, "7m"), (3, "5s"), (2, "3p")):
        tiles, info = read_meld(base, lay(base, [face(det, k)] * 3, wall, at), det, ti(t))
        assert tiles == [ti(t)] * 2, info


def test_refuses_what_is_not_the_meld_of_that_discard(det):
    base = cv2.imread(CAM % "base")
    c, e = face(det, 4), face(det, 5)
    assert read_meld(base, base, det, ti("C"))[0] is None
    assert read_meld(base, lay(base, [c, c], "A", 700), det, ti("C"))[0] is None
    assert read_meld(base, lay(base, [c, e, c], "A", 700), det, ti("C"))[0] is None
    assert read_meld(base, lay(base, [c] * 3, "A", 700), det, ti("E"))[0] is None
    two = lay(lay(base, [c, c], "A", 700), [c], "R", 1300)         # at two walls
    assert read_meld(base, two, det, ti("C"))[0] is None
    assert is_meld([3, 5, 4]) and not is_meld([7, 8, 9]) and not is_meld([27, 28, 29])


def play(cfg, tmp_path, monkeypatch, flag, typed=None):
    """7m L is seen, leaves the table and lies as a pong at wall A; then 3p A is discarded."""
    cfg._data["vision"]["auto_center"]["meld_zones"] = flag
    ac, log, _ = auto(cfg, ["base", "01a", "01b"], tmp_path, monkeypatch)
    added = []
    ac.game.add_visible = lambda tiles, why: added.append(list(tiles)) or list(tiles)
    for _ in range(3):
        ac.poll()
    if typed:
        assert ac.poll_with(lambda: typed)() == typed
    c, f = ac.placed[0]["center"], [face(ac.detector, 1)] * 3
    frames = [lay(tile_gone("01b", c), f, "A", 1000)] * 4 + [lay(tile_gone("02b", c), f, "A", 1000)] * 2
    ac.camera.grab = lambda arm: frames.pop(0)
    return [ac.poll() for _ in range(6)][-1], added


def test_flag_on_counts_the_meld_once(cfg, tmp_path, monkeypatch):
    assert play(cfg, tmp_path, monkeypatch, True) == ("3p A", [[ti("7m")] * 2])


def test_flag_off_or_x_typed_reads_no_meld(cfg, tmp_path, monkeypatch):
    assert play(cfg, tmp_path, monkeypatch, False) == ("3p A", [])
    assert play(cfg, tmp_path, monkeypatch, True, typed="x") == ("3p A", [])


def test_default_is_off(cfg):
    assert cfg.get("vision.auto_center.meld_zones", bool) is False
