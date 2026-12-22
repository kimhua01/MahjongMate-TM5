"""12/16: the flower templates in use never turn a standing normal tile into a flower.
Every webcam image of 12/14 and 12/15 is read with and without the 8 flower templates. The images
are only on the laptop; RUN_FLOWER_REGRESSION=1 reads all 169 (about 3 min), else every 8th."""
import collections
import copy
import glob
import json
import os
import re

import cv2
import pytest

from common.config import DEFAULT_PATH, Config
from mahjong.tiles import FLOWER_BASE
from vision.face_geometry import FaceGeometry
from vision.hand_row import HandRowReader, hand_tile_reader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LAB = os.path.join(ROOT, "data", "lab_%s")
pytestmark = pytest.mark.skipif(not os.path.isdir(os.path.join(LAB % "1214", "webcam")),
                                reason="lab images not here")


@pytest.fixture(scope="module")
def readers():
    d = copy.deepcopy(Config.load(DEFAULT_PATH)._data)
    d["game"]["flowers_enabled"] = False
    old = hand_tile_reader(Config(d, "34"))
    d = copy.deepcopy(d)
    d["game"]["flowers_enabled"] = True
    cfg = Config(d, "42")
    return cfg, old, hand_tile_reader(cfg)


def session(day, hms):
    """The webcam points in use at that time."""
    out = None
    for f in sorted(glob.glob(os.path.join(LAB % day, "session_layout_*.json"))):
        with open(f, encoding="utf-8") as fp:
            w = json.load(fp).get("webcam") or {}
        if re.search(r"_(\d{6})", f).group(1) <= hms and "face_geometry" in w:
            out = w
    return out


def images():
    for day in ("1214", "1215"):
        for f in sorted(glob.glob(os.path.join(LAB % day, "webcam", "*.*"))):
            b = os.path.basename(f)
            if ("setup_" in b and "raw" not in b) or b.startswith("flowers"):
                continue
            w = session(day, re.search(r"_(\d{6})", b).group(1))
            img = cv2.imread(f)
            if w and [img.shape[1], img.shape[0]] == list(w["size_px"]):
                yield b, img, w


def test_no_normal_tile_becomes_a_flower(readers):
    cfg, old, new = readers
    n = collections.Counter()
    every = 1 if os.environ.get("RUN_FLOWER_REGRESSION") else 8
    for k, (name, img, w) in enumerate(images()):
        if k % every:
            continue
        geo = FaceGeometry.from_dict(w["face_geometry"])
        row = HandRowReader(cfg, w["points_px"], w["size_px"], [24.7] * 16, new, geo).read(
            img, range(1, 18))
        n["images"] += 1
        for p, r in row.reads.items():
            o = old.read_quad(img, geo.quad(p - 1))
            n["reads"] += 1
            n["standing"] += row.rim[p] >= 0.12
            assert r.label < FLOWER_BASE, (name, p, r)
            assert r.label == o.label, (name, p, r, o)
    print(dict(n))
    assert n["reads"] > 100


def test_all_eight_flowers_are_read_both_ways(readers):
    _, _, new = readers
    w = session("1214", "214800")
    geo = FaceGeometry.from_dict(w["face_geometry"])
    for name in ("flowers_up", "flowers_180"):
        img = cv2.imread(os.path.join(LAB % "1214", "webcam", name + ".png"))
        reads = [new.read_quad(img, geo.quad(k)) for k in range(17)]
        assert [r.label for r in reads[:8]] == [FLOWER_BASE + k for k in range(8)]
        assert all(r.accepted and r.score > 0.9 for r in reads[:8])
        assert all(r.label < FLOWER_BASE for r in reads[8:])


def test_a_flat_tile_in_the_flower_slot_is_not_the_replacement(readers):
    """12/16: the flat flower still lies behind its slot. Real image of 12/15 10:50: a
    flat tile behind the empty slot 14. Without the rim rule and the score floor the box counts
    as a tile and is read as 5f; with them slot 14 is empty and the robot waits. A tile that
    stands there (slot 15, same image) counts."""
    from mahjong.game import GameState, Phase, Snapshot
    from mahjong.tiles import tile_index as ti, tile_name
    from vision.perception import row_filter
    cfg, _, new = readers
    name = "check_game_105028_65_1.jpg"
    w = session("1215", "105028")
    img = cv2.imread(os.path.join(LAB % "1215", "webcam", name))
    reader = HandRowReader(cfg, w["points_px"], w["size_px"], [24.7] * 16, new,
                           FaceGeometry.from_dict(w["face_geometry"]))
    floor, new.flower_min_score = new.flower_min_score, 0.0
    old = reader.read(img, [14]).reads[14]
    new.flower_min_score = floor
    assert tile_name(old.label) == "5f" and old.accepted            # what would have happened
    raw = reader.read(img, [14, 15])
    assert raw.reads[14].label < FLOWER_BASE and raw.rim[14] < 0.05 and raw.rim[15] >= 0.2

    row = [ti(t) for t in "1m 1m 5m 6m 2p 3p 4p 3s 3s 4s 5s 5s N 5f C C".split()] + [None]
    g = GameState(row, 3.0, claims=True, flowers=True)
    g.update(Snapshot(standing=list(range(1, 17)), reads={}, zones={}), 0.0)
    assert g.phase == Phase.FLOWER and sorted(g.flower["slots"]) == [14]
    res = raw
    res.standing = sorted(set(range(1, 17)))                        # box 14 looks filled
    seen, dropped = row_filter(res, (), g.occupied(), cfg.get(
        "vision.hand_camera.occ_new_min_rim", float))
    assert dropped == {"seen_through": [14]}
    assert g.update(Snapshot(standing=seen.standing, reads={}, zones={}), 1.0) == []
    assert g.phase == Phase.FLOWER and g.flower["slots"]             # still waiting
