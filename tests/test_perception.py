"""Perception on synthetic images: hand row, center area, two-image agreement, 4-copy check.

Templates: the phone-photo stand-ins (vision/templates/proto_phone); real templates come
from the lab images, so these numbers say nothing about lab accuracy.
"""
import json

import pytest

from common.config import Config, ConfigError
from mahjong.tiles import tile_index
from robot import dryrun
from robot.positions import SessionLayoutPositions
from tests import synth
from vision.center_area import CenterAreaReader, load_homography
from vision.hand_row import HandRowReader, hand_tile_reader
from vision.perception import Perception, agree
from vision.tile_reader import TileReader
from vision.zones import CenterZones

with open(dryrun.DEFAULT_CONFIG, encoding="utf-8") as fp:
    BASE = json.load(fp)
CFG = Config(BASE, "example")
SPOTS = [tuple(s) for s in BASE["pick"]["release_spots_xy"]]
LEFT_XY, ACROSS_XY = (560.0, 380.0), (600.0, 250.0)           # inside 上家 / 對家 zones


def hand_reader(cfg=CFG):
    pts = SessionLayoutPositions(data=synth.session()).xy()
    spacing = [((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5 for a, b in zip(pts, pts[1:])]
    return HandRowReader(cfg, synth.ROW_POINTS, synth.WEBCAM_SIZE, spacing,
                         hand_tile_reader(cfg), synth.face_geometry())


def center_reader(cfg=CFG):
    return CenterAreaReader(cfg, CenterZones(cfg), load_homography(cfg.get("vision.calib_file")),
                            TileReader(cfg, "vision.center_camera.templates_dir"))


HAND, CENTER = hand_reader(), center_reader()


# ---- hand row ------------------------------------------------------------------------
def test_hand_row_occupancy_offsets_and_reads():
    row = {p: (5 * p) % 34 for p in range(1, 17)}               # position 17 empty
    res = HAND.read(synth.hand_image(row, {3: 4.0, 7: -3.0}), list(range(1, 18)))
    assert res.standing == list(range(1, 17))
    assert res.offsets[3] == pytest.approx(4.0, abs=0.3)
    assert res.offsets[7] == pytest.approx(-3.0, abs=0.3)
    assert all(abs(res.offsets[p]) <= 0.3 for p in res.standing if p not in (3, 7))
    assert {p: r.label for p, r in res.reads.items()} == row
    assert all(r.accepted for r in res.reads.values()) and 17 not in res.reads


def test_hand_row_reads_the_geometric_face_even_when_paper_spoils_the_blob_box():
    """12/02 problem: white guide paper under the tiles joins them into one ivory blob, so
    the blob box was wrong; the reads now use the face geometry only (12/04)."""
    import cv2
    row = {p: (7 * p + 2) % 34 for p in range(1, 18)}
    img = synth.hand_image(row)
    g = synth.face_geometry()
    bottom = int(g.bottom[0])
    cv2.rectangle(img, (0, bottom), (1919, bottom + 60), (245, 245, 245), -1)   # paper
    res = HAND.read(img, list(range(1, 18)))
    assert {p: r.label for p, r in res.reads.items()} == row


def test_hand_row_reads_need_the_face_geometry_and_the_webcam_reader_values():
    pts = SessionLayoutPositions(data=synth.session()).xy()
    spacing = [((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5 for a, b in zip(pts, pts[1:])]
    with pytest.raises(ConfigError, match="no webcam face geometry"):
        HandRowReader(CFG, synth.ROW_POINTS, synth.WEBCAM_SIZE, spacing, hand_tile_reader(CFG))
    with pytest.raises(ConfigError, match="hand_tile_reader"):          # TM-camera values
        HandRowReader(CFG, synth.ROW_POINTS, synth.WEBCAM_SIZE, spacing,
                      TileReader(CFG, "vision.hand_camera.templates_dir"), synth.face_geometry())
    # 12/05: occupancy uses the face windows too, so even without templates
    with pytest.raises(ConfigError, match="no webcam face geometry"):
        HandRowReader(CFG, synth.ROW_POINTS, synth.WEBCAM_SIZE, spacing)
    HandRowReader(CFG, synth.ROW_POINTS, synth.WEBCAM_SIZE, spacing, None, synth.face_geometry())


def test_templates_cut_with_another_margin_are_refused(tmp_path):
    import shutil
    folder = tmp_path / "t"
    shutil.copytree(synth.ROOT + "/vision/templates/proto_phone", folder)
    (folder / "templates.json").write_text(json.dumps({"face_margin": 0.14,
                                                       "face_size_px": [60, 80]}))
    d = json.loads(json.dumps(BASE))
    d["vision"]["hand_camera"]["templates_dir"] = str(folder)
    with pytest.raises(ConfigError, match="face_margin 0.14"):
        hand_tile_reader(Config(d, "example"))                          # config 0.06
    d["vision"]["hand_camera"]["face_margin"] = 0.14
    hand_tile_reader(Config(d, "example"))


def test_real_config_matches_the_webcam_1203_templates():
    from common.config import DEFAULT_PATH
    from vision.tile_reader import check_cut
    cfg = Config.load(DEFAULT_PATH)
    folder = cfg.get("vision.hand_camera.templates_dir", str)
    check_cut(folder, cfg.get("vision.hand_camera.face_margin", float),
              cfg.get_vector("vision.match.face_size_px", 2), "vision.hand_camera.face_margin")
    from vision.tile_reader import load_templates
    assert sorted(load_templates(folder)) == list(range(34))


def test_real_config_hand_reader_uses_its_own_min_margin():
    """12/05: the webcam's min_margin is set; the TM camera's (vision.match) is still TBD."""
    from common.config import DEFAULT_PATH
    cfg = Config.load(DEFAULT_PATH)
    with pytest.raises(ConfigError, match="min_margin"):
        TileReader(cfg, "vision.hand_camera.templates_dir")       # vision.match one: TBD
    r = hand_tile_reader(cfg)
    assert r.min_margin == pytest.approx(cfg.get("vision.hand_camera.min_margin", float))
    assert 0 < r.min_margin < 0.2


def test_hand_row_only_reads_the_requested_position_and_checks_the_image_size():
    res = HAND.read(synth.hand_image({1: 0, 17: 27}), [17])
    assert res.standing == [1, 17] and list(res.reads) == [17] and res.reads[17].label == 27
    with pytest.raises(ConfigError):
        HAND.read(synth.hand_image({1: 0})[:720, :1280], [])


# ---- center area -----------------------------------------------------------------------
def test_center_counts_new_tiles_rotated_reads_and_free_spots():
    tiles = [(LEFT_XY[0], LEFT_XY[1], tile_index("3s"), 30), (ACROSS_XY[0], ACROSS_XY[1],
                                                               tile_index("C"), 0),
             (SPOTS[0][0], SPOTS[0][1], tile_index("7p"), 45)]
    res = CENTER.read(synth.center_image(tiles), None)
    assert res.counts == {"left": 1, "across": 1, "right": 0, "robot": 1}
    assert res.free_spots == [False, True, True]
    got = sorted((t.seat, t.read.label) for t in res.new_tiles)
    assert got == sorted([("left", tile_index("3s")), ("across", tile_index("C")),
                          ("robot", tile_index("7p"))])
    # against this image as reference, nothing is new; one more tile is
    res2 = CENTER.read(synth.center_image(tiles + [(500, 200, tile_index("E"), 0)]), res.mask)
    assert [(t.seat, t.read.label) for t in res2.new_tiles] == [("across", tile_index("E"))]
    assert res2.counts["across"] == 2


def test_touching_discards_merge_but_are_still_counted():
    x, y = ACROSS_XY
    tiles = [(x, y, 0, 0), (x + 24.7, y, 1, 0)]                  # side by side, touching
    res = CENTER.read(synth.center_image(tiles), None)
    assert res.counts["across"] == 2


# ---- perception: agreement and checks -------------------------------------------------------
class Cams:
    """Image pairs from a list of (hand scene, center tiles); the last one repeats."""

    def __init__(self, frames):
        self.frames, self.k = frames, 0

    def grab(self):
        row, offs, center = self.frames[min(self.k, len(self.frames) - 1)]
        self.k += 1
        return synth.hand_image(row, offs), synth.center_image(center)


def perception(frames, cfg=CFG):
    return Perception(cfg, HAND, CENTER, Cams(frames))


ROW16 = {p: p - 1 for p in range(1, 17)}                          # 1m .. 7p in 1..16


def test_two_agreeing_images_give_one_snapshot_and_commit_the_zone_state():
    per = perception([(ROW16, {}, [])])
    conf = per.confirmed([])
    assert conf.obs is not None and conf.images == 2
    snap = conf.obs.snapshot()
    assert sorted(snap.standing) == list(range(1, 17)) and snap.zones["left"] == (0, None)
    # a discard from 上家, then the draw into 17
    per.cameras = Cams([({**ROW16, 17: 27}, {}, [(LEFT_XY[0], LEFT_XY[1], 30, 10)])])
    conf = per.confirmed([17], known=[1] * 16 + [0] * 18)
    assert conf.obs.zones["left"] == (1, 30) and conf.obs.reads == {17: 27}
    assert per.zone_state["left"] == (1, 30)
    # the tile stays: same count, same newest, nothing new against the reference
    conf = per.confirmed([], known=[1] * 16 + [0] * 18)
    assert conf.obs.zones["left"] == (1, 30) and conf.obs.detail["new_center_tiles"] == []


def test_moving_tiles_never_confirm():
    frames = [(ROW16, {5: 0.0}, []), (ROW16, {5: 3.0}, []), (ROW16, {5: 0.0}, []),
              (ROW16, {5: 3.0}, [])]
    conf = perception(frames).confirmed([])
    assert conf.obs is None and "no two consecutive" in conf.problems[0]


def test_two_new_discards_in_one_zone_are_refused():
    x, y = ACROSS_XY
    conf = perception([(ROW16, {}, [(x, y, 0, 0), (x + 40, y - 40, 1, 0)])]).confirmed([])
    assert conf.obs is None and "one new tile at a time" in conf.problems[0]


def test_a_fifth_copy_is_rejected_as_a_misread():
    known = [0] * 34
    known[27] = 4                                                # all four E already known
    conf = perception([({**ROW16, 17: 27}, {}, [])]).confirmed([17], known=known)
    assert conf.obs is None and "copy 5" in conf.problems[0]


def test_low_margin_read_is_a_problem(monkeypatch):
    d = json.loads(json.dumps(BASE))
    d["vision"]["hand_camera"]["min_margin"] = 0.99              # no hand read passes
    cfg = Config(d, "strict")
    per = Perception(cfg, hand_reader(cfg), CENTER, Cams([({**ROW16, 17: 27}, {}, [])]))
    conf = per.confirmed([17])
    assert conf.obs is None and "below the minimum" in conf.problems[0]


def test_robot_zone_never_blocks():
    """Own discards: an unreadable or face-down tile in the robot zone is no problem."""
    per = perception([(ROW16, {}, [(SPOTS[0][0], SPOTS[0][1], 9, 0),
                                   (SPOTS[2][0], SPOTS[2][1], 10, 0)])])
    conf = per.confirmed([])
    assert conf.obs is not None and conf.obs.zones["robot"][0] == 2
    assert conf.obs.free_spots == [False, True, False]


def test_agree_compares_offsets_with_the_tolerance():
    per = perception([(ROW16, {}, [])])
    a = per.observe([])
    per.cameras = Cams([(ROW16, {4: 0.6}, [])])
    b = per.observe([])
    per.cameras = Cams([(ROW16, {4: 2.0}, [])])
    c = per.observe([])
    assert agree(a, b, 1.0) and not agree(a, c, 1.0)


def test_no_center_camera_offers_only_spot_1_and_counts_no_discards():
    """Minimum (12/04): no TM camera, the discard always goes to spot 1."""
    from vision.perception import NoCenter
    r = NoCenter(3).read(None)
    assert r.free_spots == [True, False, False]
    assert set(r.counts.values()) == {0} and not r.new_tiles and r.mask is None
    with pytest.raises(ConfigError):
        NoCenter(0)
    from common.config import DEFAULT_PATH
    assert Config.load(DEFAULT_PATH).get("vision.center_camera.enabled", bool) is False
