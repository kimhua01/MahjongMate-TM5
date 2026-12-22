"""Camera mode: the gate, the measured row angle, re-locate before every arm action.

pick_test dry runs use the shipped config (layout.source camera) and the real 12/07 top
image; the accuracy file is written to tmp. Nothing moves."""
import copy
import json
import os

import pytest

from common import session_layout as sl
from common.config import DEFAULT_PATH, Config, ConfigError
from robot.actions import Actions
from robot.arm import FakeArm
from robot.positions import FixedPositions, PositionError, choose_positions
from tools import pick_test

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOP = os.path.join(ROOT, "data", "lab_1207", "camera", "top_touch_45.png")
PHOTO = [419.39, 179.79, 682.27, -179.99, 0.0, 135.0]
LAB = json.load(open(os.path.join(ROOT, "data", "lab_1207", "lab_values_203846.json")))

pytestmark = pytest.mark.skipif(not os.path.exists(TOP), reason="12/07 image missing")


@pytest.fixture
def lab(tmp_path, monkeypatch):
    monkeypatch.setattr(sl, "DATA_ROOT", str(tmp_path / "data"))
    d = json.load(open(DEFAULT_PATH, encoding="utf-8"))
    d["vision"]["top"]["calib_file"] = os.path.join(ROOT, "config", "top_calib_1207_single.json")
    d["vision"]["top"]["accuracy_file"] = str(tmp_path / "acc.json")
    cfgp = tmp_path / "cfg.json"
    cfgp.write_text(json.dumps(d))
    lv = copy.deepcopy(LAB)
    lv["values"]["robot.photo_pose"] = PHOTO
    lvp = tmp_path / "lv.json"
    lvp.write_text(json.dumps(lv))
    sess = str(tmp_path / "s.json")
    sl.save(sl.method_b_layout(Config.load(DEFAULT_PATH)), sess, keep_copy=False)
    base = ["--config", str(cfgp), "--lab-values", str(lvp), "--session", sess]
    return tmp_path, base


def test_camera_mode_never_falls_back_to_the_coordinates(lab):
    tmp_path, base = lab
    cfg = Config.load(base[1])
    with pytest.raises(PositionError, match="row_cam.py mode guide"):
        choose_positions(cfg, base[5])


def test_pick_dry_run_stops_before_the_accuracy_test(lab, capsys):
    tmp_path, base = lab
    code = pick_test.main(base + ["--dry-run", "--top-image", TOP, "pick", "--pos", "9",
                                  "--spot", "1"])
    err = capsys.readouterr().err
    assert code == 1 and "accuracy test" in err and "row_cam.py mode guide" in err


def test_pick_and_push_dry_run_with_the_camera_after_the_accuracy_test(lab, capsys):
    tmp_path, base = lab
    (tmp_path / "acc.json").write_text(json.dumps(dict(
        calib_id="1207_single", passed=True, date="2026-12-10", along_max_mm=1.0,
        across_max_mm=1.0, tested_xy=[[395.0, 616.0], [253.0, 477.0], [110.0, 338.0]])))
    for pos in ("9", "1", "17"):
        code = pick_test.main(base + ["--dry-run", "--top-image", TOP, "pick", "--pos", pos,
                                      "--spot", "1"])
        out = capsys.readouterr().out
        assert code == 0, out
        assert "TM camera look (1207_single)" in out and "Line(" in out
    code = pick_test.main(base + ["--dry-run", "--top-image", TOP, "push", "--pos", "9"])
    assert code == 0 and "TM camera look" in capsys.readouterr().out
    # the dry run without an image says what it needs
    assert pick_test.main(base + ["--dry-run", "pick", "--pos", "9", "--spot", "1"]) == 1
    assert "--top-image" in capsys.readouterr().err


class Measured(FixedPositions):
    measured = True


def _row(turn_deg, cfg):
    import math
    a = cfg.get_vector("layout.method_b_tile1_xy", 2)
    b = cfg.get_vector("layout.method_b_tile17_xy", 2)
    c = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2]
    ang = math.atan2(b[1] - a[1], b[0] - a[0]) + math.radians(turn_deg)
    return [[c[0] + (k - 8) * 24.7 * math.cos(ang), c[1] + (k - 8) * 24.7 * math.sin(ang)]
            for k in range(17)]


def test_grip_and_push_turn_with_the_measured_row():
    base = Config.load(DEFAULT_PATH)
    cfg = sl.merged_config(base, sl.method_b_layout(base), dict(LAB["values"],
                                                               **{"robot.photo_pose": PHOTO}))
    act = Actions(FakeArm(cfg, echo=False), cfg, need_push=True, need_nod=False,
                  positions=FixedPositions(_row(0.0, cfg)))
    g0, p0, d0 = act.grip_rz, act.push_rz, act.push_deg
    assert act.row_turn_deg == 0.0
    act.set_positions(Measured(_row(5.0, cfg), "camera"))
    assert act.row_turn_deg == pytest.approx(5.0, abs=1e-6)
    assert act.grip_rz == pytest.approx(g0 + 5.0) and act.push_rz == pytest.approx(p0 + 5.0)
    assert act.push_deg == pytest.approx(d0 + 5.0)
    # a coordinates row (not measured) never turns the grip
    act.set_positions(FixedPositions(_row(5.0, cfg)))
    assert act.row_turn_deg == 0.0 and act.grip_rz == pytest.approx(g0)
    # more than 10 deg: refused, nothing changed
    before = (act.row_xy, act.grip_rz, act.push_deg)
    with pytest.raises(ConfigError, match="turned"):
        act.set_positions(Measured(_row(12.0, cfg), "camera"))
    assert (act.row_xy, act.grip_rz, act.push_deg) == before


def test_the_loop_relocates_before_every_arm_action(tmp_path):
    from tests.test_main_loop import DEALER, make
    loop, scene, arm = make(tmp_path, DEALER)
    calls = []
    loop.relocate = lambda expected, ignore: calls.append(list(expected)) or "camera look %d" % len(calls)
    loop.step()
    assert calls and calls[0] == list(range(1, 18))       # DEALER: 17 tiles before the discard
    lines = [json.loads(l) for l in open(loop.log.path, encoding="utf-8")]
    acts = [e for e in lines if e.get("event") == "action"]
    assert acts and acts[0]["positions_why"] == "camera look 1"


# ---- a neighbour moved during the pick ------------------------------------------------------
def test_neighbour_scores_on_the_1207_webcam_images():
    import cv2
    from vision import neighbour_check as nc
    from vision import webcam_find as wf
    web = os.path.join(ROOT, "data", "lab_1207", "webcam")
    a, b, g = (cv2.imread(os.path.join(web, n + ".png")) for n in ("touch_1", "touch_2",
                                                                   "touch_gap"))
    pts, _ = wf.find_faces(a)
    same = nc.neighbour_scores(a, b, pts, range(1, 18))
    assert min(same.values()) > 0.97                               # 12/08: 0.997..0.999
    gap = nc.neighbour_scores(a, g, pts, range(1, 18))
    assert gap[6] < 0.5 and gap[12] < 0.5                          # the changed slots
    assert nc.moved_neighbours(a, g, pts, picked=7, standing=range(1, 18), min_ncc=0.9) == [6]
    assert nc.moved_neighbours(a, b, pts, picked=7, standing=range(1, 18), min_ncc=0.9) == []


def test_the_loop_stops_and_asks_when_a_neighbour_moved(tmp_path):
    from tests import synth
    from tests.test_main_loop import DEALER, make
    loop, scene, arm = make(tmp_path, DEALER)
    asked = []
    loop.ask = lambda q="": asked.append(q) or ""
    loop.neighbour_check = dict(points=synth.ROW_POINTS, min_ncc=0.9, search_px=6)
    loop.step()
    p = loop.game.last_discard
    assert loop.after_pick is not None and loop.after_pick["pos"] == p
    scene.row.pop(p)
    nb = p - 1 if p > 1 else p + 1
    scene.offsets[nb] = 6.0                          # the neighbour was dragged 6 mm
    n_set_io = arm.log.count("set_io(1.0)")
    status = loop.step()
    assert status.startswith("CHECK (nothing moved): box %d next to the picked box %d" % (nb, p))
    assert asked and "Stand box %d straight" % nb in asked[0]
    assert arm.log.count("set_io(1.0)") == n_set_io                # nothing else moved
    lines = [json.loads(l) for l in open(loop.log.path, encoding="utf-8")]
    assert any(e.get("event") == "neighbour_moved" for e in lines)
    # put back: the next step goes on normally (no second neighbour check)
    scene.offsets.pop(nb)
    loop.step()
    assert loop.after_pick is None and not loop.status.startswith("CHECK (nothing moved): box")


# ---- 12/09: fixed scale after the accuracy test, in RowCamera.look -------------------------
def _row_camera(tmp_path, base, frames, acc_passed: bool):
    import cv2  # noqa: F401
    from app import row_camera as rcm
    from vision.center_camera import FileFrames
    if acc_passed:
        (tmp_path / "acc.json").write_text(json.dumps(dict(
            calib_id="1207_single", passed=True, date="2026-12-10", along_max_mm=1.0,
            across_max_mm=1.0, tested_xy=[[395.0, 616.0], [253.0, 477.0], [110.0, 338.0]])))
    cfg = sl.merged_config(Config.load(base[1]), None, sl.load_lab_values(base[3]))
    said, asked, log = [], [], []
    rc = rcm.RowCamera(cfg, FakeArm(cfg, echo=False), FileFrames(frames, "top"),
                       log=log.append, say=said.append, folder=str(tmp_path / "cam"),
                       ask=lambda q: asked.append(q) or "")
    return rc, said, asked, log


@pytest.fixture(scope="module")
def loose_image():
    import cv2
    from tests import cloth_synth as cs
    from vision import row_locate as rl
    cfg = Config.load(DEFAULT_PATH)
    lim = dict(cfg.get("vision.top.free", dict))
    cal = rl.Calib.from_json(json.load(open(os.path.join(ROOT, "config",
                                                          "top_calib_1207_single.json"))))
    img = cv2.imread(TOP)
    raw = rl.locate_row(img, cal, 24.7, 19.3, 32.8, lim)
    return img, cs.loose_row(img, cal, raw.centres_st, raw.info["dir_st"], 0.5)


def test_look_after_the_test_says_push_together_then_uses_the_tight_row(lab, loose_image):
    tmp_path, base = lab
    img, loose = loose_image
    rc, said, asked, log = _row_camera(tmp_path, base, [loose, img], acc_passed=True)
    assert rc.scale_fixed
    res = rc.look()
    assert any(s.startswith("請把牌推緊") for s in said) and len(asked) == 1
    assert res.scale_factor == 1.0                              # tight row: no correction
    assert not any(e.get("event") == "camera_scale_change" for e in log)
    looks = [e for e in log if e.get("event") == "look"]
    assert looks[0]["loose"] and looks[0]["scale_mode"] == "fixed" and not looks[1]["problems"]


def test_look_after_the_test_corrects_only_when_still_off_after_pushing(lab, loose_image):
    tmp_path, base = lab
    _, loose = loose_image
    rc, said, asked, log = _row_camera(tmp_path, base, [loose, loose], acc_passed=True)
    res = rc.look()
    assert len(asked) == 1 and res.scale_factor < 0.98           # corrected on look 2
    ev = [e for e in log if e.get("event") == "camera_scale_change"]
    assert len(ev) == 1 and ev[0]["raw_error_pct"] > 2.0
    assert any("camera change" in s for s in said)


def test_look_before_the_test_keeps_the_per_look_correction(lab, loose_image):
    tmp_path, base = lab
    _, loose = loose_image
    rc, said, asked, log = _row_camera(tmp_path, base, [loose], acc_passed=False)
    assert not rc.scale_fixed
    res = rc.look()                                              # today's behaviour
    assert asked == [] and not any("請把牌推緊" in s for s in said)
    assert res.scale_factor < 0.98


def test_the_game_keeps_the_undrawn_image_of_every_look(lab, loose_image):
    """12/11: block 4 of 12/14 replaces the flat-tile test; its images are analysed."""
    import cv2
    tmp_path, base = lab
    img, _ = loose_image
    rc, _, _, log = _row_camera(tmp_path, base, [img, img], acc_passed=True)
    rc.look()
    assert not (tmp_path / "cam").exists()                       # tools: good looks not kept
    rc.save_raw = True
    rc.look()
    (path,) = list((tmp_path / "cam").glob("game_top_*.jpg"))
    assert log[-1]["raw_image"] == str(path)
    assert cv2.imread(str(path)).shape == img.shape


def test_push_together_q_stops_before_any_motion(lab, loose_image):
    from app import row_camera as rcm
    tmp_path, base = lab
    img, loose = loose_image
    rc, said, asked, log = _row_camera(tmp_path, base, [loose, img], acc_passed=True)
    rc.ask = lambda q: "q"
    with pytest.raises(rcm.CameraStop, match="請把牌推緊"):
        rc.look()


# ---- webcam faces found again when the row is full (12/09) ---------------------------------
def _hand(cfg, img, shift_px=0.0):
    import numpy as np
    from vision import face_geometry as fg
    from vision import webcam_find as wf
    from vision.hand_row import HandRowReader
    pts, _ = wf.find_faces(img)
    pts = [[u + shift_px, v] for u, v in pts]
    geo = fg.build([img], pts, cfg.get("tiles.width_mm", float), cfg.get("layout.pitch_mm", float))
    return HandRowReader(cfg, pts, (img.shape[1], img.shape[0]), [24.7] * 16, None, geo)


class _Perc:
    def __init__(self, hand):
        self.hand = hand


def test_refind_updates_the_17_points_and_keeps_them_on_failure():
    import cv2
    import numpy as np
    from app.main import webcam_refinder
    web = os.path.join(ROOT, "data", "lab_1207", "webcam")
    a, gap = (cv2.imread(os.path.join(web, n + ".png")) for n in ("touch_1", "touch_gap"))
    cfg = Config.load(DEFAULT_PATH)
    perc = _Perc(_hand(cfg, a, shift_px=4.0))                     # old points 4 px off
    rows = FixedPositions([[k * 24.7, 0.0] for k in range(17)])
    refind = webcam_refinder(cfg, perc, rows)
    old = perc.hand
    info = refind(a)
    assert info["ok"] and perc.hand is not old
    assert info["max_shift_px"] == pytest.approx(4.0, abs=0.01)
    new = perc.hand
    # a row with a gap: not found -> the old points stay
    info = refind(gap)
    assert not info["ok"] and perc.hand is new
    # a face that would jump more than half a tile: not trusted
    perc.hand = _hand(cfg, a, shift_px=60.0)
    far = perc.hand
    info = refind(a)
    assert not info["ok"] and "half a tile" in info["why"] and perc.hand is far
    assert np.allclose(far.pts[:, 0] - 60.0, np.asarray(new.pts)[:, 0])


def test_the_loop_refinds_when_the_row_becomes_full(tmp_path):
    from tests.test_main_loop import DEALER, make
    loop, scene, arm = make(tmp_path, DEALER)
    calls = []
    loop.refind = lambda img: calls.append(img) or dict(ok=True, points_px=[[0, 0]] * 17,
                                                         max_shift_px=0.5)
    loop.step()                                     # 17 standing: re-find once, then discard
    assert len(calls) == 1
    p = loop.game.last_discard
    scene.row.pop(p)
    loop.step()                                     # 16 standing: not again
    assert len(calls) == 1
    lines = [json.loads(l) for l in open(loop.log.path, encoding="utf-8")]
    assert [e["event"] for e in lines if e.get("event", "").startswith("webcam_refind")] == \
        ["webcam_refind"]


def test_the_loop_keeps_the_old_points_when_refind_fails(tmp_path):
    from tests.test_main_loop import DEALER, make
    loop, scene, arm = make(tmp_path, DEALER)
    loop.neighbour_check = dict(points=[[1, 1]] * 17, min_ncc=0.9, search_px=6)
    loop.refind = lambda img: dict(ok=False, why="the 17 faces were not found")
    loop.step()
    assert loop.neighbour_check["points"] == [[1, 1]] * 17
    lines = [json.loads(l) for l in open(loop.log.path, encoding="utf-8")]
    bad = [e for e in lines if e.get("event") == "webcam_refind_failed"]
    assert len(bad) == 1 and bad[0]["kept"] == "old points"
    assert loop.game.last_discard is not None                       # the game went on


def test_look_after_the_test_short_pitch_is_a_camera_change_without_asking(lab):
    """12/09: a short pitch (> 1 % below 24.7) is never 請把牌推緊: corrected on the
    first look and logged as a camera change."""
    import cv2
    from tests import cloth_synth as cs
    tmp_path, base = lab
    rc, said, asked, log = _row_camera(tmp_path, base, [cs.scaled(cv2.imread(TOP), 0.98)],
                                       acc_passed=True)
    res = rc.look()
    assert asked == [] and not any("請把牌推緊" in s for s in said)
    assert res.scale_factor > 1.0
    ev = [e for e in log if e.get("event") == "camera_scale_change"]
    assert len(ev) == 1 and ev[0]["raw_error_pct"] < -1.0
    assert any("short (gaps cannot make it shorter)" in s for s in said)
