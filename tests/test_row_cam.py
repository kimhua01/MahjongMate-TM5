"""tools/row_cam.py dry runs on the 12/07 images: nothing moves, files go
to a temporary data folder. top_touch_135 stands in for a photo-pose image (no 12/07 image
of the center area exists); only the outline drawing is tested with it."""
import json
import math
import os

import pytest

from common import session_layout as sl
from tools import row_cam

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAM = os.path.join(ROOT, "data", "lab_1207", "camera")
WEB = os.path.join(ROOT, "data", "lab_1207", "webcam")
PHOTO = [419.39, 179.79, 682.27, -179.99, 0.0, 135.0]

pytestmark = pytest.mark.skipif(not os.path.exists(os.path.join(CAM, "top_touch_45.png")),
                                reason="12/07 images missing")


@pytest.fixture
def lab(tmp_path, monkeypatch, before_accuracy_test):
    monkeypatch.setattr(sl, "DATA_ROOT", str(tmp_path / "data"))
    lv = tmp_path / "lab_values.json"
    lv.write_text(json.dumps({"values": {"robot.photo_pose": PHOTO}, "history": []}))
    sess = tmp_path / "session_layout.json"
    base = ["--dry-run", "--lab-values", str(lv), "--session", str(sess)]
    return tmp_path, base, sess


def _records(tmp_path, name):
    folder = os.path.join(str(tmp_path), "data")
    out = []
    for d, _, fs in os.walk(folder):
        out += [os.path.join(d, f) for f in fs if f.startswith("row_cam_" + name)]
    return [json.load(open(p)) for p in sorted(out)]


def test_setup_check_passes_on_the_1207_images(lab, capsys):
    tmp_path, base, sess = lab
    code = row_cam.main(base + ["--top-image", os.path.join(CAM, "top_touch_45.png"),
                                "--center-image", os.path.join(CAM, "top_touch_135.png"),
                                "--webcam-image", os.path.join(WEB, "touch_1.png"), "setup"])
    out = capsys.readouterr().out
    assert code == 0, out
    assert "SETUP CHECK: PASS" in out
    rec = _records(tmp_path, "setup")[-1]
    assert rec["result"] == "PASS" and rec["top"]["standing"] == list(range(1, 18))
    for k in ("top_image", "center_image", "webcam_image"):
        assert os.path.exists(rec[k])
    assert not sess.exists()                    # dry run: the session file is not written


def test_setup_check_fails_with_the_reason_and_the_switch_command(lab, capsys):
    tmp_path, base, _ = lab
    code = row_cam.main(base + ["--top-image", os.path.join(CAM, "top_touch_45.png"),
                                "--center-image", os.path.join(CAM, "top_touch_135.png"),
                                "--webcam-image", os.path.join(WEB, "touch_gap.png"), "setup"])
    out = capsys.readouterr().out
    assert code == 1 and "SETUP CHECK: FAIL" in out
    assert "webcam" in out and row_cam.rcm.SWITCH_TO_GUIDE in out


def test_place_says_ok_for_the_1207_row(lab, capsys):
    tmp_path, base, _ = lab
    code = row_cam.main(base + ["--top-image", os.path.join(CAM, "top_touch_45.png"),
                                "--webcam-image", os.path.join(WEB, "touch_1.png"), "place"])
    out = capsys.readouterr().out
    assert code == 0, out
    assert "OK: the row is placed" in out


def test_accuracy_dry_run_pass_and_fail(lab, capsys, monkeypatch):
    tmp_path, base, _ = lab
    top = ["--top-image", os.path.join(CAM, "top_touch_45.png")]
    # the jog finds every tile 1.5 mm off in X: the offset fit removes it -> PASS
    code = row_cam.main(base + top + ["--jog-offset", "1.5", "0", "accuracy"])
    out = capsys.readouterr().out
    assert code == 0, out
    assert "ACCURACY TEST: PASS" in out and "dry run: calibration" in out
    rec = _records(tmp_path, "accuracy")[-1]
    assert rec["result"]["passed"] and rec["result"]["along_max_mm"] < 0.5
    assert len(rec["result"]["tested_xy"]) == 5
    # the scripts: every descent is a Line to the hover Z, never below it
    # (FakeArm prints them; checked via the record's events instead)
    pts = [e for e in rec["events"] if e.get("event") == "accuracy_point"]
    assert [p["tile"] for p in pts] == [9, 1, 17, 5, 13]
    # 12/11: the along-row error before the correction, also at tiles 1 and 17: the jog
    # moved X by +1.5, the row runs toward -X (about -135.7 deg) -> about -1.07 mm along
    assert "along-row error before the correction" in out and "tile 17 -1.0" in out
    err = rec["along_row_error_mm"]
    assert sorted(err, key=int) == ["1", "5", "9", "13", "17"]
    assert all(e == pytest.approx(-1.07, abs=0.06) for e in err.values())


def test_accuracy_fails_when_the_test_tiles_disagree(lab, capsys, monkeypatch):
    tmp_path, base, _ = lab
    calls = {"n": 0}

    def jog(args, tile, x, y):
        calls["n"] += 1
        return (x + (8.0 if tile in (5, 13, 3, 15) else 0.0), y, 145.0)
    monkeypatch.setattr(row_cam, "_dry_jog", jog)
    code = row_cam.main(base + ["--top-image", os.path.join(CAM, "top_touch_45.png"),
                                "accuracy"])
    out = capsys.readouterr().out
    assert code == 1
    assert "refit with all 5 tiles" in out and "ACCURACY TEST: FAIL" in out
    assert row_cam.rcm.SWITCH_TO_GUIDE in out
    assert calls["n"] == 7                              # 9 1 17 5 13, then 3 15


def test_status_and_mode_switch(lab, capsys):
    tmp_path, base, _ = lab
    lv = base[2]
    assert row_cam.main(base + ["status"]) == 0
    out = capsys.readouterr().out
    assert "1207_single" in out and "NOT YET" in out
    assert row_cam.main(base + ["mode", "guide"]) == 0
    assert json.load(open(lv))["values"]["layout.source"] == "coordinates"
    assert _records(tmp_path, "mode")[-1]["which"] == "guide"
    assert row_cam.main(base + ["mode", "camera"]) == 0
    assert json.load(open(lv))["values"]["layout.source"] == "camera"


def test_accuracy_with_the_ruler_offset_when_jogging_is_blocked(lab, capsys):
    """12/09: `accuracy --offset`: the arm stays above each tile, the teammates
    type ALONG ACROSS from a ruler. Dry run: the 'ruler' reads the --jog-offset vector."""
    tmp_path, base, _ = lab
    code = row_cam.main(base + ["--top-image", os.path.join(CAM, "top_touch_45.png"),
                                "--jog-offset", "1.5", "0", "accuracy", "--offset"])
    out = capsys.readouterr().out
    assert code == 0, out
    assert "Do NOT jog" in out and "ACCURACY TEST: PASS" in out
    rec = _records(tmp_path, "accuracy")[-1]
    assert rec["method"] == "ruler offset" and rec["result"]["along_max_mm"] < 0.5
    pts = [e for e in rec["events"] if e.get("event") == "accuracy_point"]
    assert [p["tile"] for p in pts] == [9, 1, 17, 5, 13]
    for p in pts:                                  # ruler vector = the 1.5 mm X offset
        a, c = p["ruler_along_across"]
        assert abs(math.hypot(a, c) - 1.5) < 1e-6
        assert math.dist(p["jog_xyz"][:2], p["camera_xy"]) == pytest.approx(1.5, abs=1e-6)


def test_accuracy_calibration_keeps_the_scale_of_the_look(lab, capsys):
    """The stored calibration includes the look's scale (x0.9929 on 12/07); with it the
    fixed-scale locate needs no correction and gives the tested positions."""
    import cv2
    import numpy as np
    from common.config import DEFAULT_PATH, Config
    from vision import row_locate as rl
    tmp_path, base, _ = lab
    top = os.path.join(CAM, "top_touch_45.png")
    assert row_cam.main(base + ["--top-image", top, "--jog-offset", "1.0", "-0.5",
                                "accuracy"]) == 0
    capsys.readouterr()
    rec = _records(tmp_path, "accuracy")[-1]
    new = rl.Calib.from_json(rec["new_calib"])
    lim = dict(Config.load(DEFAULT_PATH).get("vision.top.free", dict))
    res, cal2 = rl.locate_with_scale(cv2.imread(top), new, 24.7, 19.3, 32.8, lim, fixed=True)
    assert cal2 is new and abs(res.info["scale_error_pct"]) < 0.1 and res.problems == []
    want = np.asarray(rec["look"]["centres_xy"]) + [1.0, -0.5]
    assert np.abs(np.asarray(res.centres_xy) - want).max() < 0.3


@pytest.fixture
def placed():
    """The located 12/07 row (top_touch_45), its calibration and helpers to move it."""
    import cv2
    import numpy as np
    from common.config import DEFAULT_PATH, Config
    from vision import row_locate as rl
    cfg = Config.load(DEFAULT_PATH)
    lim = dict(cfg.get("vision.top.free", dict))
    with open(os.path.join(ROOT, "config", "top_calib_1207_single.json")) as fp:
        cal = rl.Calib.from_json(json.load(fp))
    img = cv2.imread(os.path.join(CAM, "top_touch_45.png"))
    res, cal = rl.locate_with_scale(img, cal, 24.7, 19.3, 32.8, lim)
    xy = np.asarray(res.centres_xy)
    u = (xy[16] - xy[0]) / np.linalg.norm(xy[16] - xy[0])         # toward tile 17 = the base
    nf = np.array([u[1], -u[0]])                                   # toward the webcam
    return cfg, lim, cal, img.shape, res, xy, u, nf


def _at(res, xy):
    import copy
    out = copy.deepcopy(res)
    out.centres_xy = [tuple(p) for p in xy]
    v = xy[-1] - xy[0]
    out.row_deg = math.degrees(math.atan2(v[1], v[0]))
    return out


def _turned(xy, deg):
    import numpy as np
    a = math.radians(deg)
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    return xy[8] + (xy - xy[8]) @ R.T


def test_placement_one_rule_before_and_after_the_accuracy_test(placed):
    """12/09 15:52: the same rule before and after the test (50 mm from the reference
    row, 10 deg, reach, TM view, 17 found); the 12/07 row is OK, 30 / 40 mm or 7 deg off
    too. Toward the base only ~18 mm: tile 17 (358 mm) is near robot.row_reach_mm 340."""
    from app import row_camera as rcm
    cfg, lim, cal, shape, res, xy, u, nf = placed
    tested = [list(p) for p in xy[[0, 4, 8, 12, 16]]]
    for t in (None, tested):
        assert rcm.placement_advice(res, cfg, lim, t, cal, shape)[0]
        for moved in (xy - 30.0 * u, xy - 38.0 * nf, xy + 15.0 * u, _turned(xy, 7.0)):
            ok, lines, det = rcm.placement_advice(_at(res, moved), cfg, lim, t, cal, shape)
            assert ok and lines == [], (lines, det)
        ok, lines, det = rcm.placement_advice(_at(res, xy + 30.0 * u), cfg, lim, t, cal, shape)
        assert not ok and det["fails"] == ["reach"], det


def test_placement_moves_are_in_tile_widths_without_mm(placed):
    from app import row_camera as rcm
    cfg, lim, cal, shape, res, xy, u, nf = placed
    ok, lines, det = rcm.placement_advice(_at(res, xy + 60.0 * u), cfg, lim, None, cal, shape)
    assert not ok and "離參考位置太遠" in lines[0]
    assert lines[1] == "整排往遠離機器人底座的方向（第 1 張那一端）移大約 2.5 張牌寬"
    assert det["slot9_along_mm"] > 55 and det["moves"][0]["mm"] < 0     # mm only in the log
    ok, lines, det = rcm.placement_advice(_at(res, xy + 60.0 * nf), cfg, lim, None, cal, shape)
    assert not ok and lines[1:] == ["整排往遠離 webcam 的方向移大約 2.5 張牌寬"], lines
    ok, lines, det = rcm.placement_advice(_at(res, xy - 26.0 * nf - 55.0 * u), cfg, lim, None,
                                          cal, shape)
    assert not ok and set(lines[1:]) == {"整排往機器人底座方向（第 17 張那一端）移大約 2 張牌寬",
                                         "整排往 webcam 方向移大約 1 張牌寬"}, lines
    ok, lines, det = rcm.placement_advice(_at(res, _turned(xy, 12.0)), cfg, lim, None, cal, shape)
    assert not ok and "整排轉得太斜" in lines[0] and len(lines) == 2, lines
    assert lines[1].startswith("第 1 張那一端往") and lines[1].endswith("移大約 1.5 張牌寬，第 9 張不動")
    for ln in lines:
        assert "mm" not in ln


def test_placement_turn_direction_and_the_advice_leads_to_ok(placed):
    """Doing exactly what is printed (rounded to half tiles) gives OK, over a grid of
    displacements up to 4 tiles along, 3 across and 20 deg (no eye error)."""
    import itertools
    import numpy as np
    from app import row_camera as rcm
    cfg, lim, cal, shape, res, xy, u, nf = placed
    p = 24.7
    n_bad = n_ok_after = 0
    for al, ac, deg in itertools.product((-100, -60, -20, 0, 20, 60, 100), (-75, -40, 0, 40, 75),
                                         (-20, -12, 0, 12, 20)):
        moved = _turned(xy, deg) + al * u + ac * nf
        ok, lines, det = rcm.placement_advice(_at(res, moved), cfg, lim, None, cal, shape)
        if ok:
            continue
        n_bad += 1
        mv = {m["part"]: m["mm"] for m in det["moves"]}
        for ln in lines[1:]:
            assert "張牌寬" in ln and "mm" not in ln
        if "turn" in mv:                     # the tile-1 end moves across, tile 9 fixed
            if mv["turn"] > 0:
                assert "第 1 張那一端往 webcam 方向" in lines[1]
            else:
                assert "第 1 張那一端往遠離 webcam 的方向" in lines[1]
        after = rcm._moved(moved, u, nf, mv.get("turn", 0.0), mv.get("along", 0.0),
                           mv.get("across", 0.0))
        n_ok_after += rcm.placement_advice(_at(res, after), cfg, lim, None, cal, shape)[0]
    assert n_bad > 50 and n_ok_after == n_bad


def test_placement_tile_out_of_the_tm_view(placed):
    import numpy as np
    from app import row_camera as rcm
    cfg, lim, cal, shape, res, xy, u, nf = placed
    tw, tt, th = 24.7, 19.3, 32.8
    assert rcm.slots_out_of_view(xy, cal, shape, tw, tt, th, 20) == []
    far = xy - 130.0 * u                                  # 5.3 tiles away from the base
    assert rcm.slots_out_of_view(far, cal, shape, tw, tt, th, 20)[:2] == [1, 2]
    # the camera finds tiles 4..17 only and numbers them 1..14 (slots 15-17 extrapolated):
    # the advice numbers them from the image border and says: toward the base
    step = xy[1] - xy[0]
    seen = far[3:]
    fake = _at(res, np.vstack([seen, seen[-1] + step * np.arange(1, 4)[:, None]]))
    fake.occupied = [True] * 14 + [False] * 3
    ok, lines, det = rcm.placement_advice(fake, cfg, lim, None, cal, shape)
    assert not ok and det["renumbered_by"] == 3 and "TM 相機只找到 14 張牌" in lines[0]
    assert "有牌在 TM 相機畫面外面" in lines[0]
    assert "整排往機器人底座方向（第 17 張那一端）移大約 5 張牌寬" in lines, lines


def test_accuracy_switches_to_the_ruler_at_the_jog_prompt(lab, capsys, monkeypatch):
    """TMflow refuses the jog while the program waits -> type r at the X Y Z prompt: the
    ruler from that tile on, no restart (the arm never has to leave Z 145 without us).
    q: the arm rises to safe Z first, then the program stops."""
    tmp_path, base, _ = lab
    seq = iter(["r"])
    monkeypatch.setattr(row_cam, "_dry_jog", lambda a, t, x, y: next(seq, (x + 1.5, y, 145.0)))
    code = row_cam.main(base + ["--top-image", os.path.join(CAM, "top_touch_45.png"),
                                "--jog-offset", "1.5", "0", "accuracy"])
    out = capsys.readouterr().out
    assert code == 0, out
    assert "Ruler method from now on (tile 9" in out and "ACCURACY TEST: PASS" in out
    rec = _records(tmp_path, "accuracy")[-1]
    assert rec["method"] == "jog, then ruler offset from tile 9"
    pts = [e for e in rec["events"] if e.get("event") == "accuracy_point"]
    assert all("ruler_along_across" in p for p in pts)
    # q: stops, arm up first
    monkeypatch.setattr(row_cam, "_dry_jog", lambda a, t, x, y: "q")
    code = row_cam.main(base + ["--top-image", os.path.join(CAM, "top_touch_45.png"),
                                "accuracy"])
    out = capsys.readouterr().out
    assert code == 1 and "stopped with q at tile 9" in out
    lines = [l for l in out.splitlines() if l.startswith("[script]")]
    assert lines[-1].startswith('[script] Line("CAR"') and ", 210.00," in lines[-1]


def test_accuracy_with_key_moves_instead_of_tmflow_stop(lab, capsys, monkeypatch):
    """12/14: the teammates move the arm with a / c keys, ok records the point;
    order 9, 1, 17, 5, 13; ok without a move, too large a step and too far are refused."""
    tmp_path, base, _ = lab
    per_tile = ["ok", "a 3", "c 20", "a 1", "a 0.5", "c -2", "ok"]       # along +1.5, across -2
    keys = iter(per_tile + ["a 1.5", "c -2", "ok"] * 4)
    monkeypatch.setattr(row_cam, "ask", lambda p="": next(keys))
    code = row_cam.main(base + ["--top-image", os.path.join(CAM, "top_touch_45.png"),
                                "--jog-keys", "accuracy"])
    out = capsys.readouterr().out
    assert code == 0, out
    rec = _records(tmp_path, "accuracy")[-1]
    refused = [e["why"] for e in rec["events"] if e.get("event") == "input_refused"]
    assert len(refused) == 3 and "camera's own point" in refused[0]
    assert "0.1 .. 2 mm" in refused[1] and "0.1 .. 2 mm" in refused[2]
    pts = [e for e in rec["events"] if e.get("event") == "accuracy_point"]
    assert [p["tile"] for p in pts] == [9, 1, 17, 5, 13]
    assert all(e == pytest.approx(1.5, abs=0.01) for e in rec["along_row_error_mm"].values())
    scripts = [l for l in out.splitlines() if l.startswith('[script] Line("CAR"')]
    assert all(", 145.00," in l or ", 210.00," in l for l in scripts)   # never below hover Z
    assert "tile 17 - tile 1" in out


def test_check_xyz_rules():
    assert row_cam.check_xyz("1 2 3", (1.0, 2.0), 25, 0, 300).startswith("these are the camera")
    assert row_cam.check_xyz("5 2 150", (1.0, 2.0), 25, 100, 300) == (5.0, 2.0, 150.0)
    assert "outside" in row_cam.check_xyz("5 2 50", (1.0, 2.0), 25, 100, 300)


def test_key_moves_stop_at_15_mm_in_total(monkeypatch):
    import numpy as np
    from common.config import Config, DEFAULT_PATH
    from robot.arm import FakeArm
    arm = FakeArm(Config.load(DEFAULT_PATH), echo=False)
    arm.ptp([250.0, 480.0, 210.0, 180.0, 0.0, 90.0])
    arm.line([250.0, 480.0, 145.0, 180.0, 0.0, 90.0])
    keys = iter(["c 2"] * 8 + ["ok"])
    monkeypatch.setattr(row_cam, "ask", lambda p="": next(keys))
    seen = []
    got = row_cam.jog_by_keys(arm, 9, (250.0, 480.0), [180.0, 0.0, 90.0], 145.0,
                              np.array([-0.716, -0.698]), np.array([-0.698, 0.716]), 20.0,
                              seen.append)
    assert [e["why"] for e in seen if e["event"] == "input_refused"][0].startswith("more than 15")
    assert math.dist(got[:2], (250.0, 480.0)) == pytest.approx(14.0, abs=0.01)
