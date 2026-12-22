"""TM-camera top view of the touching row: synthetic guide A images and
the real 12/07 image (old spaced guide)."""
import json
import os

import cv2
import numpy as np
import pytest

from common import session_layout as sl
from common.config import DEFAULT_PATH, Config
from tests.top_synth_a import CamA
from tools import top_calib as tool
from vision import top_calib as tc

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG_1207 = os.path.join(ROOT, "data", "lab_1207", "camera", "top_touch_45.png")
CAM = CamA()


@pytest.fixture(scope="module")
def calib():
    lo, hi = CAM.guide().astype(np.float32), CAM.higher(50.0).guide().astype(np.float32)
    start = tc.model_from_anchor(CAM.proj([(0, 0)])[0] + [12, -9], CAM.size, 700 / 2900,
                                 -0.4, 0.016)
    return tc.calibrate(lo, hi, start, 50.0, 700.0, tc.guide_a_features(), 12.0)


def test_two_height_finds_the_nadir_and_the_camera_height(calib):
    assert np.allclose(calib["nadir"], CAM.N, atol=1.5)
    assert calib["zc"] == pytest.approx(CAM.zc, abs=5.0)
    assert calib["lo"].rms_mm() < 0.3 and not calib["lo"].missing


@pytest.fixture(scope="module")
def calib_low():
    """Backup (TMflow refuses the higher pose): second image 50 mm LOWER, top pose = high."""
    lower, top = CAM.higher(-50.0).guide().astype(np.float32), CAM.guide().astype(np.float32)
    start = tc.model_from_anchor(CAM.proj([(0, 0)])[0] + [12, -9], CAM.size, 700 / 2900,
                                 -0.4, 0.016)
    return tc.calibrate(lower, top, start, 50.0, 700.0, tc.guide_a_features(), 12.0,
                        hi_is_top=True)


def test_two_height_with_the_second_image_lower(calib, calib_low):
    assert calib_low["top"] is calib_low["hi"]
    assert np.allclose(calib_low["nadir"], CAM.N, atol=1.5)
    assert calib_low["zc"] == pytest.approx(CAM.zc, abs=5.0)          # at the top pose
    assert calib_low["zc_lo"] == pytest.approx(CAM.zc - 50.0, abs=5.0)
    assert calib_low["hi"].rms_mm() < 0.3 and not calib_low["lo"].missing
    # the top-pose model is the same as with the normal (higher) second image
    p = np.array([[400.0, 900.0], [1300.0, 1000.0], [2200.0, 1100.0]])
    assert np.allclose(calib_low["top"].model.to_guide(p), calib["top"].model.to_guide(p),
                       atol=0.3)
    widths = 24.70 + np.random.default_rng(2).normal(0, 0.12, 17)
    img, truth = CAM.row(shift=(-1.0, 0.6), widths=widths)
    loc = tc.locate(img.astype(np.float32), calib_json(calib_low, ROW), ROW, TOP, 24.70, 19.12,
                    32.76)
    assert loc.ok, loc.problems
    assert np.abs(np.array(loc.centres_st) - np.array(truth)).max() < 0.4


def calib_json(calib, row):
    m = calib["top"].model
    return dict(k1=m.k1, model=[m.a, m.b, m.tx, m.ty], size=list(m.size),
                row=[list(r) for r in row], zc_mm=calib["zc"],
                nadir_xy=list(tc.guide_to_robot([calib["nadir"]], *row)[0]))


ROW = ([394.18, 616.37], [111.49, 340.2])
TOP = Config.load(DEFAULT_PATH).get("vision.top", dict)


def test_locate_the_touching_row_to_a_quarter_mm(calib):
    widths = 24.70 + np.random.default_rng(1).normal(0, 0.12, 17)
    img, truth = CAM.row(shift=(1.5, -0.8), widths=widths)
    loc = tc.locate(img.astype(np.float32), calib_json(calib, ROW), ROW, TOP, 24.70, 19.12, 32.76)
    assert loc.ok, loc.problems
    err = np.array(loc.centres_st) - np.array(truth)
    assert np.abs(err).max() < 0.4
    # robot frame: the same points through method B
    assert np.allclose(loc.centres_xy, tc.guide_to_robot(truth, *ROW), atol=0.4)


def test_locate_refuses_a_row_with_a_gap_or_far_from_the_coordinates(calib):
    img, truth = CAM.row(widths=[24.7] * 8 + [34.7] + [24.7] * 8)     # 10 mm gap after tile 9
    loc = tc.locate(img.astype(np.float32), calib_json(calib, ROW), ROW, TOP, 24.70, 19.12, 32.76)
    assert not loc.ok
    img, truth = CAM.row(shift=(6.0, 0.0))
    coords = tc.guide_to_robot([((k - 1) * 24.7, 0.0) for k in range(1, 18)], *ROW)
    loc = tc.locate(img.astype(np.float32), calib_json(calib, ROW), ROW, TOP, 24.70, 19.12, 32.76,
                    coordinates_xy=coords)
    assert any("from the coordinates row" in p for p in loc.problems)


def test_guide_robot_frames_and_retarget():
    st = np.array([[0.0, 0.0], [16 * 24.7, 0.0], [100.0, 9.56]])
    xy = tc.guide_to_robot(st, *ROW)
    assert np.allclose(xy[1], ROW[1], atol=0.05)
    assert np.allclose(tc.robot_to_guide(xy, *ROW), st)
    _, u, nf = tc.guide_axes(*ROW)
    assert np.degrees(np.arctan2(nf[1], nf[0])) == pytest.approx(134.33, abs=0.5)   # face side
    m = tc.TableModel(0.01, 0.24, -0.002, -20.0, -330.0, (2592, 1944))
    old = ([457.65, 678.37], [48.02, 278.2])
    m2 = tc.retarget(m, old, ROW)
    p = np.array([[700.0, 1300.0], [1900.0, 1420.0]])
    a = tc.guide_to_robot(m.to_guide(p), *old)
    b = tc.guide_to_robot(m2.to_guide(p), *ROW)
    assert np.allclose(a, b, atol=1e-6)


@pytest.mark.skipif(not os.path.exists(IMG_1207), reason="12/07 image not here")
def test_real_1207_image_old_guide_and_touching_tops():
    """12/07 top view (old spaced guide, touching row, 9m on box 9): the prior model in the
    config fits it, 16 seams, tile widths regular."""
    g = cv2.cvtColor(cv2.imread(IMG_1207), cv2.COLOR_BGR2GRAY).astype(np.float32)
    p = TOP["prior"]
    start = tc.TableModel(p["k1"], p["a"], p["b"], p["tx"], p["ty"], tuple(p["size"]))
    fit = tc.refine(g, tc.spaced_features(), start)
    assert fit.rms_mm() < 0.4 and len(fit.used) >= 30
    P = 420.0 / 17
    tops = tc.measure_tops(g, fit.model, fit.model.to_guide([[1296, 972]])[0], 700.0, P, 19.12,
                           32.76, origin_s=8 * 35.8 - 8 * P)
    assert np.isfinite(tops.seams_s).sum() == 16 and tops.width_sd() < 0.3


def gate_setup(tmp_path, monkeypatch, source="camera"):
    """Config copy whose top-view files live in tmp_path, today's method-B session file."""
    monkeypatch.setattr(sl, "DATA_ROOT", str(tmp_path / "data"))
    cfg = json.load(open(DEFAULT_PATH, encoding="utf-8"))
    for k in ("calib_file", "check_file", "positions_file", "accuracy_file"):
        cfg["vision"]["top"][k] = str(tmp_path / ("top_%s.json" % k.split("_")[0]))
    cfg["layout"]["source"] = source
    cfgp = tmp_path / "cfg.json"
    cfgp.write_text(json.dumps(cfg), encoding="utf-8")
    sess = str(tmp_path / "s.json")
    sl.save(sl.method_b_layout(Config.load(DEFAULT_PATH)), sess, keep_copy=False)
    imgs = dict(lo=CAM.guide(), hi=CAM.higher(50.0).guide(), lower=CAM.higher(-50.0).guide(),
                row=CAM.row(shift=(1.0, 0.0))[0],
                gap=CAM.row(widths=[24.7] * 8 + [34.7] + [24.7] * 8)[0],
                bright=np.full((1944, 2592), 255, np.uint8))
    for name, img in imgs.items():
        cv2.imwrite(str(tmp_path / (name + ".png")), img)
    base = ["--config", str(cfgp), "--session", sess, "--lab-values", str(tmp_path / "lv.json")]
    return base, str(cfgp), sess


def gate(cfgp, sess):
    from robot.positions import guide_calib_positions      # backup code since the camera mode
    return guide_calib_positions(Config.load(cfgp), sess)


def test_cli_and_gate_camera_only_after_the_accuracy_test(tmp_path, monkeypatch, capsys):
    base, cfgp, sess = gate_setup(tmp_path, monkeypatch)
    img = lambda n: str(tmp_path / (n + ".png"))                     # noqa: E731
    pos, why = gate(cfgp, sess)
    assert pos.source.startswith("session") and "no TM top-view calibration" in why
    anchor = [str(v) for v in CAM.proj([(0, 0)])[0] + [10, -8]]
    assert tool.main(base + ["fit", "--lo", img("lo"), "--hi", img("hi"), "--anchor",
                             *anchor]) == 0
    assert "camera height above the table 70" in capsys.readouterr().out
    assert "accuracy test has not passed" in gate(cfgp, sess)[1]
    assert tool.main(base + ["check", "--image", img("lo")]) == 0
    assert tool.main(base + ["locate", "--image", img("row")]) == 0
    out = capsys.readouterr().out
    assert "usable" in out and out.count("tools/pick_test.py move") == 5
    # accuracy test: tile 1 ok, tile 9 too far along -> FAILED, coordinates
    loc = json.load(open(tmp_path / "top_positions.json"))
    cam = np.array(loc["centres_xy"])
    _, u, nf = tc.guide_axes(*ROW)
    assert tool.main(base + ["accuracy", "--pos", "1", "--jog",
                             *map(str, cam[0] - 1.0 * u + 2.0 * nf)]) == 0
    assert "still to measure" in gate(cfgp, sess)[1]
    assert tool.main(base + ["accuracy", "--pos", "9", "--jog", *map(str, cam[8] - 3.6 * u)]) == 1
    assert "outside along" in gate(cfgp, sess)[1]
    # measured again within the limits (a ruler offset for tile 17)
    assert tool.main(base + ["accuracy", "--pos", "9", "--jog", *map(str, cam[8] - 3.3 * u)]) == 0
    for k in (5, 13):
        assert tool.main(base + ["accuracy", "--pos", str(k), "--jog",
                                 *map(str, cam[k - 1] + 5.9 * nf)]) == 0
    assert tool.main(base + ["accuracy", "--pos", "17", "--offset", "0.5", "-1.0"]) == 0
    assert "ACCURACY TEST PASSED" in capsys.readouterr().out
    pos, why = gate(cfgp, sess)
    assert pos.source.startswith("TM camera") and why.startswith("camera:")
    assert np.allclose(pos.xy(), cam) and pos.webcam_points() is None
    assert tool.main(base + ["status"]) == 0 and "TM camera" in capsys.readouterr().out
    # a failed check today -> coordinates again, with the reason
    assert tool.main(base + ["check", "--image", img("bright")]) == 1
    pos, why = gate(cfgp, sess)
    assert pos.source.startswith("session") and "over-exposed" in why
    assert tool.main(base + ["check", "--image", img("row")]) == 1           # guide not empty
    assert "check failed" in gate(cfgp, sess)[1]
    assert tool.main(base + ["check", "--image", img("lo")]) == 0
    assert gate(cfgp, sess)[0].source.startswith("TM camera")
    # a row with a gap: locate refuses (seams / widths) -> coordinates
    assert tool.main(base + ["locate", "--image", img("gap")]) == 1
    assert "row locate failed" in gate(cfgp, sess)[1]
    assert tool.main(base + ["locate", "--image", img("row")]) == 0
    assert gate(cfgp, sess)[0].source.startswith("TM camera")
    # a new calibration invalidates the accuracy test
    assert tool.main(base + ["fit", "--lo", img("lo"), "--hi", img("hi"), "--anchor",
                             *anchor]) == 0
    cal = json.load(open(tmp_path / "top_calib.json"))
    cal["made_at"] = "23:59:59"
    json.dump(cal, open(tmp_path / "top_calib.json", "w"))
    assert "repeat the accuracy test" in gate(cfgp, sess)[1]


def test_cli_fit_backup_second_image_lower(tmp_path, monkeypatch, capsys):
    """Backup: TMflow refuses Z + 50, so the second image is 50 mm lower."""
    base, cfgp, sess = gate_setup(tmp_path, monkeypatch)
    img = lambda n: str(tmp_path / (n + ".png"))                     # noqa: E731
    anchor = [str(v) for v in CAM.proj([(0, 0)])[0] + [10, -8]]
    assert tool.main(base + ["fit", "--lo", img("lower"), "--hi", img("lo"), "--hi-is-top",
                             "--anchor", *anchor]) == 0
    out = capsys.readouterr().out
    assert "top pose image: --hi (the other one 50 mm lower)" in out
    assert "camera height above the table 70" in out
    cal = json.load(open(tmp_path / "top_calib.json"))
    assert cal["top_image"] == "hi" and cal["zc_mm"] == pytest.approx(700.0, abs=5.0)
    assert (tmp_path / "lo_fit.jpg").exists()
    # the saved model is the top-pose one: the per-session check and locate work as usual
    assert tool.main(base + ["check", "--image", img("lo")]) == 0
    assert tool.main(base + ["locate", "--image", img("row")]) == 0


def test_gate_coordinates_source_and_dates(tmp_path, monkeypatch):
    base, cfgp, sess = gate_setup(tmp_path, monkeypatch, source="coordinates")
    pos, why = gate(cfgp, sess)
    assert pos.source.startswith("session") and "layout.source = coordinates" in why
    cfg = json.load(open(cfgp))
    cfg["layout"]["source"] = "webcam"
    json.dump(cfg, open(cfgp, "w"))
    from common.config import ConfigError
    with pytest.raises(ConfigError, match="camera.*coordinates"):
        gate(cfgp, sess)
    # files from another day never count
    cfg["layout"]["source"] = "camera"
    json.dump(cfg, open(cfgp, "w"))
    top = cfg["vision"]["top"]
    json.dump(dict(date="2026-12-10", made_at="10:00:00"), open(top["calib_file"], "w"))
    json.dump(dict(passed=True, calib_id="2026-12-10 10:00:00"), open(top["accuracy_file"], "w"))
    json.dump(dict(date="2000-01-01", ok=True), open(top["check_file"], "w"))
    assert "no top-view check today" in gate(cfgp, sess)[1]


def test_exposure_check_on_the_real_images():
    for name, bad in (("lab_1207/camera/top_touch_45.png", False),
                      ("lab_1203/camera/row_top_test.png", True),
                      ("lab_1203/camera/photo_t1.png", True)):
        p = os.path.join(ROOT, "data", name)
        if not os.path.exists(p):
            pytest.skip("lab images not here")
        g = cv2.imread(p, 0)
        assert bool(tc.exposure_problems(g, TOP["exposure_max_saturated"],
                                         TOP["exposure_min_p99"])) is bad, name
