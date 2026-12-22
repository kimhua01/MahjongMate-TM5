"""Guide-free row locate with the stored calibration.

Real image: data/lab_1207/camera/top_touch_45.png (17 touching tiles on the white guide
paper, TM camera at vision.top.pose). Synthetic: the same image with the paper replaced by
the black cloth, one tile removed, scaled +-1 / +-2 % (tests/cloth_synth.py).
Reference: the guide-based locate of 12/08 (tools/top_calib.py, guide lines refitted in the
image, same Zc 700 / nadir assumptions): tile 1 (395.13, 615.93), tile 17 (110.48, 337.85).
What these cannot prove: the true tile positions on the table (only the lab B accuracy test
measures them), the real bare-cloth look, other light.
"""
import json
import os

import cv2
import numpy as np
import pytest

from common.config import DEFAULT_PATH, Config
from tests import cloth_synth as cs
from vision import row_locate as rl

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG = os.path.join(ROOT, "data", "lab_1207", "camera", "top_touch_45.png")
CAL = os.path.join(ROOT, "config", "top_calib_1207_single.json")
REF_1, REF_17 = (395.13, 615.93), (110.48, 337.85)
PITCH, T, H = 24.7, 19.3, 32.8

pytestmark = pytest.mark.skipif(not (os.path.exists(IMG) and os.path.exists(CAL)),
                                reason="12/07 image or calibration missing")


@pytest.fixture(scope="module")
def setup():
    cfg = Config.load(DEFAULT_PATH)
    lim = dict(cfg.get("vision.top.free", dict))
    with open(CAL, encoding="utf-8") as fp:
        cal = rl.Calib.from_json(json.load(fp))
    img = cv2.imread(IMG)
    res = rl.locate_row(img, cal, PITCH, T, H, lim)
    return cfg, lim, cal, img, res


def test_calibration_1207_single_is_marked_estimated():
    with open(CAL, encoding="utf-8") as fp:
        d = json.load(fp)
    assert d["calib_id"] == "1207_single"
    assert set(d["estimated"]) >= {"zc_mm", "nadir_xy"}
    assert d["pose"] == [252.83, 478.28, 682.27, -179.99, 0.0, 45.0]


def test_locate_without_guide_lines_matches_the_guide_based_result(setup):
    cfg, lim, cal, img, res = setup
    assert res.standing() == list(range(1, 18))
    assert res.n_seams == 16 and res.width_sd() < 0.3
    assert res.max_line_dev_mm < 1.0
    assert np.linalg.norm(np.subtract(res.centres_xy[0], REF_1)) < 1.5
    assert np.linalg.norm(np.subtract(res.centres_xy[16], REF_17)) < 1.5
    assert res.exposure_state == "ok"


def test_all_checks_pass_on_the_real_image(setup):
    cfg, lim, cal, img, _ = setup
    res, cal2 = rl.locate_with_scale(img, cal, PITCH, T, H, lim)
    from app.row_camera import nominal_deg
    probs = res.problems + rl.check_row(res, lim, PITCH, nominal_deg(cfg),
                                        cfg.get_vector("robot.row_reach_mm", 2),
                                        expected=list(range(1, 18)))
    assert probs == []
    assert abs(res.row_length_mm() - 17 * PITCH) < 0.5           # after the scale correction
    assert 0.98 < cal2.scale < 1.0                                # raw pitch +0.7 %
    # a wrong expectation (game says tile 9 is gone) is caught
    assert any("expected" in p for p in rl.check_row(
        res, lim, PITCH, nominal_deg(cfg), cfg.get_vector("robot.row_reach_mm", 2),
        expected=[k for k in range(1, 18) if k != 9]))


def test_synthetic_bare_cloth_and_a_gap(setup):
    cfg, lim, cal, img, res = setup
    cloth = cs.top_cloth(cal, res.centres_st, res.info["dir_st"])
    r2 = rl.locate_row(cloth, cal, PITCH, T, H, lim)
    assert r2.standing() == list(range(1, 18)) and r2.n_seams == 16
    assert np.abs(np.subtract(r2.centres_xy, res.centres_xy)).max() < 0.6
    gap = cs.remove_tile(cloth, cal, res.centres_st[8], res.info["dir_st"])
    r3 = rl.locate_row(gap, cal, PITCH, T, H, lim)
    assert r3.standing() == [k for k in range(1, 18) if k != 9]
    assert np.abs(np.subtract(r3.centres_xy, res.centres_xy)).max() < 0.8


@pytest.mark.parametrize("f", [0.98, 0.99, 1.01, 1.02])
def test_scale_self_correction_on_scaled_images(setup, f):
    cfg, lim, cal, img, _ = setup
    ref, _ = rl.locate_with_scale(img, cal, PITCH, T, H, lim)
    im = cs.scaled(img, f)
    raw = rl.locate_row(im, cal, PITCH, T, H, lim)
    res, cal2 = rl.locate_with_scale(im, cal, PITCH, T, H, lim)
    d = np.linalg.norm(np.subtract(res.centres_xy, ref.centres_xy), axis=1)
    assert res.problems == []
    assert d.max() < 1.5 and d.mean() < 0.3                     # 12/08: max 1.05, mean 0.14
    assert abs(res.info["scale_error_after_pct"]) < 0.1
    if f in (0.98, 1.02):
        draw = np.linalg.norm(np.subtract(raw.centres_xy, ref.centres_xy), axis=1)
        assert draw.max() > 2.5                                  # without it: 3.0 / 6.2 mm


def test_scale_error_above_the_limit_stops(setup):
    cfg, lim, cal, img, _ = setup
    res, cal2 = rl.locate_with_scale(cs.scaled(img, 1.04), cal, PITCH, T, H, lim)
    assert any("scale error" in p for p in res.problems)
    assert cal2 is cal


def test_a_saturated_image_is_refused(setup):
    cfg, lim, cal, img, _ = setup
    for k in (1.5, 2.0):                       # 58 % / 79 % white tile tops
        bright = np.clip(img.astype(np.int32) * k, 0, 255).astype(np.uint8)
        with pytest.raises(rl.LocateError, match="white"):
            rl.locate_row(bright, cal, PITCH, T, H, lim)
    # x3: the green backs saturate too, the line is found elsewhere: the checks still refuse
    from app.row_camera import nominal_deg
    bright = np.clip(img.astype(np.int32) * 3, 0, 255).astype(np.uint8)
    try:
        r = rl.locate_row(bright, cal, PITCH, T, H, lim)
    except rl.LocateError:
        return
    assert r.problems + rl.check_row(r, lim, PITCH, nominal_deg(cfg),
                                     cfg.get_vector("robot.row_reach_mm", 2),
                                     expected=list(range(1, 18)))


def test_a_turned_row_and_a_far_row_fail_the_checks(setup):
    cfg, lim, cal, img, res = setup
    from app.row_camera import nominal_deg
    reach = cfg.get_vector("robot.row_reach_mm", 2)
    import copy
    turned = copy.deepcopy(res)
    turned.row_deg = res.row_deg + 15.0
    assert any("turned" in p for p in rl.check_row(turned, lim, PITCH, nominal_deg(cfg), reach))
    far = rl.check_row(res, lim, PITCH, nominal_deg(cfg), reach,
                       tested_xy=[[600.0, 0.0], [700.0, 100.0]])
    assert any("accuracy test" in p for p in far)


def test_accuracy_fit_offset_first_and_scale_only_when_supported():
    nad = np.array([200.0, 0.0])
    cam = np.array([[0.0, 0.0], [200.0, 0.0], [400.0, 0.0]])
    # pure offset (1.2, -0.8): offset only, residual 0
    c = rl.fit_correction(cam, cam + [1.2, -0.8], nad)
    assert c["used"] == "offset_only" and c["offset_only"]["rms_mm"] < 1e-9
    # 1 % scale about the nadir: offset leaves +-2 mm, the scale removes it
    tru = nad + 1.01 * (cam - nad)
    c = rl.fit_correction(cam, tru, nad)
    assert c["used"] == "with_scale" and abs(c["with_scale"]["f"] - 1.01) < 1e-6
    # composing the correction onto a calibration moves the points as fitted
    with open(CAL, encoding="utf-8") as fp:
        cal = rl.Calib.from_json(json.load(fp))
    cal2 = rl.corrected(cal, rl.fit_correction(cam, cam + [1.2, -0.8], nad), "test")
    assert cal2.calib_id == "test"
    assert np.allclose(cal2.post([[10.0, 5.0]]), cal.post([[10.0, 5.0]]) + [1.2, -0.8])


# ---- 12/09: after the accuracy test the scale is fixed -------------------------------------
@pytest.fixture(scope="module")
def fixed(setup):
    """The calibration as after a passed accuracy test (the true scale baked in) and a
    synthetic row with 0.5 mm gaps between all tiles (tile 9 stays), with its true centres."""
    cfg, lim, cal, img, raw = setup
    ref, calf = rl.locate_with_scale(img, cal, PITCH, T, H, lim)
    loose = cs.loose_row(img, cal, raw.centres_st, raw.info["dir_st"], 0.5)
    u = np.subtract(ref.centres_xy[16], ref.centres_xy[0])
    u = u / np.linalg.norm(u)
    truth = np.asarray(ref.centres_xy) + np.outer([(k - 8) * 0.5 for k in range(17)], u)
    return calf, ref, loose, truth


def test_loose_row_gives_the_push_together_message_not_a_correction(setup, fixed):
    cfg, lim, cal, img, _ = setup
    calf, ref, loose, truth = fixed
    res, cal2 = rl.locate_with_scale(loose, calf, PITCH, T, H, lim, fixed=True,
                                     allow_scale=False)
    assert res.info["loose"] and res.problems and res.problems[0].startswith(rl.PUSH_TOGETHER)
    assert cal2 is calf and res.scale_factor == calf.scale          # no correction
    assert 1.5 < res.info["scale_error_pct"] < 2.5                  # 12/09: +2.0 %
    err = np.linalg.norm(np.asarray(res.centres_xy) - truth, axis=1)
    assert err.max() < 1.0                                          # 12/09: 0.52 mm
    # why: the per-look correction (before the test) moves the ends by several mm
    old, _ = rl.locate_with_scale(loose, cal, PITCH, T, H, lim)
    e_old = np.linalg.norm(np.asarray(old.centres_xy) - truth, axis=1)
    assert e_old[0] > 3.0 and e_old[16] > 3.0                       # 12/09: 4.3 / 4.5 mm


def test_tight_row_with_the_fixed_scale_needs_no_correction(setup, fixed):
    cfg, lim, cal, img, _ = setup
    calf, ref, _, _ = fixed
    res, cal2 = rl.locate_with_scale(img, calf, PITCH, T, H, lim, fixed=True)
    assert res.problems == [] and cal2 is calf and "loose" not in res.info
    assert abs(res.info["scale_error_pct"]) < 0.1
    assert np.abs(np.subtract(res.centres_xy, ref.centres_xy)).max() < 0.05


@pytest.mark.parametrize("f", [0.98, 0.985])
def test_fixed_scale_short_pitch_is_corrected_at_once_without_push_together(setup, fixed, f):
    """12/09: gaps cannot make the row shorter -> no 請把牌推緊, a camera change at once."""
    cfg, lim, cal, img, _ = setup
    calf, ref, _, _ = fixed
    res, cal2 = rl.locate_with_scale(cs.scaled(img, f), calf, PITCH, T, H, lim, fixed=True,
                                     allow_scale=False)
    assert "loose" not in res.info and not any(rl.PUSH_TOGETHER in p for p in res.problems)
    assert res.info["camera_change"] and cal2 is not calf and res.problems == []
    assert res.info["scale_error_pct"] < -1.0
    d = np.linalg.norm(np.subtract(res.centres_xy, ref.centres_xy), axis=1)
    assert d.max() < 1.5
    # more than 3 % short: refused, never corrected
    res, cal2 = rl.locate_with_scale(cs.scaled(img, 0.96), calf, PITCH, T, H, lim, fixed=True)
    assert cal2 is calf and any("scale error" in p for p in res.problems)


@pytest.mark.parametrize("f", [1.02])
def test_fixed_scale_still_off_after_pushing_is_corrected_as_a_camera_change(setup, fixed, f):
    cfg, lim, cal, img, _ = setup
    calf, ref, _, _ = fixed
    im = cs.scaled(img, f)
    first, c1 = rl.locate_with_scale(im, calf, PITCH, T, H, lim, fixed=True, allow_scale=False)
    assert first.info["loose"] and c1 is calf
    res, cal2 = rl.locate_with_scale(im, calf, PITCH, T, H, lim, fixed=True, allow_scale=True)
    assert res.info["camera_change"] and cal2 is not calf and res.problems == []
    d = np.linalg.norm(np.subtract(res.centres_xy, ref.centres_xy), axis=1)
    assert d.max() < 1.5
    from app.row_camera import nominal_deg
    assert rl.check_row(res, lim, PITCH, nominal_deg(cfg),
                        cfg.get_vector("robot.row_reach_mm", 2)) == []


def test_fixed_scale_within_one_percent_passes_without_the_length_check(setup, fixed):
    """1 % = 4.2 mm over the row > row_length_tol_mm 3: the 1 % pitch rule replaces it."""
    cfg, lim, cal, img, _ = setup
    calf, ref, _, _ = fixed
    res, cal2 = rl.locate_with_scale(cs.scaled(img, 1.008), calf, PITCH, T, H, lim, fixed=True)
    assert cal2 is calf and 0.72 < abs(res.info["scale_error_pct"]) <= 1.0
    assert abs(res.row_length_mm() - 17 * PITCH) > lim["row_length_tol_mm"]
    from app.row_camera import nominal_deg
    assert rl.check_row(res, lim, PITCH, nominal_deg(cfg),
                        cfg.get_vector("robot.row_reach_mm", 2)) == []


def test_pitch_includes_the_accuracy_test_scale(setup):
    cfg, lim, cal, img, raw = setup
    c2 = cal._copy(post_f=1.01)
    r2 = rl.locate_row(img, c2, PITCH, T, H, lim)
    assert r2.pitch_mm == pytest.approx(raw.pitch_mm * 1.01, rel=1e-6)


# ---- 12/11: a curved row, a tile set back, flat tiles of the meld area ----------------------
def _warped_row(setup, across):
    """The 12/07 row on cloth with tile k (1-based) moved across[k] mm (+ = toward the faces)."""
    cfg, lim, cal, img, res = setup
    d = np.asarray(res.info["dir_st"])
    nrm = np.array([-d[1], d[0]])
    cs0 = np.asarray(res.centres_st)
    cloth = cs.top_cloth(cal, res.centres_st, res.info["dir_st"])
    bg = cs._tile(img[60:420], img.shape)
    band = np.zeros(img.shape[:2], np.uint8)
    a, b = cs0[0] - 13.5 * d, cs0[-1] + 13.5 * d
    q = [a - 16.2 * nrm, b - 16.2 * nrm, b + 10.7 * nrm, a + 10.7 * nrm]
    cv2.fillConvexPoly(band, cal.top_to_image(np.array(q), H).astype(np.int32), 1)
    out = np.where(band[..., None] > 0, bg, cloth)
    for k, c in enumerate(cs0, 1):
        q = [c + sa * PITCH / 2 * d + sb * nrm for sa, sb in ((-1, -10.6), (1, -10.6),
                                                              (1, 9.95), (-1, 9.95))]
        src = cal.top_to_image(np.array(q), H)
        dst = cal.top_to_image(np.array(q) + across.get(k, 0.0) * nrm, H)
        M = cv2.estimateAffinePartial2D(src, dst)[0]
        m = np.zeros(img.shape[:2], np.uint8)
        cv2.fillConvexPoly(m, dst.astype(np.int32), 1)
        moved = cv2.warpAffine(img, M, (img.shape[1], img.shape[0]))
        out = np.where(m[..., None] > 0, moved, out)
    return out, cs0, d, nrm


def test_a_row_placed_by_eye_in_an_arc_passes(setup):
    cfg, lim, cal, img, res = setup
    arc = {k: 3.0 - 3.0 * ((k - 9) / 4.0) ** 2 / 2 for k in range(1, 18)}      # +3 .. -3 mm
    im, cs0, d, nrm = _warped_row(setup, arc)
    r = rl.locate_row(im, cal, PITCH, T, H, lim)
    assert r.standing() == list(range(1, 18))
    assert r.max_line_dev_mm < 1.5 and 2.0 < r.info["bow_mm"] < 5.0
    assert not [p for p in rl.check_quality(r, lim, PITCH) if "off the row" in p or "bent" in p]
    true = cs0 + np.array([arc[k] for k in range(1, 18)])[:, None] * nrm
    assert np.abs((np.asarray(r.centres_st) - true) @ nrm).max() < 1.0


def test_a_tile_set_back_is_counted_and_named(setup):
    cfg, lim, cal, img, res = setup
    im, *_ = _warped_row(setup, {17: -7.0})
    r = rl.locate_row(im, cal, PITCH, T, H, lim)
    assert r.standing() == list(range(1, 18))
    assert any("tile 17 is" in p for p in rl.check_quality(r, lim, PITCH))


def test_a_bent_row_is_refused(setup):
    cfg, lim, cal, img, res = setup
    im, *_ = _warped_row(setup, {k: 14.0 - 0.28 * (k - 9) ** 2 for k in range(1, 18)})
    r = rl.locate_row(im, cal, PITCH, T, H, lim)
    assert any("bent" in p for p in rl.check_quality(r, lim, PITCH))


@pytest.mark.parametrize("gap_mm", [0.0, 30.0])
@pytest.mark.parametrize("standing_17", [True, False])
def test_flat_meld_tiles_beyond_tile_17_are_ignored(setup, gap_mm, standing_17):
    """3 ivory faces with green symbols lying flat beyond tile 17 (touching or 3 cm
    off). Painted at the tile-top plane: their true height does not matter here."""
    cfg, lim, cal, img, res = setup
    cloth = cs.top_cloth(cal, res.centres_st, res.info["dir_st"])
    d = np.asarray(res.info["dir_st"])
    nrm = np.array([-d[1], d[0]])
    c17 = np.asarray(res.centres_st[16])
    im = cloth.copy() if standing_17 else cs.remove_tile(cloth, cal, c17, d)

    def paint(c, w, l, colour):
        q = [c + sa * w / 2 * d + sb * l / 2 * nrm for sa, sb in ((-1, -1), (1, -1), (1, 1),
                                                                   (-1, 1))]
        cv2.fillConvexPoly(im, cal.top_to_image(np.array(q), H).astype(np.int32), colour)
    for k in range(3):
        c = c17 + (PITCH * (1 + k) + gap_mm) * d
        paint(c, 24.3, 32.8, (195, 205, 205))
        paint(c - 7.2 * nrm, 8.0, 8.0, (70, 140, 60))         # a green symbol on the back line
    slot1 = None if standing_17 else res.info["slot1_st"]
    r = rl.locate_row(im, cal, PITCH, T, H, lim, ref_slot1_st=slot1)
    assert r.standing() == list(range(1, 18 if standing_17 else 17))
    assert np.abs(np.subtract(r.centres_xy[:16], res.centres_xy[:16])).max() < 0.8


# ---- 12/15 (game_125406): few seams after the accuracy test ------------------------------
def test_fixed_scale_with_few_seams_keeps_the_calibration_and_warns(setup, fixed):
    """10 tiles at 1-7, 9-10, 12 = 7 seams < scale_min_seams 8. Before the accuracy test the
    scale cannot be checked (problem, unchanged); after it the scale is fixed: no problem, the
    calibration is kept, info['scale_unchecked'] (logged as a warning by app/row_camera)."""
    cfg, lim, cal, img, res = setup
    calf, ref, _, _ = fixed
    keep = [1, 2, 3, 4, 5, 6, 7, 9, 10, 12]
    im = cs.top_cloth(cal, res.centres_st, res.info["dir_st"])
    for k in range(1, 18):
        if k not in keep:
            im = cs.remove_tile(im, cal, res.centres_st[k - 1], res.info["dir_st"])
    assert lim["scale_min_seams"] > 7
    old, c_old = rl.locate_with_scale(im, cal, PITCH, T, H, lim)          # fixed=False
    assert any("only 7 seams" in p for p in old.problems) and c_old is cal
    r, c2 = rl.locate_with_scale(im, calf, PITCH, T, H, lim, fixed=True, allow_scale=False)
    assert r.standing() == keep and r.n_seams == 7
    assert r.problems == [] and c2 is calf and r.info["scale_unchecked"] is True
    assert "camera_change" not in r.info and "loose" not in r.info
    from app.row_camera import nominal_deg
    assert rl.check_row(r, lim, PITCH, nominal_deg(cfg), cfg.get_vector("robot.row_reach_mm", 2),
                        expected=keep) == []
    d = np.linalg.norm(np.subtract(r.centres_xy, ref.centres_xy), axis=1)[np.subtract(keep, 1)]
    assert d.max() < 1.5


# ---- 12/15 real looks (raw TM images, data/lab_1215/camera, calibration acc1215) --------------
LAB15 = os.path.join(ROOT, "data", "lab_1215", "camera", "game_top_%s.jpg")
CAL15 = os.path.join(ROOT, "config", "top_calib_1207_single_acc1215.json")


def _lab15(stem):
    if not (os.path.exists(LAB15 % stem) and os.path.exists(CAL15)):
        pytest.skip("12/15 image %s or calibration acc1215 missing" % stem)
    cfg = Config.load(DEFAULT_PATH)
    with open(CAL15, encoding="utf-8") as fp:
        cal = rl.Calib.from_json(json.load(fp))
    return cfg, dict(cfg.get("vision.top.free", dict)), cal, cv2.imread(LAB15 % stem)


@pytest.mark.parametrize("stem,expected", [
    ("125429", [1, 2, 3, 4, 5, 6, 7, 9, 10, 12]),               # game_125406, 3rd look
    ("130929", [1, 2, 3, 4, 5, 6, 7, 9, 10, 12, 17])])          # game_130420, turn 6
def test_1215_few_seams_pass_with_the_fixed_scale(stem, expected):
    """Fix A: 7 seams failed every look of scenarios 3, 5, 6 after the accuracy test."""
    from app.row_camera import nominal_deg
    cfg, lim, cal, img = _lab15(stem)
    res, c2 = rl.locate_with_scale(img, cal, PITCH, T, H, lim, fixed=True)
    assert res.n_seams == 7 and res.info["scale_unchecked"] and c2 is cal
    assert res.problems + rl.check_row(res, lim, PITCH, nominal_deg(cfg),
                                       cfg.get_vector("robot.row_reach_mm", 2), expected) == []


@pytest.mark.parametrize("stem", ["124243", "124248", "124252", "130933"])
def test_1215_lone_tile_17_is_inside_the_strip(stem):
    """game_123930: tiles 1-7, 9-10, 12 and a lone tile 17 (9s, standing). Its pale
    green back was not kept by find_line, the strip ended 60 mm after tile 12 -> 17 missed."""
    cfg, lim, cal, img = _lab15(stem)
    res = rl.locate_row(img, cal, PITCH, T, H, lim)
    assert res.standing() == [1, 2, 3, 4, 5, 6, 7, 9, 10, 12, 17]


def test_1215_pale_tile_17_needs_green_s_min_50():
    """Second cause (130933, game_130420 turn 6): tile 17 inside the strip, green S ~ 49."""
    cfg, lim, cal, img = _lab15("130933")
    assert rl.DEFAULTS["green_s_min"] == 50
    # since 12/16 the colour correction finds it even at 60: two independent margins
    old = rl.locate_row(img, cal, PITCH, T, H, lim, params=dict(green_s_min=60))
    assert 17 in old.standing()
    assert rl.locate_row(img, cal, PITCH, T, H, lim).standing()[-1] == 17
