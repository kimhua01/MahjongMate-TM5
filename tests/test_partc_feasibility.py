"""Part C feasibility on synthetic top-down images (tests/top_synth.py): pinhole camera
straight down, principal point (= nadir) off the image centre, guide at table height, standing
tiles with a green back layer. With `sides` the faces seen in perspective are drawn too
(painter's method), so the end faces close the gaps far from the nadir."""
import json

import cv2
import numpy as np
import pytest

from common import session_layout as sl
from common.config import Config
from robot import dryrun
from tests.top_synth import TopCamera
from tools import partc_feasibility as pf
from vision.row_top import find_crosses

with open(dryrun.DEFAULT_CONFIG, encoding="utf-8") as fp:
    CFG = Config(json.load(fp), "example")
ALONG = [1.5, -2.0, 0.5, 0.0, 1.0, -1.0, 2.0, 0.0, -0.5, 1.5, -1.5, 0.5, 2.0, -2.0, 0.0, 1.0, -1.0]
TABLE_Z = CFG.get("robot.table_z", float)


def run(cam, sides=True, tcp_offset=80.0):
    sess = sl.new_layout(cam.taught[0], cam.taught[-1], sl.SPACED_PITCH_MM, date="2026-12-02")
    return pf.analyse(CFG, sess, cam.guide(), cam.tiles(along=ALONG, sides=sides),
                      cam.tiles(skip=pf.GAPS, along=ALONG, sides=sides),
                      tcp_z=cam.zc + TABLE_Z - tcp_offset)


def edge_errors(res, positions):
    return [res["positions"][p]["along_edge"] - ALONG[p - 1] for p in positions]


def test_crosses_are_found_where_they_were_drawn():
    cam = TopCamera()
    got = find_crosses(cam.guide())
    want = [cam.proj(p) for p in cam.taught]
    assert max(np.hypot(*(np.array(g) - w)) for g, w in zip(got, want)) < 1.0      # px


def test_scale_check_bars_and_box_lines():
    cam = TopCamera()
    res = run(cam)[0]
    sc = res["scales"]
    assert sc["across_over_along"] == pytest.approx(1.0, abs=0.01)
    assert [b["mm_per_px"] for b in sc["bars"]] == pytest.approx([cam.zc / cam.f] * 3, rel=0.006)
    tilted = run(TopCamera(aniso=0.97))[0]["scales"]            # image 3 % shorter across
    assert tilted["across_over_along"] == pytest.approx(1 / 0.97, abs=0.01)


def test_tops_only_all_positions_measured_and_zc_estimated():
    cam = TopCamera()
    res = run(cam, sides=False)[0]
    pos = res["positions"]                     # no faces drawn: nothing merges
    assert all(pos[p]["present"] and not pos[p]["merged"] for p in pos) and res["gaps"]["ok"]
    assert max(abs(e) for e in edge_errors(res, range(1, 18))) < 0.7
    est = res["estimate"]
    assert est["zc_mm"] == pytest.approx(cam.zc, abs=max(3 * est["zc_sd_mm"], 15))
    assert res["camera_offset_mm"] == pytest.approx(80.0, abs=max(3 * est["zc_sd_mm"], 15))


def test_with_side_faces_far_positions_merge_and_near_ones_stay_accurate():
    cam = TopCamera()
    res = run(cam)[0]
    pos = res["positions"]
    assert set(range(6, 13)) <= set(res["usable"])
    assert pos[1]["merged"] and pos[17]["merged"]                # gaps covered by end faces
    assert max(abs(e) for e in edge_errors(res, res["usable"])) < 0.7
    assert all(v > 1.05 for v in res["area_ratio_vs_9"].values())    # faces seen
    assert res["gaps"]["empty"] == [4, 9, 15]
    text = pf.report_text(res)
    assert "Result: one pose measures positions" in text and "merged" in text


def test_cli_refuses_a_bad_guide_and_never_overwrites(tmp_path, capsys):
    cam = TopCamera()
    paths = {}
    for name, img in (("guide", cam.guide()), ("full", cam.tiles(along=ALONG)),
                      ("gaps", cam.tiles(skip=pf.GAPS, along=ALONG))):
        paths[name] = str(tmp_path / ("row_top_%s.png" % name))
        cv2.imwrite(paths[name], img)
    sess = str(tmp_path / "session.json")
    sl.save(sl.new_layout(cam.taught[0], cam.taught[-1], sl.SPACED_PITCH_MM, date="2026-12-02"), sess, keep_copy=False)
    argv = ["--guide", paths["guide"], "--full", paths["full"], "--gaps", paths["gaps"],
            "--session", sess, "--tcp-z", "587.2", "--config", dryrun.DEFAULT_CONFIG]
    out = tmp_path / "partc"
    assert pf.main(argv + ["--out", str(out)]) == 0
    assert (out / "report.txt").exists() and (out / "row_top_17_marked.png").exists()
    assert pf.main(argv + ["--out", str(out)]) == 1                   # never overwrite
    bad = str(tmp_path / "blank.png")
    cv2.imwrite(bad, np.full((1003, 1296, 3), 30, np.uint8))
    argv[1] = bad
    assert pf.main(argv + ["--out", str(tmp_path / "x")]) == 1
    assert "--crosses" in capsys.readouterr().err
