"""Per-session hand row (session file, setup tool, webcam points), zones, placement guide."""
import copy
import json
import math
import re

import cv2
import numpy as np
import pytest

from common import session_layout as sl
from common.config import DEFAULT_PATH, Config, ConfigError
from robot import dryrun
from tools import make_placement_guide as guide
from tools import session_setup
from vision import row_points as rp
from vision.zones import CenterZones
from tests.helpers import write_spaced_config

T1, T17 = [455.26, 665.0], [50.26, 260.0]          # 11/26 row (572.76 mm)


@pytest.fixture(autouse=True)
def no_repo_data(tmp_path, monkeypatch):
    """Copies go to tmp_path/data, never to the repo's data/. The setup tool reads a copy of
    the shipped config with the spaced 11/26 - 12/07 row (35.80 mm), as these tests were
    written for it; the touching row has its own tests below."""
    monkeypatch.setattr(sl, "DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.setattr(session_setup, "DEFAULT_PATH",
                        write_spaced_config(DEFAULT_PATH, tmp_path / "spaced_config.json"))


def teach(tmp_path, *extra, today="2026-12-03", t1=T1, t17=T17):
    f = str(tmp_path / "session_layout.json")
    argv = ["--file", f, "--today", today, "teach", "--tile1", *map(str, t1),
            "--tile17", *map(str, t17), *extra]
    return session_setup.main(argv), f


# ---- session file ----------------------------------------------------------------
def test_teach_writes_todays_file_and_a_copy_in_data(tmp_path, capsys):
    rc, f = teach(tmp_path)
    assert rc == 0
    data = sl.load(f, on_date="2026-12-03")
    assert data["date"] == "2026-12-03" and data["tile1_xy"] == T1
    copies = list((tmp_path / "data" / "lab_1203").glob("session_layout_*.json"))
    assert len(copies) == 1
    out = capsys.readouterr().out
    assert "pitch 35.80" in out and re.search(r"\n\s+17\s+50\.26\s+260\.00", out)


def test_old_or_missing_file_refuses_a_real_run(tmp_path):
    rc, f = teach(tmp_path)
    with pytest.raises(sl.SessionError, match="not from today"):
        sl.load(f, require_today=True, on_date="2026-12-07")
    assert sl.load(f, require_today=False)["date"] == "2026-12-03"   # dry runs may use it
    with pytest.raises(sl.SessionError, match="not found"):
        sl.load(str(tmp_path / "nope.json"))


def test_teach_twice_needs_replace_and_never_overwrites_copies(tmp_path):
    assert teach(tmp_path)[0] == 0
    assert teach(tmp_path)[0] == 1                               # same day: refused
    assert teach(tmp_path, "--replace")[0] == 0
    assert teach(tmp_path, today="2026-12-07")[0] == 0           # new day: replaces
    n = len(list((tmp_path / "data").rglob("session_layout_*.json")))
    assert n == 3


def test_teach_refuses_a_row_that_does_not_match_the_guide(tmp_path, capsys):
    rc, _ = teach(tmp_path, t17=[60.26, 270.0])                  # 14 mm short
    assert rc == 1 and "16 x layout.pitch_mm 35.80 = 572.8" in capsys.readouterr().err
    with pytest.raises(sl.SessionError, match="difference"):
        sl.new_layout(T1, [44.0, 254.0], sl.SPACED_PITCH_MM)


def test_teach_refuses_positions_outside_the_workspace(tmp_path, capsys):
    rc, _ = teach(tmp_path, t1=[490.0, 700.0], t17=[85.0, 295.0])   # shifted 35 mm outward
    assert rc == 1 and "outside the workspace" in capsys.readouterr().err


def test_check_positions_and_rule_1c(tmp_path, capsys):
    _, f = teach(tmp_path)
    data = sl.load(f, on_date="2026-12-03")
    assert sl.positions(data)[8] == pytest.approx((252.76, 462.5))
    e = sl.add_check(data, 9, [252.76 + 1.0, 462.5 + 1.0])
    assert e["diff_mm"] == pytest.approx(math.sqrt(2), abs=0.01)
    assert e["along_row_mm"] == pytest.approx(-math.sqrt(2), abs=0.01)   # row runs to -x -y
    assert "not decided" in sl.c_decision(data)
    sl.add_check(data, 5, sl.positions(data)[4])
    sl.add_check(data, 13, sl.positions(data)[12])
    assert "stays after Minimum" in sl.c_decision(data)
    sl.add_check(data, 13, [sl.positions(data)[12][0] + 2.5, sl.positions(data)[12][1]])
    assert "the team decides" in sl.c_decision(data)
    sl.add_check(data, 5, [sl.positions(data)[4][0], sl.positions(data)[4][1] + 3.5])
    assert "moves before the 12/18" in sl.c_decision(data)
    # through the tool
    assert session_setup.main(["--file", f, "--today", "2026-12-03", "check", "9",
                               "252.76", "462.5"]) == 0
    assert "difference 0.00 mm" in capsys.readouterr().out


def test_merged_config_takes_the_session_row_and_lab_values():
    base = Config.load(DEFAULT_PATH)
    sess = sl.new_layout(T1, T17, sl.SPACED_PITCH_MM, date="2026-12-03")
    cfg = sl.merged_config(base, sess, {"pick.grip_rz": 135.0, "robot.photo_pose": [1] * 6})
    assert cfg.get_vector("layout.tile17_xy", 2) == T17
    assert cfg.get("pick.grip_rz", float) == 135.0
    assert not base.has("layout.tile1_xy")                        # base untouched
    with pytest.raises(ConfigError, match="cannot be set at the robot"):
        sl.merged_config(base, None, {"robot.safe_z": 100.0})
    with pytest.raises(ConfigError, match="needs 6"):
        sl.merged_config(base, None, {"robot.photo_pose": [1, 2, 3]})


# ---- webcam points -----------------------------------------------------------------
def synthetic_row(n=17, pos_gap=None):
    """Dark table, 17 ivory tile faces getting wider to the right (perspective), red symbols."""
    img = np.full((1080, 1920, 3), (40, 70, 30), np.uint8)
    centres, x = [], 120.0
    for k in range(n):
        w = 60 + 1.5 * k
        h = int(1.33 * w)
        x0, y0 = int(x), 540 - h // 2
        cv2.rectangle(img, (x0, y0), (x0 + int(w), y0 + h), (200, 230, 240), -1)
        cv2.circle(img, (x0 + int(w) // 2, 540), int(w) // 5, (30, 30, 200), -1)
        centres.append((x0 + int(w) / 2.0, y0 + h / 2.0))
        x += w + (pos_gap or 0.45 * w)
    return img, centres


def test_auto_finds_17_points_in_order():
    img, centres = synthetic_row()
    pts = rp.find_row_points(img, "left", 70, 140)
    assert len(pts) == 17
    for (u, v), (cu, cv_) in zip(pts, centres):
        assert abs(u - cu) <= 1.5 and abs(v - cv_) <= 1.5
    right = rp.find_row_points(img, "right", 70, 140)
    assert right == pts[::-1]


def test_auto_refuses_16_tiles_or_merged_tiles():
    img, _ = synthetic_row(n=16)
    with pytest.raises(rp.RowPointsError, match="found 16"):
        rp.find_row_points(img, "left", 70, 140)
    img, _ = synthetic_row()
    cv2.rectangle(img, (0, 0), (60, 80), (200, 230, 240), -1)      # stray white thing, off band
    assert len(rp.find_row_points(img, "left", 70, 140)) == 17


def test_click_collector_and_point_check():
    col = rp.ClickCollector((1920, 1080))
    for k in range(18):
        col.click(100 + 50 * k, 500)
    assert col.done and len(col.points) == 17                     # 18th click ignored
    col.undo()
    assert not col.done
    col.click(950, 500)
    assert len(col.result()) == 17
    with pytest.raises(rp.RowPointsError, match="not in order"):
        rp.check_points([(100 + 50 * k, 500) for k in range(16)] + [(10, 500)], (1920, 1080))
    with pytest.raises(rp.RowPointsError, match="outside"):
        rp.check_points([(100 + 50 * k, 500) for k in range(16)] + [(5000, 500)], (1920, 1080))


def test_reuse_keeps_the_row_for_a_new_day_after_one_check(tmp_path, capsys):
    _, f = teach(tmp_path, today="2026-12-02")
    img, _ = synthetic_row()
    path = str(tmp_path / "row_17.png")
    cv2.imwrite(path, img)
    assert session_setup.main(["--file", f, "--today", "2026-12-02", "columns", "--image", path,
                               "--pos1", "right"]) == 0
    with pytest.raises(sl.SessionError):                             # 12/02 file is old on 12/03
        sl.load(f, on_date="2026-12-03")
    # same day: nothing to reuse
    assert session_setup.main(["--file", f, "--today", "2026-12-02", "reuse", "9",
                               "252.76", "462.5"]) == 1
    assert "already from today" in capsys.readouterr().err
    # guide moved 2.5 mm: refused, file unchanged
    assert session_setup.main(["--file", f, "--today", "2026-12-03", "reuse", "9",
                               "255.26", "462.5"]) == 1
    assert "the guide moved" in capsys.readouterr().err
    assert sl.load(f, require_today=False)["date"] == "2026-12-02"
    # within 2 mm: today's file with the same row, webcam points cleared, check recorded
    assert session_setup.main(["--file", f, "--today", "2026-12-03", "reuse", "9",
                               "253.76", "463.5"]) == 0
    out = capsys.readouterr().out
    assert "reused the 2026-12-02 row" in out and "difference 1.41 mm" in out
    data = sl.load(f, on_date="2026-12-03")
    assert data["tile1_xy"] == T1 and data["tile17_xy"] == T17
    assert data["reused_from"] == "2026-12-02" and data["webcam"] is None
    assert data["checks"]["9"]["diff_mm"] == pytest.approx(1.41, abs=0.01)
    assert list((tmp_path / "data" / "lab_1203").glob("session_layout_*.json"))


def test_columns_tool_stores_points_and_draws_them(tmp_path):
    _, f = teach(tmp_path)
    img, _ = synthetic_row()
    path = str(tmp_path / "row_17.png")
    cv2.imwrite(path, img)
    assert session_setup.main(["--file", f, "--today", "2026-12-03", "columns", "--image", path,
                               "--pos1", "right"]) == 0
    cam = sl.load(f, on_date="2026-12-03")["webcam"]
    assert cam["method"] == "auto" and cam["pos1_side"] == "right"
    assert cam["points_px"][0][0] > cam["points_px"][-1][0]
    assert (tmp_path / "row_17_positions.png").exists()
    assert "face_geometry" in cam


def paper_row():
    """17 ivory faces standing on white guide paper (as on the table), perspective sizes."""
    img = np.full((1080, 1920, 3), (40, 36, 34), np.uint8)
    pts, hs = [], []
    for k in range(17):
        w = 80 - 0.6 * k
        h = 1.4 * w
        u, v = 100 + 105 * k, 560 - 2 * k
        cv2.rectangle(img, (int(u - 60), int(v + h / 2)), (int(u + 60), int(v + h / 2 + 50)),
                      (250, 250, 250), -1)
        cv2.rectangle(img, (int(u - w / 2), int(v - h / 2)), (int(u + w / 2), int(v + h / 2)),
                      (180, 205, 215), -1)
        cv2.line(img, (int(u - w / 2), int(v + h / 2)), (int(u + w / 2), int(v + h / 2)),
                 (90, 90, 90), 1)
        cv2.circle(img, (int(u), int(v)), int(w / 5), (30, 30, 200), -1)
        pts.append([u, v])
        hs.append(h)
    return img, pts, hs


def run_columns(tmp_path, img, pts):
    _, f = teach(tmp_path)
    path = str(tmp_path / "row.png")
    cv2.imwrite(path, img)
    import vision.row_points as rpm
    old = rpm.find_row_points
    rpm.find_row_points = lambda *a, **k: pts
    try:
        rc = session_setup.main(["--file", f, "--today", "2026-12-03", "columns", "--image",
                                 path, "--pos1", "left"])
    finally:
        rpm.find_row_points = old
    return rc, f


def test_columns_stores_the_face_geometry_for_the_reads(tmp_path):
    img, pts, hs = paper_row()
    rc, f = run_columns(tmp_path, img, pts)
    assert rc == 0
    from vision.face_geometry import FaceGeometry
    geo = FaceGeometry.from_dict(sl.load(f, on_date="2026-12-03")["webcam"]["face_geometry"])
    assert abs(geo.height(0) - hs[0]) < 3 and abs(geo.height(16) - hs[16]) < 3
    assert geo.size_px == (1920, 1080)


def test_columns_refuses_an_image_without_tile_faces_and_saves_nothing(tmp_path, capsys):
    img = np.random.default_rng(3).integers(0, 255, (1080, 1920, 3), dtype=np.uint8)
    rc, f = run_columns(tmp_path, img, paper_row()[1])
    assert rc == 1
    assert "tile faces not found" in capsys.readouterr().err
    assert sl.load(f, on_date="2026-12-03")["webcam"] is None


def test_session_file_rejects_a_broken_face_geometry():
    from tests import synth
    d = synth.session()
    sl.validate(copy.deepcopy(d))
    for change in ({"widths": [1.0] * 16}, {"top": [1.0]}, {"size_px": [1280, 720]},
                   {"centres": [[0, 0]] * 3}):
        bad = copy.deepcopy(d)
        bad["webcam"]["face_geometry"].update(change)
        with pytest.raises(sl.SessionError):
            sl.validate(bad)


# ---- zones ---------------------------------------------------------------------------
def test_zones_follow_q5():
    z = CenterZones(Config.load(DEFAULT_PATH))
    assert z.seat_at(413.6, 326.7) == "robot"            # robot zone centroid
    assert z.seat_at(566.9, 173.3) == "across"           # 對家 centroid
    assert z.seat_at(580.3, 340.0) == "left"             # 上家, the robot's left
    assert z.seat_at(400.3, 160.0) == "right"            # 下家
    assert z.seat_at(100.0, 100.0) is None
    for x, y in Config.load(DEFAULT_PATH).get("pick.release_spots_xy", list):
        assert z.seat_at(x, y) == "robot"
    c = z.counts([(413.6, 326.7), (566.9, 173.3), (566.9, 173.3), (0.0, 0.0)])
    assert c == {"left": 0, "across": 2, "right": 0, "robot": 1, None: 1}


def test_zone_seats_is_a_one_line_change_and_is_checked():
    d = json.load(open(DEFAULT_PATH, encoding="utf-8"))
    d2 = copy.deepcopy(d)
    d2["layout"]["zone_seats"].update(out_045="right", out_225="left")
    z = CenterZones(Config(d2, "t"))
    assert z.seat_at(580.3, 340.0) == "right"
    d3 = copy.deepcopy(d)
    d3["layout"]["zone_seats"]["out_045"] = "robot"
    with pytest.raises(ConfigError, match="exactly once"):
        CenterZones(Config(d3, "t"))
    d4 = copy.deepcopy(d)
    d4["layout"]["center_zones"]["out_045"] = [[600.0, 250.0], [510.26, 500.0], [240.26, 230.0]]
    with pytest.raises(ConfigError, match="overlap"):
        CenterZones(Config(d4, "t"))


def test_dryrun_example_has_the_same_zones_and_spots():
    ex = Config.load(dryrun.DEFAULT_CONFIG)
    sh = Config.load(DEFAULT_PATH)
    for key in ("layout.center_zones", "layout.zone_seats", "pick.release_spots_xy"):
        assert ex.get(key) == sh.get(key), key


# ---- placement guide -------------------------------------------------------------------
def test_guide_boxes_are_1_to_1_and_each_box_is_on_one_sheet():
    boxes = []
    for i, (s0, s1, x0) in enumerate(guide.sheets()):
        assert x0 + (s1 - s0) <= guide.PAGE_W - 8.0                  # fits on A4 landscape
        for op in guide.page_ops(i):
            if op[0] == "rect":
                x, y, w, h = op[1:]
                assert (w, h) == (24.73, 19.12)
                boxes.append(s0 + (x - x0) + w / 2)                   # back to row coordinate
    assert len(boxes) == 17
    assert np.allclose(np.diff(sorted(boxes)), 35.80)
    assert sorted(boxes)[0] == pytest.approx(0.0, abs=1e-9)


def test_guide_pdf_is_valid_and_in_millimetres(tmp_path):
    out = tmp_path / "g.pdf"
    assert guide.main(["--spaced", "--out", str(out)]) == 0
    assert guide.main(["--out", str(tmp_path / "a.pdf")]) == 0
    assert (tmp_path / "a.pdf").read_bytes().count(b"/Type /Page ") == 2     # guide A
    data = out.read_bytes()
    assert data.startswith(b"%PDF-1.4") and data.rstrip().endswith(b"%%EOF")
    assert data.count(b"/Type /Page ") == 3
    assert b"/MediaBox [0 0 841.890 595.276]" in data                # A4 landscape in pt
    assert b"2.834646 0 0 2.834646 0 0 cm" in data                   # 1 unit = 1 mm
    assert data.count(b"re S") == 17
    assert b"24.730 19.120 re S" in data
    assert b"100 mm" in data and b"%%" not in data.replace(b"%%EOF", b"")
    # xref offsets point at the objects
    xref = int(data.rsplit(b"startxref\n", 1)[1].split(b"\n")[0])
    assert data[xref:xref + 4] == b"xref"


# ---- method B: the row is fixed, written automatically (12/04) --------------------
MB1, MB17 = [457.65, 678.37], [48.02, 278.2]


def test_config_holds_the_method_b_row():
    """The example config keeps the spaced row; the shipped config holds the touching row
    (12/08), 16 x 24.71 mm long."""
    ex = Config.load(dryrun.DEFAULT_CONFIG)
    assert ex.get("layout.method_b_tile1_xy", list) == MB1
    assert ex.get("layout.method_b_tile17_xy", list) == MB17
    assert ex.get("layout.touching", bool) is False and ex.get("layout.pitch_mm", float) == 35.8
    cfg = Config.load(DEFAULT_PATH)
    assert cfg.get("layout.touching", bool) is True and cfg.get("layout.pitch_mm", float) == 24.7
    d = math.dist(cfg.get("layout.method_b_tile1_xy", list),
                  cfg.get("layout.method_b_tile17_xy", list))
    assert abs(d - 16 * 24.7) < 0.05
    # not under the old names: robot/actions.py would use those without the today check
    with pytest.raises(ConfigError):
        Config.load(DEFAULT_PATH).get("layout.tile1_xy")


def test_auto_writes_todays_row_from_the_config_and_keeps_it(tmp_path, capsys):
    f = str(tmp_path / "session_layout.json")
    run = lambda *a, today="2026-12-07": session_setup.main(  # noqa: E731
        ["--file", f, "--today", today, "auto", *a])
    assert run() == 0
    data = sl.load(f, on_date="2026-12-07")
    assert data["tile1_xy"] == MB1 and data["tile17_xy"] == MB17
    assert "method B" in data["taught_by"] and data["webcam"] is None
    assert abs(sl.pitch(data) - 35.79) < 0.02                  # 572.7 mm / 16
    data["webcam"] = {"points_px": [[100.0 * k, 500.0] for k in range(17)],
                      "size_px": [1920, 1080], "date": "2026-12-07"}
    sl.save(data, f, keep_copy=False)
    assert run() == 0                                           # same day: nothing changed
    assert sl.load(f, on_date="2026-12-07")["webcam"] is not None
    assert "nothing changed" in capsys.readouterr().out
    assert run("--replace") == 0                                # rewritten, webcam cleared
    assert sl.load(f, on_date="2026-12-07")["webcam"] is None
    assert run(today="2026-12-10") == 0                         # new day: new file
    assert sl.load(f, on_date="2026-12-10")["date"] == "2026-12-10"


def test_columns_alone_writes_todays_row_and_the_webcam_points(tmp_path, capsys):
    """The teammates run only columns: no session file -> row from the config first."""
    img, pts, _ = paper_row()
    f = str(tmp_path / "session_layout.json")
    path = str(tmp_path / "row.png")
    cv2.imwrite(path, img)
    import vision.row_points as rpm
    old = rpm.find_row_points
    rpm.find_row_points = lambda *a, **k: pts
    try:
        argv = ["--file", f, "--today", "2026-12-07", "columns", "--image", path, "--pos1", "left"]
        assert session_setup.main(argv) == 0
        data = sl.load(f, on_date="2026-12-07")
        assert data["tile1_xy"] == MB1 and data["webcam"]["date"] == "2026-12-07"
        assert "method-B numbers" in capsys.readouterr().out
        # next session: yesterday's file -> new row for today, yesterday's webcam points gone
        assert session_setup.main(argv[:3] + ["2026-12-08"] + argv[4:]) == 0
        data = sl.load(f, on_date="2026-12-08")
        assert data["webcam"]["date"] == "2026-12-08"
        # a row taught by hand today is kept (columns does not overwrite it)
        assert teach(tmp_path, "--replace", today="2026-12-08")[0] == 0
        assert session_setup.main(argv[:3] + ["2026-12-08"] + argv[4:]) == 0
        assert sl.load(f, on_date="2026-12-08")["tile1_xy"] == T1
    finally:
        rpm.find_row_points = old


def test_webcam_points_must_be_from_the_day_of_the_row(tmp_path):
    f = str(tmp_path / "s.json")
    assert session_setup.main(["--file", f, "--today", "2026-12-07", "auto"]) == 0
    data = sl.load(f, on_date="2026-12-07")
    data["webcam"] = {"points_px": [[100.0 * k, 500.0] for k in range(17)],
                      "size_px": [1920, 1080], "date": "2026-12-03"}
    with pytest.raises(sl.SessionError, match="webcam points are from 2026-12-03"):
        sl.validate(data)
    # a real run still refuses yesterday's file
    with pytest.raises(sl.SessionError, match="not from today"):
        sl.load(f, require_today=True, on_date="2026-12-08")


# ---- touching row (12/08) ---------------------------------------------------------
def test_teach_and_auto_use_layout_pitch_mm_of_the_shipped_config(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(session_setup, "DEFAULT_PATH", DEFAULT_PATH)    # touching config
    cfg = Config.load(DEFAULT_PATH)
    t1, t17 = cfg.get("layout.method_b_tile1_xy", list), cfg.get("layout.method_b_tile17_xy", list)
    f = str(tmp_path / "s.json")
    assert session_setup.main(["--file", f, "--today", "2026-12-10", "auto"]) == 0
    data = sl.load(f, on_date="2026-12-10")
    assert data["pitch_mm"] == 24.7 and abs(sl.pitch(data) - 24.7) < 0.01
    assert "16 x layout.pitch_mm = 395.2" in capsys.readouterr().out
    rc, _ = teach(tmp_path, "--replace", today="2026-12-10", t1=t1, t17=t17)
    assert rc == 0
    rc, _ = teach(tmp_path, "--replace", today="2026-12-10")          # the old 572.8 mm row
    assert rc == 1 and "16 x layout.pitch_mm 24.70 = 395.2" in capsys.readouterr().err
    with pytest.raises(sl.SessionError, match="positive"):
        sl.new_layout(t1, t17, None)
    cfg_missing = Config({k: v for k, v in cfg._data.items() if k != "layout"}, "x")
    with pytest.raises(ConfigError):
        sl.method_b_layout(cfg_missing)


def test_guide_a_start_end_and_arm_crosses():
    """Touching guide: START / END 17 x 24.70 mm apart, crosses at tiles 1, 9, 17
    16 x 24.70 = 395.2 mm apart (= the config's method-B points), 2 A4 sheets."""
    starts, crosses = [], []
    for i, (s0, s1, x0) in enumerate(guide.sheets_a()):
        assert x0 + (s1 - s0) <= guide.PAGE_W - 8.0
        ops = guide.page_ops_a(i)
        for j, op in enumerate(ops):
            if op[0] == "line" and op[1] == op[3] and \
                    op[4] - op[2] == pytest.approx(guide.TILE_T + 20.0):         # START / END
                starts.append(s0 + op[1] - x0)
            if op[0] == "line" and op[2] == op[4] and op[3] - op[1] == 8.0:      # cross arm
                crosses.append(s0 + (op[1] + 4.0) - x0)
    starts = sorted(set(round(v, 6) for v in starts if -20 < v < 430))
    assert len(starts) == 2 and starts[1] - starts[0] == pytest.approx(17 * 24.70)
    assert sorted(crosses) == pytest.approx([0.0, 8 * 24.70, 16 * 24.70])
    cfg = Config.load(DEFAULT_PATH)
    d = math.dist(cfg.get("layout.method_b_tile1_xy", list),
                  cfg.get("layout.method_b_tile17_xy", list))
    assert d == pytest.approx(16 * guide.PITCH_A, abs=0.05)
    assert guide.PITCH_A == cfg.get("layout.pitch_mm", float)


def test_shipped_row_passes_the_reach_check_and_box_17_does_not():
    from robot.actions import row_reach_problems
    cfg = Config.load(DEFAULT_PATH)
    reach = cfg.get_vector("robot.row_reach_mm", 2)
    row = sl.positions(sl.method_b_layout(cfg))
    assert row_reach_problems(row, reach) == []
    r = [math.hypot(*p) for p in row]
    assert 357 < min(r) < 359 and 731 < max(r) < 733             # near / far end (12/08)
    old17 = [48.02, 278.2]                                        # stopped at Z 123.6-124.4
    assert "too close" in row_reach_problems([old17], reach)[0]
