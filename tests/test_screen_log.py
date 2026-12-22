"""12/09: nothing the programs print has to be copied into the record sheet. Every
tool run leaves a JSON file in data/lab_MMDD/ with the screen text (common/screen_log.py),
also for status, check, dry runs and stops; refused accuracy inputs and the camera looks of
pick / push are logged; app.main logs a stop before the game."""
import json
import os
import sys

import pytest

from common import session_layout as sl
from common.screen_log import Screen

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAM = os.path.join(ROOT, "data", "lab_1207", "camera")
WEB = os.path.join(ROOT, "data", "lab_1207", "webcam")
PHOTO = [419.39, 179.79, 682.27, -179.99, 0.0, 135.0]
need_images = pytest.mark.skipif(not os.path.exists(os.path.join(CAM, "top_touch_45.png")),
                                 reason="12/07 images missing")


def _records(tmp_path, prefix):
    out = sorted((tmp_path / "data").rglob(prefix + "*.json"))
    return [json.loads(p.read_text(encoding="utf-8")) for p in out]


def test_screen_copies_stdout_and_stderr_and_restores_them(capsys):
    before = sys.stdout
    with Screen() as scr:
        print("line 1")
        print("STOP: x", file=sys.stderr)
        sys.stdout.write("part")
    assert sys.stdout is before
    assert scr.lines == ["line 1", "STOP: x", "part"]
    out = capsys.readouterr()
    assert "line 1" in out.out and "STOP: x" in out.err          # the terminal still shows it


@pytest.fixture
def rc_lab(tmp_path, monkeypatch):
    monkeypatch.setattr(sl, "DATA_ROOT", str(tmp_path / "data"))
    lv = tmp_path / "lab_values.json"
    lv.write_text(json.dumps({"values": {"robot.photo_pose": PHOTO}, "history": []}))
    return tmp_path, ["--dry-run", "--lab-values", str(lv), "--session",
                      str(tmp_path / "session_layout.json")]


def test_row_cam_status_is_saved_with_its_three_lines(rc_lab, capsys):
    from tools import row_cam
    tmp_path, base = rc_lab
    assert row_cam.main(base + ["status"]) == 0
    rec = _records(tmp_path, "row_cam_status")[-1]
    text = "\n".join(rec["screen"])
    for start in ("mode (layout.source):", "calibration:", "camera picks / pushes:"):
        assert start in text


@need_images
def test_row_cam_place_record_has_the_screen_and_a_stop_is_saved(rc_lab, capsys):
    from tools import row_cam
    tmp_path, base = rc_lab
    assert row_cam.main(base + ["--top-image", os.path.join(CAM, "top_touch_45.png"),
                                "--webcam-image", os.path.join(WEB, "touch_1.png"),
                                "place"]) == 0
    rec = _records(tmp_path, "row_cam_place")[-1]
    assert any(l.startswith("OK: the row is placed") for l in rec["screen"])
    assert rec["looks"][-1]["detail"]["fails"] == []
    # no top image: the camera stops before the record of the command -> still saved
    assert row_cam.main(base + ["place"]) == 1
    rec = _records(tmp_path, "row_cam_place")[-1]
    assert rec["error"] and any("STOP" in l for l in rec["screen"])


def test_refused_accuracy_inputs_are_logged(monkeypatch, capsys):
    from tools import row_cam
    typed = iter(["1 2", "300 300 145", "10.02 10 145", "10.4 10 145"])
    monkeypatch.setattr(row_cam, "ask", lambda p: next(typed))
    log = []
    assert row_cam.read_xyz("tile 5  X Y Z: ", (10.0, 10.0), 25.0, 100.0, 300.0, log.append) \
        == (10.4, 10.0, 145.0)
    # the camera's own numbers measure nothing (12/10: all five points were copied)
    assert [e["typed"] for e in log] == ["1 2", "300 300 145", "10.02 10 145"]
    assert "camera's own numbers" in log[2]["why"]
    assert log[1]["prompt"].startswith("tile 5") and "mm from where the camera" in log[1]["why"]
    typed2 = iter(["40 0", "1.5 -2"])
    monkeypatch.setattr(row_cam, "ask", lambda p: next(typed2))
    log = []
    assert row_cam.read_offset("tile 13  ALONG ACROSS: ", 25.0, log.append) == (1.5, -2.0)
    assert log[0]["typed"] == "40 0" and "more than 25 mm" in log[0]["why"]


@pytest.fixture
def pt_lab(tmp_path, monkeypatch):
    from common.config import DEFAULT_PATH, Config
    monkeypatch.setattr(sl, "DATA_ROOT", str(tmp_path / "data"))
    sess = str(tmp_path / "session_layout.json")
    sl.save(sl.method_b_layout(Config.load(DEFAULT_PATH)), sess, keep_copy=False)
    lv = tmp_path / "lab_values.json"
    lv.write_text(json.dumps({"values": {"robot.photo_pose": PHOTO,
                                         "layout.source": "coordinates"}, "history": []}))
    return tmp_path, ["--session", sess, "--lab-values", str(lv)]


def test_pick_test_check_and_dry_runs_are_saved(pt_lab, capsys):
    from tools import pick_test
    tmp_path, base = pt_lab
    assert pick_test.main(base + ["check"]) == 0
    rec = _records(tmp_path, "pick_test_check")[-1]
    text = "\n".join(rec["screen"])
    assert "min_release_z" in text and "OK: every pick" in text and rec["exit_code"] == 0
    assert pick_test.main(base + ["--dry-run", "pick", "--pos", "9", "--spot", "1"]) == 0
    rec = _records(tmp_path, "pick_test_pick_dry")[-1]
    assert any(l.startswith("hand-row positions:") for l in rec["screen"])
    # a STOP before anything moves is saved too
    assert pick_test.main(base + ["--dry-run", "move", "400", "300", "150", "180", "0",
                                  "135"]) == 1
    rec = _records(tmp_path, "pick_test_move_dry")[-1]
    assert "below safe_z" in rec["error"] and any(l.startswith("STOP") for l in rec["screen"])


@need_images
def test_pick_test_camera_dry_run_logs_the_looks_and_a_stop(pt_lab, capsys,
                                                            before_accuracy_test):
    from tools import pick_test
    tmp_path, base = pt_lab
    lv = base[base.index("--lab-values") + 1]
    d = json.load(open(lv))
    d["values"]["layout.source"] = "camera"
    json.dump(d, open(lv, "w"))
    # camera mode before the accuracy test: STOP (gate) -> saved with the reason
    code = pick_test.main(base + ["--dry-run", "--top-image",
                                  os.path.join(CAM, "top_touch_45.png"),
                                  "pick", "--pos", "9", "--spot", "1"])
    rec = _records(tmp_path, "pick_test_pick_dry")[-1]
    assert code == 1 and "accuracy test" in rec["error"]
    assert any(l.startswith("STOP") for l in rec["screen"])


def test_app_main_logs_a_stop_before_the_game(tmp_path, monkeypatch, capsys):
    from app import main as app_main
    monkeypatch.setattr(sl, "DATA_ROOT", str(tmp_path / "data"))
    code = app_main.main(["--config", str(tmp_path / "missing.json"), "--session",
                          str(tmp_path / "s.json"), "--lab-values", str(tmp_path / "lv.json")])
    assert code == 1
    log = next((tmp_path / "data").rglob("game_*.jsonl")).read_text(encoding="utf-8")
    assert '"event": "stop_before_game"' in log
