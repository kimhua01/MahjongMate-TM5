"""tools/pick_test.py: one pick-and-tilt discard, dry run first, YES to move, JSON result."""
import json
import os
import re

import pytest

from common import session_layout as sl
from robot import dryrun
from tools import pick_test

T1, T17 = [455.26, 665.0], [50.26, 260.0]          # spaced 11/26 row (example config)


def shipped_row():
    """Today's row of the shipped config (touching since 12/08)."""
    from common.config import DEFAULT_PATH, Config
    return sl.method_b_layout(Config.load(DEFAULT_PATH))
LINE_OR_PTP = re.compile(r'^(PTP|Line)\("(CPP|CAR)",([-\d., ]+),\d+,\d+,0,false\)$')


@pytest.fixture
def lab(tmp_path, monkeypatch):
    """Today's session file, a real-looking config (dry_run_only false), data/ in tmp."""
    monkeypatch.setattr(sl, "DATA_ROOT", str(tmp_path / "data"))
    sess = str(tmp_path / "session_layout.json")
    sl.save(sl.new_layout(T1, T17, sl.SPACED_PITCH_MM), sess, keep_copy=False)
    with open(dryrun.DEFAULT_CONFIG, encoding="utf-8") as fp:
        d = json.load(fp)
    d["robot"]["dry_run_only"] = False
    real = tmp_path / "real.json"
    real.write_text(json.dumps(d), encoding="utf-8")
    base = ["--session", sess, "--lab-values", str(tmp_path / "lab_values.json")]
    return dict(tmp=tmp_path, sess=sess, real=base + ["--config", str(real)],
                example=base + ["--config", dryrun.DEFAULT_CONFIG])


def scripts(text):
    return [l[len("[script] "):] for l in text.splitlines() if l.startswith("[script] ")]


def test_dry_run_prints_the_plan_with_lines_near_the_tiles(lab, capsys):
    assert pick_test.main(lab["example"] + ["--dry-run", "pick", "--pos", "9", "--spot", "2"]) == 0
    out = capsys.readouterr().out
    lines = scripts(out)
    assert len(lines) == 10 and "13 commands" in out
    for s in lines:
        kind, _, nums = LINE_OR_PTP.match(s).groups()
        z = float(nums.split(",")[2])
        if kind == "PTP":
            assert z >= 250.0                         # FAKE safe_z of the example config
    assert out.count("[gripper]") == 3


def test_real_pick_refuses_an_old_session_file(lab, capsys, monkeypatch):
    data = sl.load(lab["sess"])
    data["date"] = "2026-11-26"
    sl.save(data, lab["sess"], keep_copy=False)
    monkeypatch.setattr(pick_test, "LabRos", None)              # ROS must not even start
    assert pick_test.main(lab["real"] + ["pick", "--pos", "9", "--spot", "1"]) == 1
    assert "not from today" in capsys.readouterr().err
    # a dry run still works with the old file
    assert pick_test.main(lab["real"] + ["--dry-run", "pick", "--pos", "9", "--spot", "1"]) == 0


def test_real_pick_refuses_the_fake_config_and_a_missing_session(lab, capsys, monkeypatch):
    monkeypatch.setattr(pick_test, "LabRos", None)
    assert pick_test.main(lab["example"] + ["pick", "--pos", "9", "--spot", "1"]) == 1
    assert "dry_run_only" in capsys.readouterr().err
    os.remove(lab["sess"])
    assert pick_test.main(lab["real"] + ["pick", "--pos", "9", "--spot", "1"]) == 1
    assert "not found" in capsys.readouterr().err


def test_no_yes_no_motion(lab, monkeypatch, capsys):
    monkeypatch.setattr(pick_test, "LabRos", None)
    monkeypatch.setattr("builtins.input", lambda q="": "yes")    # lower case is not YES
    assert pick_test.main(lab["real"] + ["pick", "--pos", "9", "--spot", "1"]) == 1
    assert "Not started" in capsys.readouterr().out


def only_yes(monkeypatch):
    """The only prompt is the YES (any other one fails the test); returns what was asked."""
    from app import attention
    asked = []

    def reply(q=""):
        asked.append(q)
        assert q == "Type YES to start: "
        return "YES"
    monkeypatch.setattr("builtins.input", reply)
    monkeypatch.setattr(attention, "flush_stdin", lambda: asked.append("flush"))
    return asked


class FakeRos:
    sent, io = [], []
    node, topics = None, {}                 # no driver feedback: speed check only warns

    def __init__(self, rec, wait_s):
        self.rec = rec
        FakeRos.sent, FakeRos.io = [], []

    def send(self, script):
        FakeRos.sent.append(script)

    def set_io(self, state):
        FakeRos.io.append(state)

    def spin(self, seconds):
        pass

    def wait_tag(self, *a):
        return (0.1, "fake")

    def close(self):
        pass


def test_yes_runs_exactly_the_dry_run_plan_and_asks_nothing_else(lab, monkeypatch, capsys):
    assert pick_test.main(lab["real"] + ["--dry-run", "pick", "--pos", "1", "--spot", "3"]) == 0
    plan = scripts(capsys.readouterr().out)
    asked = only_yes(monkeypatch)
    monkeypatch.setattr(pick_test, "LabRos", FakeRos)
    assert pick_test.main(lab["real"] + ["pick", "--pos", "1", "--spot", "3"]) == 0
    out = capsys.readouterr().out
    assert asked == ["flush", "Type YES to start: "]             # early keys thrown away first
    assert out.count("等你們回答") == 1 and "record sheet" in out
    assert FakeRos.sent == plan
    assert FakeRos.io == [0.0, 1.0, 0.0]                         # open, close, open
    files = list((lab["tmp"] / "data").rglob("pick_test_[0-9]*.json"))
    assert len(files) == 1
    res = json.loads(files[0].read_text(encoding="utf-8"))
    assert res["pos"] == 1 and res["spot"] == 3 and res["error"] is None
    assert "answers" not in res and res["session"]["tile1_xy"] == T1
    assert not [e for e in res["attention"] if e["event"] in ("attention_clap",
                                                              "attention_sound")]
    assert res["grip_shift_mm"] == 0.0
    assert res["values"]["release_spots_xy"][2] == [441.9, 355.0]


def test_tile_17_is_gripped_3_mm_toward_the_free_end(lab, monkeypatch, capsys):
    """12/11: always in pick_test at tile 17; the other tiles as before."""
    import math
    d = math.dist(T1, T17)
    u = ((T17[0] - T1[0]) / d, (T17[1] - T1[1]) / d)
    for pos, shift in ((17, 3.0), (16, 0.0), (9, 0.0), (1, 0.0)):
        assert pick_test.main(lab["real"] + ["--dry-run", "pick", "--pos", str(pos),
                                             "--spot", "1"]) == 0
        out = capsys.readouterr().out
        assert ("grip shifted +3.0 mm" in out) is (pos == 17)
        x, y = (float(v) for v in LINE_OR_PTP.match(scripts(out)[0]).group(3).split(",")[:2])
        c = [T1[i] + (pos - 1) * d / 16 * u[i] for i in (0, 1)]
        assert (x - c[0]) * u[0] + (y - c[1]) * u[1] == pytest.approx(shift, abs=0.02)
    plan = scripts(out)                                          # the real run: the same plan
    only_yes(monkeypatch)
    monkeypatch.setattr(pick_test, "LabRos", FakeRos)
    assert pick_test.main(lab["real"] + ["--dry-run", "pick", "--pos", "17", "--spot", "1"]) == 0
    plan = scripts(capsys.readouterr().out)
    assert pick_test.main(lab["real"] + ["pick", "--pos", "17", "--spot", "1"]) == 0
    assert FakeRos.sent == plan


def test_ctrl_c_during_the_motion_still_saves_the_record(lab, monkeypatch, capsys):
    """12/10: Ctrl+C at the questions lost the record; now the record is always written."""
    class Stopped(FakeRos):
        def set_io(self, state):
            raise KeyboardInterrupt
    only_yes(monkeypatch)
    monkeypatch.setattr(pick_test, "LabRos", Stopped)
    assert pick_test.main(lab["real"] + ["pick", "--pos", "9", "--spot", "1"]) == 2
    res = json.loads(next((lab["tmp"] / "data").rglob("pick_test_[0-9]*.json")).read_text())
    assert res["error"] == "stopped with Ctrl+C" and res["plan"] and res["events"]


def test_an_error_during_the_motion_is_recorded(lab, monkeypatch):
    class Broken(FakeRos):
        def set_io(self, state):
            if state == 1.0:
                raise RuntimeError("set_io failed")
            FakeRos.io.append(state)
    only_yes(monkeypatch)
    monkeypatch.setattr(pick_test, "LabRos", Broken)
    assert pick_test.main(lab["real"] + ["pick", "--pos", "9", "--spot", "1"]) == 2
    res = json.loads(next((lab["tmp"] / "data").rglob("pick_test_[0-9]*.json")).read_text())
    assert "set_io failed" in res["error"]
    assert len(FakeRos.sent) == 3                                # stopped before lifting


def test_set_stores_lab_values_and_says_what_is_missing(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sl, "DATA_ROOT", str(tmp_path / "data"))
    sess = str(tmp_path / "s.json")
    sl.save(shipped_row(), sess, keep_copy=False)
    lv = str(tmp_path / "lab_values.json")
    argv = ["--session", sess, "--lab-values", lv, "set"]
    assert pick_test.main(argv + ["robot.finger_length_mm", "30.5"]) == 0
    out = capsys.readouterr().out
    assert "pick values complete" in out          # every value is in the shipped config (12/11)
    assert pick_test.main(argv + ["pick.grip_rz", "135"]) == 0
    assert pick_test.main(argv + ["robot.photo_pose", "400", "300", "600", "-180", "0", "135"]) == 0
    out = capsys.readouterr().out
    assert "pick values complete: lowest release_z 129.0" in out
    data = json.loads(open(lv, encoding="utf-8").read())
    assert data["values"]["robot.finger_length_mm"] == 30.5 and len(data["history"]) == 3
    assert len(list((tmp_path / "data").rglob("lab_values_*.json"))) == 3
    assert pick_test.main(argv + ["robot.photo_pose", "1", "2"]) == 1
    with pytest.raises(SystemExit):
        pick_test.main(argv + ["robot.safe_z", "100"])           # not a lab key


def test_finger_length_rule_tells_the_grip_height(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sl, "DATA_ROOT", str(tmp_path / "data"))
    sess = str(tmp_path / "s.json")
    sl.save(shipped_row(), sess, keep_copy=False)
    argv = ["--session", sess, "--lab-values", str(tmp_path / "lv.json"), "set"]
    pick_test.main(argv + ["pick.grip_rz", "135"])
    pick_test.main(argv + ["robot.photo_pose", "400", "300", "600", "-180", "0", "135"])
    pick_test.main(argv + ["robot.finger_length_mm", "18"])
    out = capsys.readouterr().out
    assert "use pick.grip_height_mm = 19.8" in out               # 32.8 + 5 - 18 (grip 18)


def test_tilt_flip_is_set_at_the_robot_and_shown_in_the_dry_run(lab, capsys):
    pick = ["--dry-run", "pick", "--pos", "9", "--spot", "1"]
    # default false (11/30): the teammates' orientation as written; the tile is held
    # face toward the table and lands face-up (11/26 video)
    assert pick_test.main(lab["example"] + pick) == 0
    out = capsys.readouterr().out
    assert "pick.tilt_flip false" in out and "toward the hand row" in out
    assert " 178.49, 44.98, 132.87" in out and "-178.49" not in out
    assert pick_test.main(lab["example"] + ["set", "pick.tilt_flip", "1"]) == 0
    assert "pick.tilt_flip true" in capsys.readouterr().out
    assert pick_test.main(lab["example"] + pick) == 0
    out = capsys.readouterr().out
    assert "pick.tilt_flip true" in out and "away from the hand row" in out
    assert "-178.49, -44.98, 132.87" in out
    lv = json.loads((lab["tmp"] / "lab_values.json").read_text(encoding="utf-8"))
    assert lv["values"]["pick.tilt_flip"] is True
    assert pick_test.main(lab["example"] + ["set", "pick.tilt_flip", "2"]) == 1
    assert "switch" in capsys.readouterr().err
    assert pick_test.main(lab["example"] + ["set", "pick.tilt_flip", "0"]) == 0
    assert pick_test.main(lab["example"] + pick) == 0
    assert "pick.tilt_flip false" in capsys.readouterr().out


def test_shipped_config_check_lists_the_lab_values(lab, capsys):
    argv = ["--session", lab["sess"], "--lab-values", str(lab["tmp"] / "none.json"), "check"]
    sl.save(shipped_row(), lab["sess"], keep_copy=False)
    assert pick_test.main(argv) == 0                    # nothing is missing any more (12/11)
    assert "lab values: none" in capsys.readouterr().out


def test_snap_and_move(lab, monkeypatch, capsys, tmp_path):
    assert pick_test.main(lab["real"] + ["--dry-run", "snap", "--name", "faceup_1"]) == 0
    assert "Vision_DoJob(job1)" in capsys.readouterr().out
    cam = tmp_path / "data" / os.path.basename(sl.data_dir()) / "camera"
    cam.mkdir(parents=True)
    (cam / "faceup_1.png").write_bytes(b"x")
    monkeypatch.setattr(pick_test, "Ros", None)
    assert pick_test.main(lab["real"] + ["snap", "--name", "faceup_1"]) == 1
    assert "exists" in capsys.readouterr().err
    # move: PTP only at or above safe_z, workspace checked
    assert pick_test.main(lab["real"] + ["--dry-run", "move", "400", "300", "600", "-180", "0",
                                         "135"]) == 0
    assert pick_test.main(lab["real"] + ["--dry-run", "move", "400", "300", "200", "-180", "0",
                                         "135"]) == 1
    assert "below safe_z" in capsys.readouterr().err


def test_wait_new_file(tmp_path):
    import time
    p = tmp_path / "latest.png"
    t0 = time.time()
    calls = []

    def spin(s):
        calls.append(s)
        if len(calls) == 2:
            p.write_bytes(b"12345")
    assert pick_test.wait_new_file(str(p), t0 - 0.01, 2.0, spin) is not None
    assert pick_test.wait_new_file(str(tmp_path / "none.png"), time.time(), 0.3,
                                   lambda s: time.sleep(0.05)) is None


def test_set_grip_rz_warns_at_once_when_it_is_the_wrong_way(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sl, "DATA_ROOT", str(tmp_path / "data"))
    sess = str(tmp_path / "s.json")
    sl.save(shipped_row(), sess, keep_copy=False)
    argv = ["--session", sess, "--lab-values", str(tmp_path / "lv.json"), "set"]
    assert pick_test.main(argv + ["pick.grip_rz", "135"]) == 0
    assert "WARNING" not in capsys.readouterr().out
    assert pick_test.main(argv + ["pick.grip_rz", "-45"]) == 0          # stored, but warned
    out = capsys.readouterr().out
    assert "WARNING: pick.grip_rz -45.0" in out and "RZ to use about 133." in out


# ---- speed steps, push and reveal (12/04) -----------------------------------------------
def test_speed_writes_a_whole_step_and_set_refuses_single_speed_values(lab, capsys):
    from common.config import Config
    assert pick_test.main(lab["example"] + ["speed", "1"]) == 0
    lv = json.loads((lab["tmp"] / "lab_values.json").read_text(encoding="utf-8"))
    step = json.load(open(dryrun.DEFAULT_CONFIG, encoding="utf-8"))["speed_steps"]["S1"]
    assert {k: lv["values"][k] for k in sl.SPEED_KEYS} == step
    assert isinstance(lv["values"]["robot.speed_pct"], int)
    assert all(h.get("note") == "speed step S1" for h in lv["history"])
    cfg = sl.merged_config(Config.load(dryrun.DEFAULT_CONFIG), None,
                           sl.load_lab_values(str(lab["tmp"] / "lab_values.json")))
    assert cfg.get("robot.speed_pct", int) == 30 and cfg.get("robot.line_speed_mm_s") == 80
    assert pick_test.main(lab["example"] + ["--dry-run", "pick", "--pos", "9", "--spot", "1"]) == 0
    out = capsys.readouterr().out
    assert ",30,200,0,false)" in out and ",80,200,0,false)" in out
    assert pick_test.main(lab["example"] + ["set", "robot.line_speed_mm_s", "500"]) == 1
    assert "whole speed step" in capsys.readouterr().err
    assert pick_test.main(lab["example"] + ["speed", "0"]) == 0
    lv = json.loads((lab["tmp"] / "lab_values.json").read_text(encoding="utf-8"))
    assert lv["values"]["robot.line_speed_mm_s"] == 40


def test_both_configs_hold_the_same_speed_steps():
    from common.config import DEFAULT_PATH
    real = json.load(open(DEFAULT_PATH, encoding="utf-8"))["speed_steps"]
    fake = json.load(open(dryrun.DEFAULT_CONFIG, encoding="utf-8"))["speed_steps"]
    assert {k: v for k, v in real.items() if k != "_comment"} == \
        {k: v for k, v in fake.items() if k != "_comment"}
    d = json.load(open(DEFAULT_PATH, encoding="utf-8"))
    for k, v in real["S1"].items():            # S1 = the start values of the config (12/11)
        sec, name = k.split(".")
        assert d[sec][name] == v, k
    for a, b in (("S0", "S1"), ("S1", "S2"), ("S2", "S3")):      # each step is faster
        assert real[b]["robot.line_speed_mm_s"] > real[a]["robot.line_speed_mm_s"]
        assert real[b]["robot.speed_pct"] > real[a]["robot.speed_pct"]
    assert [real["S%d" % k]["robot.speed_pct"] for k in (1, 2, 3)] == [30, 40, 50]
    assert real["S3"]["robot.line_speed_mm_s"] == 200
    assert real["S1"]["robot.blend_mm"] == 0             # no blending before step S2


def test_push_and_reveal_dry_run_then_yes_runs_the_same_plan(lab, monkeypatch, capsys):
    assert pick_test.main(lab["real"] + ["--dry-run", "push", "--pos", "9"]) == 0
    out = capsys.readouterr().out
    plan = scripts(out)
    assert "push direction 135.0 deg" in out and "fingertip down at" in out
    assert len(plan) == 7                       # photo, PTP above, down, through, back, up, photo
    asked = only_yes(monkeypatch)
    monkeypatch.setattr(pick_test, "LabRos", FakeRos)
    assert pick_test.main(lab["real"] + ["push", "--pos", "9"]) == 0
    assert FakeRos.sent == plan and FakeRos.io == [1.0]          # fingers closed
    res = json.loads(next((lab["tmp"] / "data").rglob("push_test_*.json")).read_text())
    assert res["positions"] == [9] and "answers" not in res
    assert asked == ["flush", "Type YES to start: "]
    assert res["values"]["low_path"] is True
    assert pick_test.main(lab["real"] + ["--dry-run", "reveal"]) == 0
    out = capsys.readouterr().out
    assert len(scripts(out)) == 1 + 2 + 52 and "positions [1, 2," in out


def test_push_needs_the_push_values_but_not_the_nod(lab, capsys):
    d = json.load(open(dryrun.DEFAULT_CONFIG, encoding="utf-8"))
    d["robot"]["dry_run_only"] = False
    d["nod"]["dz_mm"] = None
    d["push"]["approach_mm"] = None
    cfg = lab["tmp"] / "nopush.json"
    cfg.write_text(json.dumps(d), encoding="utf-8")
    argv = ["--session", lab["sess"], "--lab-values", str(lab["tmp"] / "lv.json"),
            "--config", str(cfg)]
    assert pick_test.main(argv + ["--dry-run", "push", "--pos", "9"]) == 1
    err = capsys.readouterr().err
    assert "push.approach_mm" in err and "nod" not in err
    assert pick_test.main(argv + ["set", "push.approach_mm", "30"]) == 0
    assert pick_test.main(argv + ["--dry-run", "push", "--pos", "9"]) == 0
