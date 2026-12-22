"""Offline parts of tools/t1_8_queuetag.py (the ROS2 parts run only on the lab PC)."""
from tools.t1_8_queuetag import CHECKLIST, CONFIG, Recorder, main, plan, run, tag_done
from common.config import Config


def test_tag_done_parsing():
    assert tag_done(2, "01,02,true")
    assert tag_done(2, "01,2,true")
    assert not tag_done(1, "01,02,true")        # leading 01 is the SubCmd, not tag 1
    assert not tag_done(2, "01,02,false")
    assert not tag_done(2, "01,02,none")
    assert tag_done(15, "subcmd: '01' subdata: '15,true'")
    assert not tag_done(15, "01,88,none")


def test_plan_stays_near_photo_pose_height():
    pose, low = plan(Config.load(CONFIG))
    assert pose[2] == 730.0 and low[2] == 700.0 and pose[:2] == low[:2]


def test_dry_run_prints_the_tag_sequence(capsys):
    assert main(["run", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert 'Line("CAR",350.00, 350.00, 700.00' in out
    assert "QueueTag(2)" in out


def test_real_run_shows_checklist_and_stops_without_yes(capsys, monkeypatch):
    """Anything but YES stops before ROS is even imported (nothing can move)."""
    monkeypatch.setattr("builtins.input", lambda prompt="": "yes")   # lower case is not YES
    rec = Recorder()
    assert run(Config.load(CONFIG), rec) == 1
    out = capsys.readouterr().out
    assert "--dry-run run" in out and "under the gripper" in out and "emergency stop" in out
    assert len(CHECKLIST) == 3 and "Not started." in out
    assert rec.events == []                                         # nothing recorded, nothing saved
