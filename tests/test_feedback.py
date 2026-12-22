"""12/08: TMflow project speed from tm_msgs FeedbackState, checked at start."""
import copy
import json
from types import SimpleNamespace

import pytest

from common.config import Config, ConfigError, DEFAULT_PATH
from robot import feedback as fb
from tools import pick_test

with open(DEFAULT_PATH, encoding="utf-8") as fp:
    BASE = json.load(fp)


def cfg(**robot):
    d = copy.deepcopy(BASE)
    d["robot"].update(dict(dict(wait_mode="fixed", project_speed_pct=60), **robot))
    return Config(d, "test")


def msg(speed, pose=(0.25, 0.48, 0.21, 3.14, 0.0, 2.33)):
    return SimpleNamespace(project_speed=speed, ma_mode=1, project_run=True, robot_error=False,
                           tool_pose=list(pose))


class Watch:
    """FeedbackWatch stand-in: the message arrives after the first spin (or never)."""
    name = "/feedback_states"

    def __init__(self, m, arrived=False):
        self.pending, self.msg = m, (m if arrived else None)

    def spin(self, s):
        self.msg = self.pending

    def latest(self):
        return None if self.msg is None else fb.state_of(self.msg)


def run(c, watch):
    logs, said = [], []
    state = fb.start_check(c, watch, watch.spin if watch else (lambda s: None),
                           lambda kind, **d: logs.append((kind, d)), said.append)
    return state, logs, said


def test_same_speed_is_logged_and_passes():
    state, logs, said = run(cfg(), Watch(msg(60)))
    assert state["project_speed"] == 60 and state["tool_pose"][2] == 0.21
    assert logs[0][0] == "project_speed" and logs[0][1]["expected"] == 60
    assert "60 %" in said[0]


def test_other_speed_stops_with_the_robot_stick_hint():
    with pytest.raises(fb.ProjectSpeedError, match="40 %.*60 %.*robot stick"):
        run(cfg(), Watch(msg(40)))
    with pytest.raises(fb.ProjectSpeedError, match="5 %"):
        run(cfg(), Watch(msg(5)))                    # manual mode starts at 5 %


def test_arrive_mode_only_warns_about_the_speed_but_needs_the_pose():
    """12/11: with the arrival wait the speed changes only the time."""
    state, logs, said = run(cfg(wait_mode="arrive"), Watch(msg(40)))
    assert state["project_speed"] == 40 and "WARNING" in said[0]
    assert [k for k, _ in logs] == ["project_speed", "project_speed_warning"]
    with pytest.raises(fb.NoFeedback, match="does not report the arm position"):
        run(cfg(wait_mode="arrive", feedback_wait_s=0.05), None)
    with pytest.raises(fb.ProjectSpeedError):           # NoFeedback is caught the same way
        run(cfg(wait_mode="arrive", feedback_wait_s=0.05), Watch(None))


def test_not_reported_or_unknown_unit_only_warns():
    state, logs, said = run(cfg(feedback_wait_s=0.05), None)
    assert state is None and "did not report" in said[0] and logs[0][1]["state"] is None
    state, logs, said = run(cfg(feedback_wait_s=0.05), Watch(None))
    assert state is None and "did not report" in said[0]
    state, logs, said = run(cfg(), Watch(msg(0)))    # e.g. a 0..1 scale: cannot compare
    assert "unknown unit" in said[0]


def test_config_values_are_required_and_checked():
    d = copy.deepcopy(BASE)
    del d["robot"]["project_speed_pct"]
    with pytest.raises(ConfigError, match="project_speed_pct"):
        run(Config(d, "test"), None)
    with pytest.raises(ConfigError, match="steps of 5"):
        run(cfg(project_speed_pct=62), None)


def test_pick_test_speed_check_stops_before_anything_is_sent(monkeypatch):
    sent = []
    ros = SimpleNamespace(node=None, topics={}, spin=lambda s: None, send=sent.append)
    monkeypatch.setattr(fb, "make_watch", lambda node, topics, suffix: Watch(msg(40), arrived=True))
    rec_events = []
    stop = pick_test.speed_check(cfg(), ros, lambda kind, **d: rec_events.append(kind))
    assert stop and "40 %" in stop and not sent
    assert rec_events == ["project_speed", "error"]
    monkeypatch.setattr(fb, "make_watch", lambda node, topics, suffix: Watch(msg(60), arrived=True))
    assert pick_test.speed_check(cfg(), ros, lambda kind, **d: None) is None


def test_project_speed_can_be_set_at_the_robot_as_a_whole_number():
    from common import session_layout as sl
    assert sl.check_lab_value("robot.project_speed_pct", 100.0) == 100
    with pytest.raises(ConfigError, match="whole number"):
        sl.check_lab_value("robot.project_speed_pct", 62.5)


def test_the_flange_pose_is_logged_and_gives_the_tcp():
    """Which point TMflow moves. Tool down at RZ 30 deg, TCP 120 mm below the flange."""
    import math
    flange = (0.25, 0.48, 0.80, math.pi, 0.0, math.radians(30))
    tcp = (0.25, 0.48, 0.68, math.pi, 0.0, math.radians(30))
    m = msg(60, tcp)
    m.tool0_pose = list(flange)
    state, logs, _ = run(cfg(), Watch(m))
    assert logs[0][1]["state"]["tool0_pose"][2] == 0.8
    assert fb.tcp_offset_mm(state) == pytest.approx([0, 0, 120], abs=0.1)
    m.tool0_pose = list(tcp)                         # the TCP is the flange itself
    assert fb.tcp_offset_mm(fb.state_of(m)) == pytest.approx([0, 0, 0], abs=0.1)


def test_a_driver_without_the_flange_pose_changes_nothing():
    state, _, _ = run(cfg(), Watch(msg(60)))
    assert state["tool0_pose"] is None and fb.tcp_offset_mm(state) is None
    m = msg(60)
    m.tool0_pose = []                                # field there, not filled
    assert fb.tcp_offset_mm(fb.state_of(m)) is None and fb.tcp_offset_mm(None) is None
