"""12/16: faster reveal levels; level 0 = the 12/15 motion of game_221002."""
import json
import math
import os

import pytest

from common import session_layout as sl
from common.config import DEFAULT_PATH, Config, ConfigError
from robot.actions import Actions
from robot.arm import FakeArm, RobotFault
from tools import pick_test

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S2 = {k: v for k, v in Config.load(DEFAULT_PATH).get("speed_steps", dict)["S2"].items()}

ROW = sl.method_b_layout(Config.load(DEFAULT_PATH))


def actions(level=0, **lab):
    cfg = sl.merged_config(Config.load(DEFAULT_PATH), ROW,
                           dict(S2, **{"pick.release_z": 130.0, "push.reveal_level": level}, **lab))
    arm = FakeArm(cfg, echo=False)
    notes = []
    arm._note = lambda kind, **d: notes.append((kind, d))
    act = Actions(arm, cfg, need_push=True, need_nod=False)
    act.go_photo()
    arm.log.clear()
    return act, arm, notes


def lines(arm):
    return [str(x) for x in arm.log]


def stages(notes):
    return [(d["position"], d["stage"]) for k, d in notes if k == "push_waypoint"]


def test_level_0_is_the_lab_motion_of_game_221002():
    """The stages and the distances of the 12/15 log (game_221002: 26.35, 35.65, 62 mm)."""
    act, arm, notes = actions(0)
    act.reveal([1, 2, 3])
    assert stages(notes)[:5] == [(1, "approach"), (1, "down"), (1, "before_contact"),
                                 (1, "through"), (1, "return")]
    t = {(d["position"], d["stage"]): d["target"] for k, d in notes if k == "push_waypoint"}
    d = [math.dist(t[(2, p)][:3], t[(2, q)][:3]) for p, q in
         (("transfer", "before_contact"), ("before_contact", "through"), ("through", "return"))]
    assert d == pytest.approx([26.35, 35.65, 62.0], abs=0.02)
    a = lines(arm)
    act, arm, _ = actions(0)
    act.push([1, 2, 3])
    assert lines(arm) == a and not act.fast_running


@pytest.mark.parametrize("level,speed", [(1, 60), (2, 80)])
def test_fast_levels_one_motion_per_wait_no_blend(level, speed):
    act, arm, notes = actions(level)
    act.reveal(list(range(1, 11)))
    assert [s for q, s in stages(notes) if q == 5] == ["transfer", "through", "return"]
    t = {(d["position"], d["stage"]): d["target"] for k, d in notes if k == "push_waypoint"}
    for q in range(1, 11):
        assert math.dist(t[(q, "through")][:2], t[(q, "return")][:2]) == pytest.approx(42.0, abs=.01)
        # the fingertip passes behind the standing tiles with > 8 mm to a tile 3 mm off
        assert 30.0 - act.push_contact_mm() + 5.0 - 3.0 > 8.0
    ls = [x for x in lines(arm) if "Line(" in x]
    assert sum(",%d," % speed in x for x in ls) == 10
    assert all(",0,false)" in x for x in ls)                        # no blends
    assert [d["level"] for k, d in notes if k == "reveal_level"] == [level]


def test_chow_pong_pushes_do_not_change():
    a0, arm0, _ = actions(0)
    a0.push([5, 6])
    a2, arm2, _ = actions(2)
    a2.push([5, 6])
    assert lines(arm0) == lines(arm2)


def test_limits():
    cfg = sl.merged_config(Config.load(DEFAULT_PATH), ROW, {"push.reveal_level": 1})
    cfg._data["push"]["reveal_levels"][0]["push_speed_mm_s"] = 100
    with pytest.raises(ConfigError, match="reveal_levels"):
        Actions(FakeArm(cfg, echo=False), cfg, need_push=True, need_nod=False)


def values(lab):
    return json.load(open(lab, encoding="utf-8"))["values"]


@pytest.fixture
def cli(tmp_path, monkeypatch):
    monkeypatch.setattr(sl, "DATA_ROOT", str(tmp_path / "data"))
    lab = str(tmp_path / "lab_values.json")
    json.dump(dict(values=dict(S2, **{"pick.release_z": 130.0}), history=[]), open(lab, "w"))
    return lab, lambda *a: pick_test.main(["--lab-values", lab, "reveal-level"] + list(a))


def test_switch_order_and_restore(cli):
    lab, run = cli
    before = values(lab)
    assert run("2") == 1 and values(lab) == before                  # level 1 first
    assert run("1") == 0 and run("2") == 0 and values(lab)["push.reveal_level"] == 2
    assert run("0") == 0
    after = values(lab)
    assert after.pop("push.reveal_level") == 0 and after.pop("push.reveal_failures") == 0
    assert after == before


def test_three_failures_restore(cli):
    lab, run = cli
    run("1")
    assert run("fail") == 0 and run("fail") == 0 and values(lab)["push.reveal_level"] == 1
    assert run("fail") == 0 and values(lab)["push.reveal_level"] == 0


def test_a_fault_stops_and_restores_without_a_retry(cli):
    lab, run = cli
    run("1")
    act, arm, _ = actions(1)
    sent = []

    def line(pose, *a, **k):
        sent.append(pose)
        if len(sent) == 3:
            raise RobotFault("driver")
    arm.line = line
    with pytest.raises(RobotFault):
        act.reveal([1, 2, 3])
    assert len(sent) == 3 and act.fast_running
    args = type("A", (), dict(config=DEFAULT_PATH, lab_values=lab))
    assert pick_test.restore_after_fault(args, act, RobotFault("driver"))
    assert values(lab)["push.reveal_level"] == 0


def test_a_fault_in_a_chow_push_changes_nothing(cli):
    lab, run = cli
    run("1")
    act, _, _ = actions(1)
    args = type("A", (), dict(config=DEFAULT_PATH, lab_values=lab))
    assert not pick_test.restore_after_fault(args, act, RobotFault("x"))
    assert values(lab)["push.reveal_level"] == 1
