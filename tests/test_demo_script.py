"""The written demo game of 12/21: end to end with the real engine and policy, and
the checks of tools/demo_script.py really refuse a bad script."""
import copy
import json

import pytest

from mahjong.tiles import tile_index
from tools import demo_script as ds

with open(ds.DEFAULT, encoding="utf-8") as fp:
    SCRIPT = json.load(fp)


def changed(**kw):
    s = copy.deepcopy(SCRIPT)
    for k, v in kw.items():
        s[k] = v
    return s


def test_script_1221_runs_in_the_planned_order():
    run = ds.Run(SCRIPT, 3)
    turns = run.play()
    assert [(t["turn"]["do"], t["turn"].get("seat"), t["kinds"]) for t in turns] == [
        ("flower", None, ["flower"]),
        ("discard", "A", ["nod"]), ("discard", "L", ["chow", "discard"]),
        ("discard", "R", ["nod"]), ("discard", "A", ["pong", "discard"]),
        ("discard", "R", ["nod"]), ("discard", "A", ["nod"]), ("discard", "L", ["nod"]),
        ("draw", None, ["reveal"])]
    assert turns[0]["positions"] == [7, 16]          # both flowers in one push
    assert run.robot_discards == ["S", "N"] and run.waits == ["4m", "7m"]
    last = run.sim.loop.actions_done[-1]
    assert last["kind"] == "reveal" and len(last["positions"]) == 11
    assert run.sim.game.win["self_drawn"] and len(run.sim.game.flowers) == 2
    # 自摸 1 + 中 1 + 秋 1 (the seat flower; 梅 5f is not one) = 3 tai (12/11)
    (shown,) = [x for x in run.sim.said if "合計" in x]
    lines = [ln.strip() for ln in shown.splitlines() if "台" in ln]
    assert sorted(lines[:-1]) == sorted(["自摸  1 台", "三元牌刻  1 台", "正花  1 台"])
    assert lines[-1] == "合計 3 台"
    assert sorted(run.sim.game.flowers) == [tile_index("3f"), tile_index("5f")]


def test_robot_part_is_within_5_minutes_with_the_new_speeds():
    t = {name: robot for name, robot, _ in ds.times(SCRIPT)}
    old, s1, s2, s3 = list(t.values())
    assert old > s1 > s2 > s3 and s3 < s2 < 240 and s1 < 300


def test_sheet_has_one_line_per_turn():
    run = ds.Run(SCRIPT, 3)
    run.play()
    text = ds.sheet(run, [("x", 1.0, 2.0)])
    for k in range(1, 10):
        assert "\n%2d. " % k in text
    assert "\n10. " not in text
    assert "第 7 格 秋(3f)、第 16 格 梅(5f)" in text and "對家（莊家）→ 上家 → 機器人 → 下家" in text
    assert "手臂回到拍照姿勢" in text and "一排最多 5 張" in text
    assert "一組 3 張平放成一排" in text and "先不要拿" in text and "輸入" not in text
    assert "第 8、11 格" in text and "推倒 11 張" in text


def _turn(k, **kw):
    t = copy.deepcopy(SCRIPT["turns"])
    t[k].update(kw)
    return changed(turns=t)


@pytest.mark.parametrize("script, why", [
    (changed(hand=["8p"] + SCRIPT["hand"][1:]), "at position 1"),
    (changed(hand=SCRIPT["hand"][:14] + ["3m"] + SCRIPT["hand"][15:]), "3m at position 15"),
    (changed(hand=["2m", "3m"] + SCRIPT["hand"][2:]), "3m and 2m"),
    (changed(robot_discards=["N", "S"]), "the robot discarded"),
    (_turn(1, tile="9p"), "another player could pong"),      # only 2 copies of 4s known
    (_turn(6, tile="4m"), "ready, but 4m"),                  # a winning tile
    (_turn(5, expect=["pong"]), "expected"),
    (_turn(8, tile="9s"), "expected"),                       # not the winning tile
    (_turn(0, replace=["C", "C"]), "used 5 times|the robot"),
    (_turn(0, replace=["4p"]), "2 flowers in the hand, 1 replacements"),
    (_turn(0, replace=["4p", "1f"]), "replacement is a flower"),
])
def test_bad_scripts_are_refused(script, why):
    with pytest.raises(ds.DemoError, match=why):
        ds.Run(script, 3).play()


def test_the_lab_game_of_1214_covers_the_six_scenarios():
    import os
    path = os.path.join(ds.HERE, "data", "demo", "lab06_game", "script.json")
    with open(path, encoding="utf-8") as fp:
        run = ds.Run(json.load(fp), 1)
    kinds = [t["kinds"] for t in run.play()]
    assert kinds == [["discard"], ["nod"], [], ["nod"], ["chow", "discard"],
                     ["pong", "discard"], ["reveal"]]
    assert run.sim.game.win["seat"] == "right" and run.sim.game.n_exposed == 2
