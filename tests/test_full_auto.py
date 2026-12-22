"""12/16 23:35: whole games without one typed line after YES. The TM images are the
real table of 12/15 with pasted tiles (tools/tm_table.py); detector, AutoCenter, game, loop and
arm scripts are the real code."""
import json
import os

import pytest

from app import attention
from mahjong.game import Phase
from mahjong.tiles import tile_index as ti
from tools import tm_table
from tools.demo_script import AutoRun

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LAB07 = os.path.join(ROOT, "data", "demo", "lab07", "%s.json")
DEMO = os.path.join(ROOT, "data", "demo", "script_1221", "script.json")
pytestmark = pytest.mark.skipif(not tm_table.available(), reason="12/15 images not here")


def script(path):
    with open(path, encoding="utf-8") as fp:
        return json.load(fp)


@pytest.fixture
def claps(monkeypatch):
    opened = []

    class Watch:
        def __init__(self, message, *a):
            self.message, self.open = message, True
            opened.append(self)

        def tick(self):
            pass

        def close(self):
            self.open = False
    monkeypatch.setattr(attention, "watch", Watch)
    return opened


@pytest.mark.parametrize("early", [False, True])
@pytest.mark.parametrize("path", [LAB07 % "s5_win_reveal", LAB07 % "s6_full_game", LAB07 % "s6_meld_test",
                                  DEMO])
def test_a_whole_game_without_typing(path, early, claps):
    run = AutoRun(script(path), early=early)
    run.play()
    assert run.sim.typed_lines == 0 and not claps


@pytest.mark.parametrize("name", ["s4_chow_cancel", "s6_full_game"])
@pytest.mark.parametrize("after_s", [0.0, 3.0, 5.0, None])
def test_a_pong_by_another_seat_cancels_the_chow(name, after_s, claps):
    """after_s None: the tile is gone before the robot has read it twice: no claim at all."""
    s = script(LAB07 % name)
    k = [t.get("cancel", False) for t in s["turns"]].index(True)
    run = AutoRun(dict(s, turns=s["turns"][:k + 1]), pong_after_s=after_s)
    for t in run.script["turns"]:
        line = run.auto_turn(t)
    assert line["kinds"] == [] and run.sim.typed_lines == 0 and not claps
    assert run.sim.game.phase == Phase.WAITING
    taken = [e for e in run.sim.events if e["event"] == "claimed_tile_taken"]
    assert len(taken) == (0 if after_s is None else 1)
    assert run.sim.game.visible[ti("4m")] == (0 if after_s is None else 3)     # 1 + the 2 copies


def chow_run():
    """S1: 上家 打 4s / 3m ..., the robot really chows; stopped when the window is open."""
    s = script(LAB07 % "s6_full_game")
    run = AutoRun(dict(s, turns=s["turns"][:1]), early=True)
    run.auto_turn(s["turns"][0])
    at = run.sim.table.put("4s", "L")
    run.until(lambda a: run.sim.game.pending is not None, "window")
    return run, at


def test_the_real_chow_waits_eight_seconds(claps):
    run, _ = chow_run()
    t0 = run.sim.now()
    assert run.sim.game.pending["deadline"] == pytest.approx(t0 + 8.0, abs=0.1)
    run.until(lambda a: a and a[-1]["kind"] == "chow", "chow")
    assert not claps and 8.0 <= run.sim.now() - t0 < 30.0


def test_a_hand_over_the_tile_holds_the_chow_and_does_not_cancel_it(claps):
    run, at = chow_run()
    run.sim.table.hand = at
    for _ in range(5):                                      # 22 s: far past the window
        new, _ = run.step()
        assert new == [] and run.sim.game.pending is not None
    run.sim.table.hand = None
    acts = run.until(lambda a: len(a) >= 1, "chow")
    assert acts[0]["kind"] == "chow"
    assert not [e for e in run.sim.events if e["event"] == "claimed_tile_taken"]


def test_the_hand_takes_the_tile_away(claps):
    run, at = chow_run()
    run.sim.table.hand = at
    run.step()
    run.sim.table.take("4s", "L")
    run.step()
    run.sim.table.hand = (at[0] + 500, at[1])               # still in view, the place is free
    run.step()
    run.sim.table.hand = None
    for _ in range(4):
        new, _ = run.step()
        assert new == []
    assert run.sim.game.phase == Phase.WAITING and run.sim.game.pending is None
    assert run.sim.game.visible[ti("4s")] == 3


def test_typed_x_still_cancels(claps):
    run, _ = chow_run()
    run.sim.type("x")
    run.sim.table.take("4s", "L")
    for _ in range(4):
        new, _ = run.step()
        assert new == []
    assert run.sim.game.pending is None and run.sim.game.visible[ti("4s")] == 3
    assert run.sim.typed_lines == 1


def test_two_new_tiles_are_asked_for_and_then_read(claps):
    """Before, "multiple changes" was only logged; now one clap, and the game goes on by itself."""
    s = script(LAB07 % "s6_full_game")
    run = AutoRun(dict(s, turns=s["turns"][:1]), early=True)
    run.auto_turn(s["turns"][0])
    run.sim.table.put("9p", "A")
    run.sim.table.put("E", "A")                             # a second tile by mistake
    for _ in range(6):
        run.step()
    assert len(claps) == 1 and "請把剛出的牌擺正、跟其他牌分開一點" in claps[0].message
    run.sim.table.take("E", "A")
    acts = run.until(lambda a: len(a) == 1, "nod")
    assert acts[0]["kind"] == "nod" and not claps[0].open


def test_no_tm_image_is_not_silent(claps):
    s = script(LAB07 % "s6_full_game")
    run = AutoRun(s, early=True)
    run.auto_turn(s["turns"][0])
    grab, run.sim.auto.camera = run.sim.auto.camera, None   # .grab raises
    for _ in range(3):
        run.step()
    assert len(claps) == 1 and "TM 相機沒有新的影像" in claps[0].message
    run.sim.auto.camera = grab
    run.sim.table.put("9p", "A")
    assert run.until(lambda a: len(a) == 1, "nod")[0]["kind"] == "nod" and not claps[0].open


def test_a_moved_discard_is_not_a_new_one(claps):
    s = script(LAB07 % "s6_full_game")
    run = AutoRun(s, early=True)
    for t in s["turns"][:2]:
        run.auto_turn(t)
    sim = run.sim
    k = [t[0] for t in sim.table.tiles].index("9p")
    sim.table.tiles[k] = ("9p", "A", sim.table.places["A"][5])
    for _ in range(6):
        new, _ = run.step()
        assert new == []
    assert sim.game.visible[ti("9p")] == 1


def test_the_pong_seat_discards_at_once(claps):
    """對家 takes 4m, lays its meld and discards E in the same moment: x and E, nothing typed."""
    s = script(LAB07 % "s6_full_game")
    run = AutoRun(s, early=True)
    for t in s["turns"][:2]:
        run.auto_turn(t)
    sim = run.sim
    sim.table.put("4m", "L")
    run.until(lambda a: sim.game.pending is not None, "window")
    sim.table.take("4m", "L")
    sim.table.melds.append(["4m"] * 3)
    sim.table.put("E", "A")
    assert run.until(lambda a: len(a) == 1, "nod")[0]["kind"] == "nod"
    assert sim.game.visible[ti("4m")] == 3 and sim.game.visible[ti("E")] == 1
    assert sim.typed_lines == 0 and not claps


def test_a_late_typed_x_does_not_count_twice(claps):
    run, _ = chow_run()
    run.sim.table.take("4s", "L")
    run.until(lambda a: run.sim.game.pending is None, "cancel")
    run.sim.type("x")
    run.step()
    run.step()
    assert run.sim.game.visible[ti("4s")] == 3 and not run.sim.center.queue


@pytest.mark.parametrize("dx,dy", [(9, 4), (60, 30), (190, 0)])
def test_a_nudged_tile_is_still_there(claps, dx, dy):
    """12/15: hands moved two discards a little. The chow must go on, without x and without a
    second 4s."""
    run, (x, y) = chow_run()
    run.sim.table.tiles[-1] = ("4s", "L", (x + dx, y + dy))
    acts = run.until(lambda a: len(a) >= 1, "chow")
    assert acts[0]["kind"] == "chow" and not claps
    assert run.sim.game.visible[ti("4s")] <= 2                       # 1 seen (+ the meld)
    assert not [e for e in run.sim.events if e["event"] == "claimed_tile_taken"]


def test_a_thing_left_on_the_claimed_tile_is_asked_for(claps):
    run, at = chow_run()
    run.sim.table.hand = at                                          # a hand that does not move
    for _ in range(6):
        assert run.step()[0] == []
    assert len(claps) == 1 and claps[0].open and run.sim.game.pending is not None
    run.sim.table.hand = None
    assert run.until(lambda a: len(a) >= 1, "chow")[0]["kind"] == "chow" and not claps[0].open


# ---- S6 with needs.meld_zones true (12/17 00:50) -----------------------------------------------
def meld_run(after_s=3.0, meld=("4m", "4m", "4m"), n=3, early=False):
    """S6 meld test up to turn n; `meld` = what 對家 lays at its wall in turn 3."""
    s = script(LAB07 % "s6_meld_test")
    run = AutoRun(dict(s, turns=s["turns"][:n]), early=early, pong_after_s=after_s)
    for t in run.script["turns"]:
        if t.get("cancel") and list(meld) != [t["tile"]] * 3:
            class Melds(list):
                def append(self, _):
                    super().append(list(meld))
            run.sim.table.melds = Melds()
        run.auto_turn(t)
    melds = [e for e in run.sim.events if e["event"] in ("meld_seen", "meld_not_read")]
    return run, melds


@pytest.mark.parametrize("after_s", [0.0, 3.0, 5.0])
def test_the_pong_of_turn_3_is_read_but_counted_once(after_s, claps):
    run, melds = meld_run(after_s)
    assert run.sim.game.visible[ti("4m")] == 3                        # 1 + the 2 of the x
    assert [(e["event"], e["read"], e["seat"], e["counted"], e["tiles"], e["not_a_pong"])
            for e in melds] == [("meld_seen", ["4m", "4m"], "across", "x", [], False)]
    added = [x for x in open(run.sim.log.path, encoding="utf-8") if '"visible_added"' in x]
    assert len(added) == 1 and not claps and run.sim.typed_lines == 0


def test_another_meld_after_x_is_logged_and_adds_nothing(claps):
    run, melds = meld_run(meld=("4m", "5m", "6m"))
    v = run.sim.game.visible
    assert (v[ti("4m")], v[ti("5m")], v[ti("6m")]) == (3, 0, 0)
    assert [(e["read"], e["not_a_pong"]) for e in melds] == [(["5m", "6m"], True)]


def test_the_robots_own_melds_are_not_looked_for(claps):
    s = script(LAB07 % "s6_meld_test")
    run = AutoRun(s)
    run.play()
    taken = [e["taken"] for e in run.sim.events if e["event"] in ("meld_seen", "meld_not_read")]
    assert taken == ["4m"]                                            # not 4s (chow), C (pong)
    g = run.sim.game
    assert all(g.visible[t] + g.concealed()[t] <= 4 for t in range(34))


def test_typed_x_after_the_camera_counted_a_meld_is_ignored(claps):
    """A pong of a tile the robot does not want (9p): no claim, so the meld gives the +2."""
    s = script(LAB07 % "s6_meld_test")
    run = AutoRun(dict(s, turns=s["turns"][:2]))
    for t in run.script["turns"]:
        run.auto_turn(t)
    sim = run.sim
    sim.table.take("9p", "A")
    sim.table.melds.append(["9p"] * 3)
    run.until(lambda a: any(e["event"] == "meld_seen" for e in sim.events), "meld")
    assert sim.game.visible[ti("9p")] == 3
    sim.type("x")
    for _ in range(3):
        run.step()
    assert sim.game.visible[ti("9p")] == 3
    assert [e for e in sim.events if e["event"] == "typed_x_ignored"]


def test_typed_x_first_then_the_meld(claps):
    s = script(LAB07 % "s6_meld_test")
    run = AutoRun(dict(s, turns=s["turns"][:2]))
    for t in run.script["turns"]:
        run.auto_turn(t)
    sim = run.sim
    sim.type("x")
    run.step()
    sim.table.take("9p", "A")
    sim.table.melds.append(["9p"] * 3)
    run.until(lambda a: any(e["event"] == "meld_seen" for e in sim.events), "meld")
    assert sim.game.visible[ti("9p")] == 3
    assert [e["counted"] for e in sim.events if e["event"] == "meld_seen"] == ["x"]


def test_x_typed_right_after_the_camera_line_is_no_refused_line(claps):
    """Before 12/17 the x made the camera's line look refused: a clap and
    the same discard a second time."""
    run, _ = meld_run(n=2)
    run.sim.type("x")
    for _ in range(4):
        run.step()
    seen = [e["line"] for e in run.sim.events if e["event"] == "discard_seen"]
    assert seen == ["9p A"] and not claps and run.sim.game.visible[ti("9p")] == 3
    assert not [e for e in run.sim.events if e["event"] == "line_refused"]
