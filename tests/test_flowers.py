"""Flower replacement (extra goal, 12/11): all flowers of the start in one push, replacements in
any order, discards of others kept (12/11); drawn flowers; the tai at the robot's win."""
import json
from types import SimpleNamespace

import pytest

from app import attention
from mahjong.game import ZONES, GameState, Phase, Snapshot
from mahjong.tiles import TileError, tile_index as ti
from robot.actions import CheckNeeded
from tools.table_sim import TableSim

H14 = "123m 456m 789m 123p 4p 5p"          # 14 tiles


def kinds(sim):
    return [a["kind"] for a in sim.loop.actions_done if a["done"]]


def open_slots(sim):
    return sorted(sim.game.flower["slots"])


def replace(sim, tile, pos=None):
    """The teammate lays the pushed flower aside and puts `tile` into slot `pos` (default:
    the lowest open one)."""
    pos = pos or open_slots(sim)[0]
    sim.take_away([pos])
    sim.put(pos, tile)
    return sim.step()


def events(sim, kind):
    with open(sim.loop.log.path, encoding="utf-8") as fp:
        return [e for e in map(json.loads, fp) if e.get("event") == kind]


def start(hand=H14 + " 3f 7f"):
    """Both flowers pushed and taken away: positions 15 and 16 are open."""
    sim = TableSim(hand, flowers=True)
    sim.step()
    sim.take_away(open_slots(sim))
    return sim


def test_all_flowers_at_the_start_go_out_in_one_push():
    sim = TableSim(H14 + " 3f 7f", flowers=True)
    assert sim.game.phase == Phase.FLOWER and sim.game.start_flowers
    sim.step()
    assert kinds(sim) == ["flower"] and sim.loop.actions_done[-1]["positions"] == [15, 16]
    assert sim.game.flowers == [ti("3f"), ti("7f")]
    sim.take_away([15, 16])
    for _ in range(3):                               # waits, however long it takes
        assert "position 15, 16" in sim.step() and kinds(sim) == ["flower"]
    assert sim.loop.completed


def test_the_arm_pushes_both_flowers_before_it_goes_back_to_the_photo_pose():
    sim = TableSim(H14 + " 3f 7f", flowers=True)
    n = len(sim.arm.log)
    sim.step()
    sent = sim.arm.log[n:]
    assert sum("PTP" in x for x in sent) == 2         # to the first tile, to the photo pose
    assert sum("set_io" in x for x in sent) == 1      # closed once, for both tiles
    assert sim.arm.pose == sim.actions.photo_pose


@pytest.mark.parametrize("order", [(15, 16), (16, 15)])
def test_replacements_one_at_a_time_in_any_order(order):
    sim = start()
    replace(sim, "9s", order[0])
    assert sim.game.phase == Phase.FLOWER and open_slots(sim) == [order[1]]
    sim.step()
    replace(sim, "E", order[1])
    assert sim.game.phase == Phase.WAITING and kinds(sim) == ["flower"]
    assert sim.game.n_concealed() == 16 and sim.game.draw_position == 17
    assert sim.game.row[order[0] - 1] == ti("9s") and sim.game.row[order[1] - 1] == ti("E")
    sim.draw("E")                                    # a normal turn follows
    sim.step()
    assert kinds(sim) == ["flower", "discard"]


def test_both_replacements_at_once_end_the_phase_in_one_step():
    sim = start()
    sim.put(15, "9s")
    replace(sim, "E", 16)
    assert sim.game.phase == Phase.WAITING and kinds(sim) == ["flower"]


def test_a_replacement_that_is_a_flower_is_pushed_alone():
    sim = start()
    sim.put(16, "9s")
    replace(sim, "4f", 15)
    assert kinds(sim) == ["flower", "flower"]
    assert sim.loop.actions_done[-1]["positions"] == [15] and open_slots(sim) == [15]
    replace(sim, "E", 15)
    assert sim.game.phase == Phase.WAITING and len(sim.game.flowers) == 3


def test_two_flower_replacements_are_pushed_one_by_one():
    sim = start()
    expected = []
    sim.loop.relocate = lambda standing, ignore: expected.append(
        (standing, sorted(sim.row))) or "look"
    sim.put(15, "1f")
    sim.put(16, "2f")
    sim.step()
    assert sim.loop.actions_done[-1]["positions"] == [15]
    sim.take_away([15])
    sim.step()                                       # the one at 16, without another read
    assert sim.loop.actions_done[-1]["positions"] == [16] and open_slots(sim) == [15, 16]
    assert all(want == real for want, real in expected) and len(expected) == 2
    sim.take_away([16])
    sim.put(16, "9s")
    replace(sim, "E", 15)
    assert sim.game.phase == Phase.WAITING and len(sim.game.flowers) == 4


def test_the_dealer_plays_after_the_flower_phase():
    sim = start(H14 + " 3f 7f E")                    # 17 tiles: own turn first
    replace(sim, "9s", 15)
    assert kinds(sim) == ["flower"]
    replace(sim, "9s", 16)
    assert kinds(sim) == ["flower", "discard"]


def test_a_tile_at_a_closed_position_is_a_check():
    sim = start()
    sim.put(17, "9s")
    assert "CHECK" in sim.step() and kinds(sim) == ["flower"] and open_slots(sim) == [15, 16]


def test_a_bad_read_stores_nothing():
    sim = start()
    sim.put(15, "9s")
    sim.put(16, "7f")                                # the flower itself still stands there
    assert "still stands" in sim.step()
    assert open_slots(sim) == [15, 16] and sim.game.row[14] is None


def test_the_same_flower_twice_in_the_row_stops_at_the_start():
    with pytest.raises(ValueError, match="twice"):
        TableSim(H14 + " 3f 3f", flowers=True)


def test_a_drawn_flower_read_as_one_that_is_out_is_a_check_not_a_crash():
    sim = start()
    sim.put(15, "9s")
    replace(sim, "E", 16)
    sim.draw("3f")
    assert "misread" in sim.step() and "misread" in sim.step()
    assert sim.game.phase == Phase.WAITING and kinds(sim) == ["flower"]


# ---- a refused push (nothing moved) ----------------------------------------------------------
def refused_once(sim, monkeypatch):
    """The first execute() is refused before anything moves (e.g. an offset)."""
    real, left = sim.actions.execute, [1]

    def execute(cmd, **kw):
        if left:
            left.pop()
            raise CheckNeeded("offset")
        return real(cmd, **kw)
    monkeypatch.setattr(sim.actions, "execute", execute)


@pytest.mark.parametrize("taken, positions", [([], [15, 16]), ([15], [16])])
def test_a_refused_flower_push_is_tried_again(monkeypatch, taken, positions):
    sim = TableSim(H14 + " 3f 7f", flowers=True)
    refused_once(sim, monkeypatch)
    assert "nothing moved" in sim.step()
    sim.take_away(taken)
    sim.step()
    assert kinds(sim) == ["flower"] and sim.loop.actions_done[-1]["positions"] == positions


def test_a_refused_flower_push_never_pushes_a_replacement(monkeypatch):
    sim = TableSim(H14 + " 3f 7f", flowers=True)
    refused_once(sim, monkeypatch)
    sim.step()
    sim.take_away([15])
    sim.put(15, "9s")                                # already replaced by hand
    assert "still stands at position 16" in sim.step() and kinds(sim) == []


# ---- discards of other seats during the flower phase ------------------------------------------
def test_typed_discards_wait_without_a_question_and_come_right_after():
    sim = start()
    asked = []
    sim.loop.ask = lambda q="": asked.append(q) or "y"
    sim.type("9p A", "99 A")                         # the second one is not a tile code
    sim.step()
    assert asked == [] and sim.center.counts["across"] == 0
    assert any("not a tile code" in x for x in sim.said)
    assert [e["result"] for e in events(sim, "typed_kept")] == ["kept", "refused"]
    sim.put(15, "9s")
    replace(sim, "E", 16)
    assert asked == [] and sim.game.phase == Phase.WAITING
    sim.step()                                       # right after: y/n as always, then the nod
    assert len(asked) == 1 and kinds(sim) == ["flower", "nod"]


def test_q_works_at_once_during_the_flower_phase():
    sim = start()
    sim.type("q")
    sim.step()
    assert sim.loop.quit


def seen(g, row, zones, reads=None, now=0.0):
    return g.update(Snapshot(row, reads or {}, zones), now)


def camera_game():
    hand = [ti(t) for t in "1m 2m 3m 4m 5m 6m 7m 8m 9m 1p 2p 3p 9s 9s 3f E".split()]
    g = GameState(hand + [None], 3.0, flowers=True)
    (c,) = seen(g, range(1, 17), {})
    assert c.kind == "flower" and c.positions == [15]
    return g, [p for p in range(1, 17) if p != 15]


def test_seen_discards_are_kept_and_handled_when_the_phase_ends():
    g, row = camera_game()
    assert seen(g, row, {"across": (1, ti("9s"))}) == []
    assert g.phase == Phase.FLOWER and g.check_info is None
    assert seen(g, row, {"across": (1, ti("9s"))}) == []        # counted once
    assert [e["tile"] for e in g.events if e["event"] == "discard_kept"] == ["9s"]
    assert seen(g, range(1, 17), {"across": (1, ti("9s"))}, {15: ti("C")}) == []
    assert g.phase == Phase.CLAIM_WINDOW and g.pending["tile"] == ti("9s")      # wants to pong


def test_a_seen_discard_that_was_taken_again_is_dropped():
    g, row = camera_game()
    seen(g, row, {"across": (1, ti("9s"))})
    seen(g, row, {"across": (0, None)})
    assert seen(g, range(1, 17), {"across": (0, None)}, {15: ti("C")}) == []
    assert g.phase == Phase.WAITING and g.visible[ti("9s")] == 0


def test_a_kept_discard_that_cannot_be_right_does_not_stop_the_game():
    g, row = camera_game()
    seen(g, row, {"across": (1, ti("1f"))})          # a flower never lies in the center
    seen(g, row, {"across": (1, ti("1f")), "left": (1, ti("W"))})
    (c,) = seen(g, range(1, 17), {"across": (1, ti("1f")), "left": (1, ti("W"))}, {15: ti("C")})
    assert c.kind == "nod" and any("rejected" in e.get("msg", "") for e in g.events)


def test_only_the_newest_seen_discard_can_be_claimed():
    g, row = camera_game()
    seen(g, row, {"across": (1, ti("9s"))})
    seen(g, row, {"across": (1, ti("9s")), "left": (1, ti("W"))})
    (c,) = seen(g, range(1, 17), {"across": (1, ti("9s")), "left": (1, ti("W"))}, {15: ti("C")})
    assert c.kind == "nod" and g.visible[ti("9s")] == 1 and g.visible[ti("W")] == 1


def test_a_drawn_flower_and_a_win_on_its_replacement():
    sim = TableSim("123m 456m 789m 123p 456p E", flowers=True)
    sim.step()
    sim.draw("8f")
    sim.step()
    assert kinds(sim) == ["flower"] and sim.game.phase == Phase.FLOWER
    replace(sim, "E")
    assert kinds(sim) == ["flower", "reveal"] and sim.game.phase == Phase.GAME_OVER
    w = sim.game.win
    assert w["self_drawn"] and w["tile"] == ti("E") and w["flowers"] == [ti("8f")]


def test_a_drawn_flower_then_a_normal_tile_is_discarded_from_17_tiles():
    sim = TableSim("123m 456m 789m 123p 456p E", flowers=True)
    sim.step()
    sim.draw("1f")
    sim.step()
    replace(sim, "9s")
    assert kinds(sim) == ["flower", "discard"] and sim.game.n_concealed() == 16


def test_the_flower_still_standing_is_a_check_and_moves_nothing():
    sim = TableSim(H14 + " 3f E", flowers=True)
    sim.step()
    status = sim.step()
    assert "still stands" in status and kinds(sim) == ["flower"]


def test_flower_hands_need_the_switch():
    with pytest.raises(TileError, match="flowers_enabled"):
        GameState([ti("3f")] + [0, 0, 0, 1, 1, 1, 2, 2, 2, 9, 9, 9, 10, 10, 10, None], 3.0)
    g = GameState([0, 0, 0, 1, 1, 1, 2, 2, 2, 9, 9, 9, 10, 10, 10, 11, None], 3.0)
    g.update(Snapshot(list(range(1, 18)), {17: ti("3f")}), 0.0)
    assert g.phase == Phase.WAITING and "flowers_enabled" in g.status


def test_the_tai_is_said_and_logged_at_the_win(monkeypatch):
    shown = []
    monkeypatch.setattr(attention, "win", shown.append)
    sim = TableSim("123m 456m 789m 123p 456p 3f", flowers=True)
    sim.step()
    replace(sim, "E")
    sim.discard("E", "A")
    text = "\n".join(sim.said)
    # E from the dealer: no dealer tai is shown (from_dealer 0, 12/11)
    assert "合計" in text and "正花" in text and "莊家" not in text
    with open(sim.loop.log.path, encoding="utf-8") as fp:
        tai = [e for e in map(json.loads, fp) if e["event"] == "tai"]
    assert len(tai) == 1 and shown[0]["total"] == tai[0]["total"] > 0


def test_beyond_17_is_given_to_the_pick_only_with_flat_tiles(monkeypatch):
    sim = TableSim("123m 456m 789m 123p 456p E", flowers=True)
    got = []
    real = sim.actions.execute
    monkeypatch.setattr(sim.actions, "execute",
                        lambda cmd, **kw: got.append((cmd.kind, kw.get("beyond_17")))
                        or real(cmd, **kw))
    sim.step()
    sim.draw("9s")
    sim.step()
    sim.take_away([sim.game.last_discard])
    sim.step()
    sim.draw("1f")
    sim.step()
    replace(sim, "9p")
    assert got == [("discard", False), ("flower", None), ("discard", True)]


# ---- doubtful reads at several open slots ------------------------------------------------------
def test_two_doubtful_slots_are_asked_one_box_at_a_time():
    sim = start()
    asked = []
    sim.loop.ask = lambda q="": asked.append(q) or "E"
    d = [dict(kind="margin", pos=p, label=ti("E"), runner_up=ti("S")) for p in (16, 15)]
    conf = SimpleNamespace(doubts=d, problems=["a", "b"], doubt_image=None)
    for _ in range(3):
        sim.loop._maybe_ask(conf)
    assert len(asked) == 1 and asked[0].startswith("Box 15")
    assert sim.loop.answered == {15: ti("E")}


def test_the_same_wrong_read_at_two_slots_gives_a_question():
    from vision.perception import Perception
    from vision.tile_reader import Read
    perc = SimpleNamespace(zone_state={z: (0, None) for z in ZONES})
    read = Read(ti("C"), 0.9, 0.5, ti("F"), True)
    row = SimpleNamespace(standing=[15, 16], offsets={}, reads={15: read, 16: read})
    cen = SimpleNamespace(counts={}, new_tiles=[], free_spots=[True], outside=0, mask=None)
    known = [0] * 34
    known[ti("C")] = 3
    obs = Perception.interpret(perc, row, cen, [15, 16], known)
    assert len(obs.problems) == len(obs.doubts) == 1 and obs.doubts[0]["pos"] == 15
    obs = Perception.interpret(perc, row, cen, [15, 16], known, {15: ti("C")})
    assert [x["pos"] for x in obs.doubts] == [16]
    assert not Perception.interpret(perc, row, cen, [15, 16], known, {16: ti("F")}).problems
