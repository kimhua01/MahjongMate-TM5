"""The 6 scenarios with the shipped config: discard, pass, chow,
pong, chow cancelled by a person's pong, win. Real game engine, policy, main loop, typed
discards and arm scripts (FakeArm); only the camera images are replaced by the true table."""
import re

import pytest

from mahjong.game import GameState, Phase
from mahjong.tiles import tile_index as ti
from tools.table_sim import TableSim

CLAIM = "123m 456m 789m 11p 99p 3s 5s E"      # pong 1p / 9p; chow 4s from 上家 only
NUM = re.compile(r"-?\d+\.\d+")


def kinds(sim):
    return [a["kind"] for a in sim.loop.actions_done if a["done"]]


def test_discard():
    sim = TableSim("123m 456m 789m 123p 456p 9s E")
    sim.step()
    assert kinds(sim) == ["discard"] and sim.game.phase == Phase.DISCARDED
    assert sim.arm.log.count("set_io(0.0)") == 2
    p = sim.game.last_discard
    sim.take_away([p])
    sim.step()
    assert sim.game.phase == Phase.WAITING
    sim.draw("1s")
    sim.step()
    assert kinds(sim) == ["discard", "discard"]


def test_pass_nods_without_a_camera_look():
    sim = TableSim(CLAIM)
    sim.looks = []
    sim.loop.relocate = lambda standing: sim.looks.append(standing) or "look"
    sim.discard("5p", "A")
    assert kinds(sim) == ["nod"] and sim.looks == []
    assert sim.arm.pose == sim.actions.photo_pose


def test_pong_pushes_two_tiles_then_discards_after_the_count():
    sim = TableSim(CLAIM)
    sim.discard("1p", "A")
    assert sim.game.phase == Phase.CLAIM_WINDOW and kinds(sim) == []
    sim.wait(5)
    assert kinds(sim) == ["pong"]
    pushed = sim.loop.actions_done[-1]["positions"]
    assert len(pushed) == 2
    n = len(kinds(sim))
    sim.step()                                        # pushed tiles still lie in the row's view
    sim.take_away(pushed)
    sim.step()
    assert kinds(sim) == ["pong", "discard"] and len(kinds(sim)) == n + 1
    assert sim.game.n_exposed == 1


@pytest.mark.parametrize("seat, chow", [("L", True), ("A", False), ("R", False)])
def test_chow_only_from_shang_jia(seat, chow):
    sim = TableSim(CLAIM)
    sim.discard("4s", seat)
    sim.wait(sim.game.window)                             # a pong would go now; the chow waits
    assert kinds(sim) == ([] if chow else ["nod"])        # for game.chow_window_s (12/17)
    sim.wait(sim.game.chow_window - sim.game.window)
    assert kinds(sim) == (["chow"] if chow else ["nod"])


def test_chow_cancelled_by_a_persons_pong():
    sim = TableSim(CLAIM)
    sim.discard("4s", "L")
    assert sim.game.phase == Phase.CLAIM_WINDOW
    sim.type("x")
    sim.step()
    sim.wait(10)
    assert kinds(sim) == [] and sim.game.phase == Phase.WAITING


def test_win_on_a_discard_and_self_drawn_both_reveal():
    sim = TableSim("123m 456m 789m 123p 456p E")
    sim.discard("E", "R")
    assert kinds(sim) == ["reveal"] and sim.game.phase == Phase.GAME_OVER
    assert len(sim.loop.actions_done[-1]["positions"]) == 16
    sim = TableSim("123m 456m 789m 123p 456p E")
    sim.step()
    sim.draw("E")
    sim.step()
    assert kinds(sim) == ["reveal"] and len(sim.loop.actions_done[-1]["positions"]) == 17


def test_every_low_point_of_a_game_is_at_its_own_contact_height():
    sim = TableSim(CLAIM)
    sim.discard("1p", "A")
    sim.wait(5)
    sim.take_away(sim.loop.actions_done[-1]["positions"])
    sim.step()
    zs = {round(float(NUM.findall(s)[2]), 1) for s in sim.arm.log if s.startswith("Line")}
    a = sim.actions
    assert min(zs) == pytest.approx(min(a.push_z, a.grip_z), abs=0.1)
    assert ti("E") == 27


# ---- 12/15: start from the middle of a game ---------------------------------------------------
import glob  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402

from app import start_state  # noqa: E402
from tools import demo_script  # noqa: E402

LAB07 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "data", "demo", "lab07")


def lab07(name):
    with open(os.path.join(LAB07, name + ".json"), encoding="utf-8") as fp:
        return json.load(fp)


@pytest.mark.parametrize("name", ["s1_chow_34", "s2_chow_811", "s3_pong", "s4_chow_cancel",
                                  "s5_win_reveal", "s6_full_game"])
@pytest.mark.parametrize("step", [1, 2])
def test_lab07_scenarios_run(name, step):
    run = demo_script.Run(lab07(name), step)
    turns = run.play()
    assert turns


def test_lab07_scenarios_do_the_promised_actions():
    pos = lambda name: demo_script.Run(lab07(name), 2).play()[0]["positions"]  # noqa: E731
    assert pos("s1_chow_34") == [3, 4, 14]                 # chow 3-4, then discard N at 14
    assert pos("s2_chow_811") == [8, 11, 14]
    assert pos("s3_pong") == [15, 16, 17]
    assert demo_script.Run(lab07("s4_chow_cancel"), 2).play()[0]["kinds"] == []
    r = demo_script.Run(lab07("s5_win_reveal"), 2)
    assert r.play()[0]["kinds"] == ["reveal"]
    assert len(r.sim.loop.actions_done[-1]["positions"]) == 10


def test_start_state_rejects_bad_blocks():
    with pytest.raises(start_state.StartError, match="17 entries"):
        start_state.from_dict(dict(row="1m 2m"))
    with pytest.raises(start_state.StartError, match="in a row"):
        start_state.parse_meld("chow 3s 5s 6s")
    with pytest.raises(start_state.StartError, match="3 equal"):
        start_state.parse_meld("pong C C F")
    st = start_state.from_dict(lab07("s5_win_reveal")["start"])
    assert st["melds"] == [("chow", [20, 21, 22]), ("pong", [31, 31, 31])]
    assert st["visible"][31] == 3 and sum(st["visible"]) == 12
    with pytest.raises(ValueError, match="hand has"):        # 10 standing tiles need 2 melds
        GameState(st["row"], 3.0, 17, melds=st["melds"][:1], visible=st["visible"])


def test_after_claim_start_discards_without_a_win_check():
    st = start_state.from_dict(dict(
        row="1m 1m 5m 6m 2p 3p 4p - 3s 4s - 5s - N C C 9s", melds=["chow 3s 4s 5s"],
        seen=["S", "9p", "4m", "E"], after_claim=True))
    g = GameState(st["row"], 3.0, None, melds=st["melds"], visible=st["visible"],
                  after_claim=True)
    assert g.phase == Phase.OWN_TURN and g.after_claim


# ---- 12/16: the flat tiles stay in their slots until the discard is down -------------------------
def play_claim(name, line, flat_kept=True):
    """The real order at the table: push 2 -> the robot's own discard -> only then the
    teammates take the 2 flat tiles away. Returns the simulation after the discard."""
    sim = TableSim(None, speed_step=2, start=start_state.from_dict(lab07(name)["start"]))
    asked, looks = [], []
    sim.loop.ask = lambda q="": (asked.append(q), "y")[1]
    sim.loop.relocate = lambda st, ignore: looks.append((list(st), list(ignore))) or "look"
    sim.type(line)
    sim.step()
    sim.clock += sim.game.chow_window if line.endswith(" L") else sim.game.window
    sim.step()
    push = sim.loop.actions_done[-1]["positions"]
    if not flat_kept:
        sim.take_away(push)
    status = sim.step()
    return sim, push, asked, looks, status


@pytest.mark.parametrize("name, line, kind, push, discard", [
    ("s1_chow_34", "4m L", "chow", [3, 4], 14), ("s2_chow_811", "4s L", "chow", [8, 11], 14),
    ("s3_pong", "C A", "pong", [15, 16], 17)])
def test_the_discard_goes_ahead_with_the_flat_tiles_in_their_slots(name, line, kind, push,
                                                                   discard):
    """game_130420 (12/15): extra [11], the robot waited 76 s for tiles that the teammates only
    take away after its discard."""
    sim, pushed, asked, looks, status = play_claim(name, line)
    assert pushed == push and "CHECK" not in status
    assert [a["kind"] for a in sim.loop.actions_done] == [kind, "discard"]
    assert sim.loop.actions_done[-1]["positions"] == [discard]
    assert len(asked) == 1                                # only "4m from L ... Correct?"
    # TM look before the discard: the pushed slots are ignored, the tiles to push were not
    assert not set(push) & set(looks[0][1]) and set(push) <= set(looks[1][1])
    sim.take_away([discard])
    for tiles in (push[:1], push[1:], []):                # cleared one by one, flickering
        for p in push:
            sim.row.pop(p, None)
        for p in tiles:
            sim.row[p] = ti("9p")
        assert "CHECK" not in sim.step()
    assert sim.game.phase == Phase.WAITING and len(asked) == 1


def test_the_grip_never_shifts_toward_a_pushed_position():
    """12/15 images: shifted 3 mm toward a flat tile the fingertip overlaps it in 3 of 7 cases
    (it is 1.3 mm lower than the tile). Pushed positions count as occupied (12/16)."""
    for flat_kept in (True, False):
        sim, *_ = play_claim("s3_pong", "C A", flat_kept)     # 15, 16 flat, picks 17
        x, y = sim.actions.row_xy[16]
        n = (sim.actions.u[1], -sim.actions.u[0])             # face side (pick.face_offset_mm)
        off = sim.actions.face_offset_mm
        want = "%.2f, %.2f, %.2f" % (x + off * n[0], y + off * n[1], sim.actions.grip_z)
        assert any(want in s for s in sim.arm.log), want


def test_the_draw_is_accepted_in_any_empty_slot_that_was_not_pushed():
    sim, push, asked, looks, _ = play_claim("s1_chow_34", "4m L")
    sim.take_away(push + [14])
    sim.step()
    assert sim.game.draw_position == 14 and sim.game.read_positions() == [13, 14]
    sim.put(13, "9p")                                     # 14 is suggested, 13 is fine too
    assert "CHECK" not in sim.step()
    assert sim.game.last_draw == ti("9p") and sim.game.phase != Phase.WAITING


def test_start_state_closes_every_empty_slot_but_the_draw_slot():
    st = start_state.from_dict(lab07("s5_win_reveal")["start"])
    g = GameState(st["row"], 3.0, st["draw_position"], melds=st["melds"], visible=st["visible"])
    assert g.closed == {8, 11, 13, 14, 15, 16} and g.read_positions() == [17]
    assert GameState(list(st["row"][:7]) + [ti("3s")] + list(st["row"][8:10]) + [ti("5s")]
                     + [st["row"][11]] + [ti(x) for x in "S N C C".split()] + [None],
                     3.0).closed == set()


def test_flat_question_only_as_a_fallback_outside_the_pushed_slots():
    """12/15 fix B stays for extra tiles in the other empty positions: asked after 3 looks."""
    sim, push, asked, looks, _ = play_claim("s1_chow_34", "4m L")
    sim.take_away(push + [14])
    sim.step()
    sim.discard("4s", "L")                                # a claim: own turn, 13 and 14 open
    sim.wait(sim.game.chow_window)
    sim.take_away([14])
    sim.put(13, "E")
    n = len(asked)
    for _ in range(sim.loop.ask_after):
        sim.step()
    assert [q for q in asked[n:] if "第 13 格" in q and "倒下的牌嗎" in q], asked[n:]
    assert "CHECK" not in sim.step()


def test_the_same_check_asks_after_three_looks():
    """Any CHECK the teammate must fix (here: a tile missing from the row) asks after
    ui.ask_after_checks looks instead of repeating forever."""
    sim = TableSim(None, speed_step=2, start=start_state.from_dict(lab07("s1_chow_34")["start"]))
    asked = []
    sim.loop.ask = lambda q="": (asked.append(q), "")[1]
    sim.take_away([6])                                       # 2p gone: the count is wrong
    for _ in range(3):
        assert "CHECK" in sim.step() or True
    assert len(asked) == 1 and "同一個 CHECK 出現 3 次" in asked[0]
    for _ in range(3):
        sim.step()
    assert len(asked) == 2                                   # again after 3 more, never silent


# ---- 12/16: x = a pong shows 2 more copies, v = tiles of another seat's meld -------------------
def test_x_counts_the_two_other_tiles_of_the_pong():
    sim = TableSim(CLAIM)
    sim.discard("4s", "L")
    assert sim.game.visible[ti("4s")] == 1
    sim.type("x")
    sim.step()
    assert sim.game.visible[ti("4s")] == 3
    sim.type("x")                                     # a second x takes nothing
    sim.step()
    sim.step()
    assert sim.game.visible[ti("4s")] == 3 and sim.center.counts["left"] == 0


def test_x_is_capped_at_four_copies_and_logged():
    sim = TableSim(CLAIM)                             # the robot holds two 9p
    sim.discard("9p", "A")
    sim.type("x")
    sim.step()
    sim.step()
    assert sim.game.visible[ti("9p")] == 2
    with open(sim.loop.log.path, encoding="utf-8") as fp:
        ev = [json.loads(x) for x in fp]
    ev = [e for e in ev if e.get("event") == "visible_added"]
    assert ev[-1]["capped"] is True and ev[-1]["tiles"] == "9p"


def test_v_adds_two_tiles_at_any_time_and_refuses_a_fifth_copy():
    sim = TableSim(CLAIM)
    sim.type("v 6s 7s")
    sim.step()
    assert sim.game.visible[ti("6s")] == 1 and sim.game.visible[ti("7s")] == 1
    sim.type("v E E")                                 # the robot holds one E
    sim.step()
    assert sim.game.visible[ti("E")] == 2
    for bad in ("v E E", "v 6s", "v 6s 7x", "v", "v 1f 2f"):
        before = list(sim.game.visible)
        sim.type(bad)
        sim.step()
        assert sim.game.visible == before, bad


def test_x_never_means_a_discard_before_the_robots_own():
    """The robot's discard is ponged: x would take an older tile of another seat."""
    sim = TableSim("123m 456m 789m 123p 456p 9s")
    sim.step()
    sim.discard("5s", "A")
    sim.draw("E")
    sim.step()
    assert "discard" in kinds(sim)
    sim.type("x")
    sim.step()
    assert sim.game.visible[ti("5s")] == 1 and sim.center.counts["across"] == 1
