"""Game state machine: count rule on the 17-position row + discard zones."""
import pytest

from mahjong.game import N_POSITIONS, GameState, Phase, Snapshot
from mahjong.tiles import parse_tiles, tile_index

WINDOW = 3.0
T = tile_index


def game(hand, **kw):
    """Tiles of `hand` at positions 1, 2, ...; the rest empty."""
    tiles = parse_tiles(hand)
    return GameState(tiles + [None] * (N_POSITIONS - len(tiles)), WINDOW, **kw)


def see(g, draw=None, missing=(), extra=(), offsets=None, **zones):
    """Snapshot of the model's row (+ a drawn tile at the draw position), with zones
    given as seat=(count, "tile")."""
    standing = set(g.occupied()) - set(missing) | set(extra)
    reads = {}
    if draw is not None:
        standing.add(g.draw_position)
        reads[g.draw_position] = T(draw)
    z = {k: (c, None if t is None else T(t)) for k, (c, t) in zones.items()}
    return Snapshot(sorted(standing), reads, z, offsets or {})


def confirm(g, now=0.0, **zones):
    """Snapshot after an action: the row as the model has it."""
    return g.update(see(g, **zones), now)


READY = "123m 456m 789m 123p 45p 77s"        # ready on 3p / 6p
PONG_HAND = "123m 456m 789m EE 13p 5s CF"     # E E at positions 10, 11; C at 15
CHOW_HAND = "123m 456m 789m 13p EE 5s CF"     # 1p, 3p at positions 10, 11


# ---- start and count rule --------------------------------------------------------
def test_start_16_tiles_waits_and_draws_into_position_17():
    g = game(READY)
    assert g.phase == Phase.WAITING and g.draw_position == 17
    assert g.read_positions() == [17]
    assert confirm(g) == [] and g.status == "waiting"


def test_draw_into_gap_discard_then_self_drawn_win():
    g = game("123m 456m 789m 123p 45p 7s E")  # E at position 16
    c = g.update(see(g, draw="7s"), 0)
    assert len(c) == 1 and c[0].kind == "discard"
    assert c[0].tiles == [T("E")] and c[0].positions == [16]
    assert "position 16" in c[0].teammate
    assert g.row[16] == T("7s") and g.row[15] is None
    assert g.draw_position == 16 and g.phase == Phase.DISCARDED
    assert confirm(g, 1) == [] and g.phase == Phase.WAITING     # position 16 seen empty
    c = g.update(see(g, draw="3p"), 2)
    assert c[0].kind == "reveal" and c[0].positions == list(range(1, 18))
    assert g.phase == Phase.GAME_OVER
    assert g.update(see(g), 3) == []


def test_dealer_with_17_tiles_acts_first():
    g = game("123m 456m 789m 123p 45p 77s E")
    assert g.phase == Phase.OWN_TURN and g.read_positions() == []
    c = confirm(g)
    assert c[0].kind == "discard" and c[0].positions == [17]
    assert g.draw_position == 17


@pytest.mark.parametrize("missing, extra, msg", [
    ((3,), (), "15 standing tiles, expected 16"),
    ((3, 4), (), "14 standing tiles"),
    ((), (), None),
])
def test_wrong_count_is_check_and_no_motion(missing, extra, msg):
    g = game(READY)
    out = g.update(see(g, missing=missing, extra=extra), 0)
    assert out == []
    if msg:
        assert g.status.startswith("CHECK: " + msg)
    else:
        assert g.status == "waiting"


def test_tile_missing_and_tile_at_the_gap_is_check():
    g = game(READY)
    g.update(see(g, draw="E"), 0)               # E drawn into 17 and discarded at once
    assert g.draw_position == 17
    confirm(g, 1)
    assert g.update(Snapshot(sorted(set(g.occupied()) - {5} | {17}), {17: T("S")}), 2) == []
    assert g.status.startswith("CHECK")


def test_draw_goes_into_any_gap_but_never_counts_at_a_pong_position():
    g = game(PONG_HAND)
    g.update(see(g, across=(1, "E")), 0)
    g.update(see(g, across=(1, "E")), 3.0)      # pong: positions 10, 11 empty
    confirm(g, 4.0, across=(1, "E"))            # discard C at 15
    confirm(g, 5.0)                             # 15 seen empty
    assert g.draw_position == 15
    assert g.closed == {10, 11} and g.read_positions() == [15, 17]
    flat = Snapshot(g.occupied() + [10], {10: T("9s")})          # whatever is seen at 10
    assert g.update(flat, 6.0) == [] and "CHECK" not in g.status
    # 12/16: the draw may stand in any other empty position (15 is only suggested)
    ok = g.update(Snapshot(g.occupied() + [10, 17], {17: T("9s")}), 7.0)
    assert ok and ok[0].kind == "discard" and g.last_draw == T("9s")
    assert [e for e in g.events if e["event"] == "draw"][-1]["position"] == 17


def test_draw_in_another_gap_before_the_discard_was_confirmed():
    g = game("123m 456m 789m 123p 456p S")
    g.update(see(g, across=(1, "E")), 0)
    g.gaps.insert(0, 5)                          # a second gap (as after a claim)
    g.row[4] = None
    g.phase, g.last_discard = Phase.DISCARDED, 17
    assert g.update(Snapshot(g.occupied() + [5]), 1.0) == [] and g.phase == Phase.WAITING
    assert "CHECK" not in g.status


def test_same_count_but_moved_tile_is_check():
    g = game(READY)
    g.update(see(g, draw="E"), 0)
    confirm(g, 1)                               # 17 empty again
    moved = Snapshot([p for p in g.occupied() if p != 3] + [17])
    # 16 tiles but one moved from 3 to 17: looks like a draw count, wrong positions
    assert g.update(moved, 2) == [] and g.status.startswith("CHECK")


def test_discard_still_standing_is_check_until_it_is_gone():
    g = game("123m 456m 789m 123p 45p 7s E")
    g.update(see(g, draw="7s"), 0)              # discard at 16
    stuck = Snapshot(g.occupied() + [16])
    assert g.update(stuck, 1) == [] and "position 16 still has" in g.status
    assert g.update(stuck, 2) == []             # still no motion
    assert confirm(g, 3) == [] and g.phase == Phase.WAITING


def test_draw_needs_a_read():
    g = game(READY)
    snap = Snapshot(g.occupied() + [17], {})
    assert g.update(snap, 0) == [] and "no webcam read" in g.status
    assert g.update(see(g, draw="E"), 1)[0].kind == "discard"


def test_impossible_draw_read_is_rejected_then_fixed():
    g = game(READY)                                     # holds 7s 7s
    g.update(see(g, across=(1, "7s")), 0)               # pass
    g.update(see(g, across=(1, "7s"), right=(1, "7s")), 1)   # 4 x 7s accounted for
    assert g.update(see(g, draw="7s"), 2) == []         # a 5th 7s: misread
    assert g.status.startswith("CHECK: read at position 17 rejected")
    assert g.update(see(g, draw="6p"), 3)[0].kind == "reveal"


# ---- discards in the zones -----------------------------------------------------------
def test_pass_nods_at_once_and_counts_visible():
    g = game(READY)
    c = g.update(see(g, across=(1, "E")), 0)
    assert [x.kind for x in c] == ["nod"]
    assert g.visible[T("E")] == 1
    assert g.update(see(g, across=(1, "E")), 1) == []    # same count: no new event


def test_tile_in_the_robots_zone_never_opens_a_claim():
    g = game(READY)                                      # 6p would win
    assert g.update(see(g, robot=(1, "6p")), 0) == []
    assert g.phase == Phase.WAITING and g.visible[T("6p")] == 0
    assert any(e["event"] == "robot_zone" for e in g.events)
    assert g.update(see(g, robot=(1, "6p"), left=(1, "6p")), 1)[0].kind == "reveal"


def test_win_on_discard_at_once():
    g = game(READY)
    c = g.update(see(g, right=(1, "6p")), 0)
    assert c[0].kind == "reveal" and c[0].positions == list(range(1, 17))
    assert g.phase == Phase.GAME_OVER


def test_pong_waits_the_window_then_discards_after_the_count_is_confirmed():
    g = game(PONG_HAND)
    assert g.update(see(g, across=(1, "E")), 0.0) == []
    assert g.phase == Phase.CLAIM_WINDOW
    assert g.update(see(g, across=(1, "E")), 2.9) == []
    c = g.update(see(g, across=(1, "E")), 3.0)[0]
    assert c.kind == "pong" and c.positions == [10, 11]
    assert "meld area" in c.teammate
    assert g.melds[0] == ("pong", [T("E")] * 3) and g.phase == Phase.OWN_TURN
    # another tile missing: CHECK, no discard
    assert g.update(Snapshot(g.occupied()[1:] + [10, 11]), 4.0) == []
    assert g.status.startswith("CHECK: 13 standing tiles, expected 14")
    # 12/16: the flat tiles still lie at 10, 11 -> the discard goes ahead
    c = g.update(Snapshot(g.occupied() + [10, 11]), 5.0)[0]
    assert c.kind == "discard" and c.tiles == [T("C")] and c.positions == [15]
    assert g.n_concealed() == 13 and g.visible[T("E")] == 3
    confirm(g, 6.0)
    assert g.phase == Phase.WAITING and g.draw_position == 15    # not 10 or 11


def test_turn_after_a_claim_is_marked_and_discards():
    g = game(PONG_HAND)
    g.update(see(g, across=(1, "E")), 0)
    g.update(see(g, across=(1, "E")), 3.0)
    assert confirm(g, 4.0)[0].kind == "discard"
    turn = [e for e in g.events if e["event"] == "own_turn"]
    assert turn[-1]["after_claim"] is True


def test_chow_from_left():
    g = game(CHOW_HAND)
    assert g.update(see(g, left=(1, "2p")), 0) == []
    c = g.update(see(g, left=(1, "2p")), 3.2)[0]
    assert c.kind == "chow" and c.positions == [10, 11]
    assert confirm(g, 4)[0].kind == "discard"
    assert g.melds[0][0] == "chow" and sorted(g.melds[0][1]) == [T("1p"), T("2p"), T("3p")]


def test_no_chow_from_across():
    g = game(CHOW_HAND)
    assert g.update(see(g, across=(1, "2p")), 0)[0].kind == "nod"


def test_chow_cancelled_by_pong():
    g = game(CHOW_HAND)
    assert g.update(see(g, left=(1, "2p")), 0) == []
    assert g.update(see(g, left=(0, None)), 1.5) == []     # another seat took the tile
    assert g.phase == Phase.WAITING
    assert g.update(see(g, left=(0, None)), 4.0) == []     # no late claim
    assert any(e["event"] == "claim_cancelled" for e in g.events)


def test_pong_cancelled_when_another_seat_wins():
    g = game(PONG_HAND)
    g.update(see(g, right=(2, "E"), left=(1, "9s")), 0)
    assert g.update(see(g, right=(1, "5m"), left=(1, "9s")), 2.0) == []
    assert g.update(see(g, right=(1, "5m"), left=(1, "9s")), 3.5) == []
    assert g.phase == Phase.WAITING and g.n_exposed == 0


def test_draw_during_window_cancels_claim():
    g = game(PONG_HAND)
    g.update(see(g, across=(1, "E")), 0)
    c = g.update(see(g, draw="9p", across=(1, "E")), 1.0)
    assert c[0].kind == "discard" and g.pending is None


def test_offsets_go_into_the_command():
    g = game(PONG_HAND)
    g.update(see(g, across=(1, "E")), 0)
    c = g.update(see(g, across=(1, "E"), offsets={10: 1.5, 11: -2.0, 3: 0.5}), 3.0)[0]
    assert c.offsets == {10: 1.5, 11: -2.0}


# ---- human side of the claim window ------------------------------------------------
def test_window_starts_when_the_robot_has_seen_the_tile():
    g = game(PONG_HAND)
    assert g.update(see(g), 10.0) == []
    assert g.update(see(g, across=(1, "E")), 10.5) == []      # first confirmed sight
    assert g.status.startswith("SEEN E from 對家")
    assert g.update(see(g, across=(1, "E")), 13.4) == []
    assert g.update(see(g, across=(1, "E")), 13.5)[0].kind == "pong"
    assert g.status == "robot PONG E from 對家"


def test_seen_status_does_not_reveal_the_claim():
    claim = game(PONG_HAND)
    claim.update(see(claim, across=(1, "E")), 0)               # robot will pong
    other = game(PONG_HAND)
    other.update(see(other, across=(1, "S")), 0)               # robot passes (nods)
    assert claim.status == "SEEN E from 對家: window (win / pong: take it now; chow: wait)"
    assert other.status == "SEEN S from 對家: robot passes"


def test_human_pong_beats_robot_chow():
    g = game(CHOW_HAND)
    g.update(see(g, left=(1, "2p")), 0)
    assert g.update(see(g, left=(0, None)), 2.0) == []
    assert g.update(see(g, left=(0, None)), 3.5) == [] and g.n_exposed == 0


def test_robot_pong_beats_human_chow():
    g = game(PONG_HAND)
    g.update(see(g, left=(1, "E")), 0)
    assert g.update(see(g, left=(1, "E")), 3.0)[0].kind == "pong"


def test_check_during_the_window_delays_but_keeps_the_claim():
    g = game(PONG_HAND)
    g.update(see(g, across=(1, "E")), 0)
    assert g.update(see(g, missing=(1,), across=(1, "E")), 3.0) == []   # webcam CHECK
    assert g.update(see(g, across=(1, "E")), 3.5)[0].kind == "pong"


def test_pong_skips_seats_no_discard_counting():
    """Robot discards; 上家 pongs it and discards at once; then the robot draws."""
    g = game("123m 456m 789m 123p 45p 7s E")
    assert g.update(see(g, draw="7s"), 0)[0].kind == "discard"      # robot discards E
    confirm(g, 1, robot=(1, "E"))
    assert g.update(see(g, robot=(0, None), left=(1, "9s")), 2)[0].kind == "nod"
    assert g.update(see(g, draw="6p", left=(1, "9s")), 6)[0].kind == "reveal"


# ---- overrides and setup -------------------------------------------------------------
def test_override_own_turn_and_game_over():
    g = game(READY)
    c = g.override_own_turn(T("E"))
    assert c[0].kind == "discard" and c[0].positions == [17]
    g.override_game_over()
    assert g.update(see(g, draw="3p"), 1) == []


def test_override_reset():
    g = game(READY)
    vis = [0] * 34
    for t in (T("E"), T("E"), T("E")):
        vis[t] += 1
    row = parse_tiles("123m 456m 789m 45p 77s") + [None] * 4
    with pytest.raises(ValueError, match="draw_position"):
        g.override_reset(row, [("pong", [T("E")] * 3)], vis)
    g.override_reset(row, [("pong", [T("E")] * 3)], vis, draw_position=14)
    assert g.n_exposed == 1 and g.n_concealed() == 13 and g.draw_position == 14
    with pytest.raises(ValueError):
        g.override_reset(parse_tiles("123m") + [None] * 14, [], [0] * 34)


def test_bad_setup():
    with pytest.raises(ValueError):
        GameState(parse_tiles("123m"), WINDOW)                       # not 17 positions
    with pytest.raises(ValueError, match="expected 16"):
        game("123m 456m 789m 123p 45p")
    with pytest.raises(ValueError):
        GameState(parse_tiles(READY) + [None], -1)


def test_every_decision_is_logged():
    g = game(PONG_HAND)
    g.update(see(g, across=(1, "E")), 0)
    g.update(see(g, across=(1, "E")), 3)
    confirm(g, 4, across=(1, "E"))
    kinds = [e["event"] for e in g.events]
    assert kinds == ["discard_seen", "pong", "own_turn", "discard"]


def test_claims_off_counts_the_discard_but_never_acts():
    """Minimum (game.claims_enabled false): a winning / pong-able discard is only seen."""
    g = game(READY, claims=False)
    assert g.update(see(g, left=(1, "3p")), 0) == []           # would be a win on a discard
    assert g.visible[T("3p")] == 1 and g.phase == Phase.WAITING
    assert "claims off" in g.status and "position 17" in g.status
    assert any(e["event"] == "discard_seen" and e["decision"] == "win" for e in g.events)
    c = g.update(see(g, left=(1, "3p"), draw="6p"), 1)          # self-drawn win still works
    assert c[0].kind == "reveal" and g.phase == Phase.GAME_OVER
