"""Effective tiles + discard policy, claim decisions."""
import random

import pytest

from helpers import random_hand
from mahjong.policy import (
    Action, decide_claim, decide_own_turn, effective_tiles, rank_discards, unseen_counts,
)
from mahjong.shanten import shanten
from mahjong.tiles import TileError, parse_counts, tile_index

NONE = [0] * 34


def V(text=""):
    return parse_counts(text) if text else list(NONE)


# ---- unseen / effective tiles ---------------------------------------------------
def test_unseen_counts():
    u = unseen_counts(V("11m E"), V("1m EE"))
    assert u[0] == 1 and u[27] == 1 and u[1] == 4


def test_impossible_state_rejected():
    with pytest.raises(TileError):
        unseen_counts(V("111m"), V("11m"))           # 5 copies of 1m


def test_effective_tiles_two_sided_wait():
    h = V("123m 456m 789m 123s 77s 45p")             # 16 tiles, ready on 3p / 6p
    s, eff = effective_tiles(h, 0, NONE)
    assert s == 0
    assert eff == {tile_index("3p"): 4, tile_index("6p"): 4}


def test_effective_tiles_respect_visible():
    h = V("123m 456m 789m 123s 77s 45p")
    s, eff = effective_tiles(h, 0, V("333p 6p"))
    assert eff == {tile_index("3p"): 1, tile_index("6p"): 3}


# ---- discards -------------------------------------------------------------------
def best(text, visible="", n_exposed=0):
    return rank_discards(V(text), n_exposed, V(visible))[0]


def test_discard_isolated_honor_keeps_ready():
    d = best("123m 456m 789m 123p 45p 77s E")
    # waits 3p (3 left, one is in 123p) + 6p (4 left)
    assert d.tile == tile_index("E") and d.shanten == 0 and d.n_effective == 7


def test_prefer_two_sided_over_closed_wait():
    # discard 7p -> 45p waits 3p/6p (8 tiles); discard 4p -> 57p waits 6p (4)
    d = best("123m 456m 789m 123s 77s 457p")
    assert d.tile == tile_index("7p") and d.n_effective == 8


def test_visible_tiles_change_the_choice():
    hand = "123m 456m 789m 123s 456s E S"            # keep the single with more copies left
    assert best(hand, visible="EE").tile == tile_index("E")
    assert best(hand, visible="SS").tile == tile_index("S")


def test_fifth_copy_wait_is_avoided():
    # discarding 9m leaves a "ready" hand that waits on a 5th 中 (0 tiles)
    d = best("234m 666p 444888s CCCC 9m")
    assert d.tile == tile_index("C") and d.n_effective == 3


def test_ranking_is_sorted_and_complete():
    rng = random.Random(40)
    for _ in range(50):
        h = random_hand(rng, list(range(34)), 17)
        ranked = rank_discards(h, 0, NONE)
        assert {d.tile for d in ranked} == {t for t in range(34) if h[t]}
        keys = [(d.shanten, -d.n_effective) for d in ranked]
        assert keys == sorted(keys)
        # best discard keeps the 17-tile shanten (a complete hand drops to ready)
        assert ranked[0].shanten == max(shanten(h), 0)


def test_own_turn_win_or_discard():
    a = decide_own_turn(V("123m 456m 789m 123p 456p 77s"), 0, NONE)
    assert a.kind == Action.WIN
    a = decide_own_turn(V("123m 456m 789m 123p 45p 77s E"), 0, NONE)
    assert a.kind == Action.DISCARD and a.tiles == [tile_index("E")]


def test_own_turn_wrong_size_is_error():
    with pytest.raises(ValueError):
        decide_own_turn(V("123m 456m 789m 123p 45p 77s"), 0, NONE)   # 16 tiles


# ---- claims ---------------------------------------------------------------------
def claim(hand, tile, seat, visible="", n_exposed=0):
    vis = V(visible)
    t = tile_index(tile)
    vis[t] += 1                                       # the offered tile is on the table
    return decide_claim(V(hand), n_exposed, vis, t, seat)


def test_win_on_discard_any_seat():
    for seat in ("left", "across", "right"):
        a = claim("123m 456m 789m 123p 45p 77s", "3p", seat)
        assert a.kind == Action.WIN


def test_win_beats_pong():
    # ready on 7s / 8s (two pairs, 對碰): 7s completes 777s + 88s, so WIN, not PONG
    a = claim("123m 456m 789m 123p 77s 88s", "7s", "across")
    assert a.kind == Action.WIN


def test_pong_when_it_lowers_shanten():
    hand = "123m 456m 789m EE 13p 5s CF"             # 16 tiles, shanten 2
    assert shanten(V(hand)) == 2
    a = claim(hand, "E", "across")
    assert a.kind == Action.PONG and a.tiles == [tile_index("E")] * 2
    assert a.shanten_after == 1


def test_chow_only_from_left():
    hand = "123m 456m 789m 13p EE 5s CF"
    assert claim(hand, "2p", "left").kind == Action.CHOW
    assert claim(hand, "2p", "across").kind == Action.PASS
    assert claim(hand, "2p", "right").kind == Action.PASS


def test_chow_uses_the_right_tiles():
    a = claim("123m 456m 789m 13p EE 5s CF", "2p", "left")
    assert sorted(a.tiles) == [tile_index("1p"), tile_index("3p")]
    assert a.shanten_after == 1


def test_no_chow_on_honors():
    # E + W in hand, S offered from the left: honors never form sequences
    a = claim("123m 456m 789m 13p 55s EWF", "S", "left")
    assert a.kind == Action.PASS


def test_pass_when_claim_does_not_help():
    # ready on 3p / 6p (8 tiles); ponging 7s leaves a single wait (3 tiles)
    a = claim("123m 456m 789m 123s 77s 45p", "7s", "across")
    assert a.kind == Action.PASS


def test_best_claim_is_chosen():
    # 3p from the left: pong 33p -> ready on 3p/6p (1 + 4 = 5 tiles);
    # chow 345p -> ready on 3p/E (1 + 2 = 3 tiles). Pong is better.
    a = claim("123m 456m 789m 33p 45p EE F", "3p", "left")
    assert a.kind == Action.PONG
    assert (a.shanten_after, a.n_effective_after) == (0, 5)


def test_claim_wrong_size_is_error():
    with pytest.raises(ValueError):
        claim("123m 456m 789m 123p 45p 77s E", "E", "across")   # 17 tiles
    with pytest.raises(ValueError):
        claim("123m 456m 789m 123p 45p 77s", "E", "nowhere")
