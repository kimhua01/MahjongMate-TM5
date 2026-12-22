"""Shanten (向聽數) tests.

Ground truth = brute force: shanten(h) = min over complete hands W of
|W minus h| - 1 (tiles to swap in, minus one). Like the formula, the ground
truth ignores the 4-copy limit; a wait on a 5th copy is handled by the
effective-tile count, not by shanten.
"""
import itertools
import random

import numpy as np
import pytest

from helpers import random_complete_hand, random_hand
from mahjong.rules import is_complete, is_win
from mahjong.shanten import shanten, shanten_n
from mahjong.tiles import parse_counts

ALL = list(range(34))


# ---- brute force ground truth ------------------------------------------------
def all_complete_hands(universe, n_melds):
    """Every count vector of n_melds melds + 1 pair built from `universe` tiles."""
    uni = set(universe)
    melds = [[t] * 3 for t in universe]
    melds += [[t, t + 1, t + 2] for t in universe
              if t < 27 and t % 9 <= 6 and t + 1 in uni and t + 2 in uni]
    out = set()
    for combo in itertools.combinations_with_replacement(range(len(melds)), n_melds):
        base = [0] * 34
        for k in combo:
            for x in melds[k]:
                base[x] += 1
        for p in universe:
            c = list(base)
            c[p] += 2
            out.add(tuple(c))
    return np.array(sorted(out), dtype=np.int16)


def brute_shanten(hand, complete):
    h = np.array(hand, dtype=np.int16)
    return int(np.maximum(complete - h, 0).sum(axis=1).min()) - 1


# two partial suits + two honors, so blocks meet suit borders
SMALL_UNI = list(range(0, 6)) + list(range(9, 14)) + [27, 31]


@pytest.mark.parametrize("n_melds", [1, 2, 3])
def test_small_hands_exact_vs_brute_force(n_melds):
    complete = all_complete_hands(SMALL_UNI, n_melds)
    rng = random.Random(10 + n_melds)
    for size in (3 * n_melds + 1, 3 * n_melds + 2):
        for _ in range(400):
            h = random_hand(rng, SMALL_UNI, size)
            assert shanten_n(h, n_melds) == brute_shanten(h, complete), (h, size)


def test_full_size_one_suit_exact_vs_brute_force():
    """n = 5 (the real hand size) in one suit: dense, many overlapping blocks."""
    uni = list(range(9))
    complete = all_complete_hands(uni, 5)
    rng = random.Random(20)
    seen = set()
    for size in (16, 17):
        for _ in range(500):
            h = random_hand(rng, uni, size)
            s = shanten_n(h, 5)
            assert s == brute_shanten(h, complete), (h, size)
            seen.add(s)
    assert len(seen) >= 3      # covers several shanten levels


def test_full_size_one_suit_plus_honors_exact():
    uni = list(range(9)) + [27, 28]
    complete = all_complete_hands(uni, 5)
    rng = random.Random(21)
    for _ in range(300):
        h = random_hand(rng, uni, 16)
        assert shanten_n(h, 5) == brute_shanten(h, complete), h


# ---- prepared hands ----------------------------------------------------------
@pytest.mark.parametrize("text, expected", [
    ("123m 456m 789m 123p 456p 77s", -1),     # win (17 tiles)
    ("123m 456m 789m 123p 456p 7s", 0),       # single wait (單吊)
    ("123m 456m 789m 123p 45p 77s", 0),       # two-sided wait
    ("123m 456m 789m 123p 77s 88s", 0),       # two pairs wait (對碰)
    ("123m 456m 789m 12p 45p 77s E", 1),      # 3 melds, 2 partials, pair
    ("147m 258p 369s ESWNCFP", 10),           # 16 isolated tiles: worst case
])
def test_prepared(text, expected):
    assert shanten(parse_counts(text)) == expected


# ---- properties on random full hands (all 34 types) ------------------------
def test_minus_one_iff_win():
    rng = random.Random(30)
    for _ in range(2000):
        h = random_hand(rng, ALL, 17)
        assert (shanten(h) == -1) == is_win(h)
    for _ in range(500):
        assert shanten(random_complete_hand(rng)) == -1


def test_zero_iff_some_tile_completes():
    """shanten 0 <=> some real tile completes the hand, except a wait on a 5th copy.

    Example: 'CCCC' + 4 melds reads as CCC + single C waiting on C, but all four
    中 are already held. Shanten (like the brute force) ignores copy limits; the
    effective-tile count is 0 for such a hand, so the policy sees it as useless.
    """
    rng = random.Random(31)
    n_ready = n_fifth = 0
    for _ in range(1500):
        # winning hand minus one tile, and half the time one more random swap
        h = random_complete_hand(rng)
        h[rng.choice([t for t in ALL if h[t]])] -= 1
        if rng.random() < 0.5:
            h[rng.choice([t for t in ALL if h[t]])] -= 1
            h[rng.randrange(34)] += 1
        s = shanten(h)
        completes = any(h[t] < 4 and is_complete(h[:t] + [h[t] + 1] + h[t + 1:], 5)
                        for t in ALL)
        if completes:
            assert s == 0, h
        elif s == 0:
            assert 4 in h, h          # only a 5th-copy wait may be "ready" with no tile
            n_fifth += 1
        n_ready += s == 0
    assert 0 < n_ready < 1500
    assert n_fifth < 0.01 * 1500      # rare: 2 of 1500 when this test was written


def test_fifth_copy_wait_is_shanten_zero():
    assert shanten(parse_counts("234m 666p 444888s CCCC")) == 0


def test_draw_discard_changes_by_at_most_one():
    rng = random.Random(32)
    for _ in range(300):
        h = random_hand(rng, ALL, 16)
        s = shanten(h)
        h17 = list(h)
        h17[rng.randrange(34)] += 1
        for y in ALL:
            if h17[y]:
                h16 = list(h17)
                h16[y] -= 1
                assert abs(shanten(h16) - s) <= 1


def test_17_tile_shanten_equals_best_discard():
    rng = random.Random(33)
    for _ in range(300):
        h = random_hand(rng, ALL, 17)
        s17 = shanten(h)
        if s17 == -1:
            continue
        best = min(shanten(h[:y] + [h[y] - 1] + h[y + 1:]) for y in ALL if h[y])
        assert s17 == best


def test_exposed_melds():
    c = parse_counts("123m 456p 78s EE")            # 10 concealed, 2 exposed melds
    assert shanten(c, n_exposed=2) == 0
    assert shanten(parse_counts("E"), n_exposed=5) == 0
    with pytest.raises(ValueError):
        shanten(parse_counts("123m"), n_exposed=0)
