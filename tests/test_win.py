"""Win check. Hand = 5 melds + 1 pair (exposed melds count as melds)."""
import random
from functools import lru_cache

import pytest

from mahjong.rules import is_complete, is_win, win_decomposition
from mahjong.tiles import parse_counts

from helpers import MELDS, meld_tiles, random_complete_hand


def W(text, n_exposed=0):
    return is_win(parse_counts(text), n_exposed)


# ---- prepared hands -------------------------------------------------------
@pytest.mark.parametrize("hand", [
    "123m 456m 789m 123p 456p 77s",           # all sequences
    "111m 999m 111p 999p 111s 99s",           # all triplets
    "EEE SSS WWW NNN CCC FF",                 # all honors
    "234m 234m 234m 567p 888s PP",            # repeated sequence
    "11123m 456p 789p 123s EEE",              # pair is 11m, not EE
    "112233m 445566p 77s 888s",               # 2 x 123m, 2 x 456p, 888s, pair 77s
    "111222333m 456p 789p 55s",               # triplets or sequences both work
    "111123456m 789p 123s EE",                # all 4 x 1m: 111m + 123m + 456m
])
def test_winning_hands(hand):
    assert W(hand)


@pytest.mark.parametrize("hand", [
    "123m 456m 789m 123p 456p 78s",           # last pair missing
    "ESW 123m 456m 789m 123p 55p",            # honors never form sequences
    "89m 1p 123s 456s 789s EEE CC",           # no wrap-around / no cross-suit sequence
    "11m 22m 33p 44p 55s 66s 77s 88s E",      # 8 pairs + 1, not a standard hand
    "11m 22m 33p 44p 55s 66s 77s EEE",        # 7 pairs + triplet (special hand, out of scope)
    "13m 456m 789m 123p 456p 77s 2s",         # 1-3 gap
    "11112345m 789p 123s EEE",                # 4 x 1m cannot all be used
])
def test_non_winning_hands(hand):
    assert not W(hand)


def test_greedy_lowest_triplet_trap():
    # Taking 111m as a triplet first fails; 11m pair + 123m is the only split.
    counts = parse_counts("11123m 456p 789p 123s EEE")
    pair, melds = win_decomposition(counts, 5)
    assert pair == 0
    assert ("seq", 0) in melds


def test_exposed_melds():
    assert W("123m 456p 789s EE", n_exposed=2)          # 11 concealed tiles
    assert W("EE", n_exposed=5)
    assert not W("EF", n_exposed=5)
    assert W("55m", n_exposed=5)


def test_wrong_tile_count_is_an_error():
    with pytest.raises(ValueError):
        W("123m 456m 789m 123p 456p 7s")               # 16 tiles, no exposed melds
    with pytest.raises(ValueError):
        W("123m 456m 789m 123p 456p 77s", n_exposed=1)
    with pytest.raises(ValueError):
        is_win(parse_counts("EE"), n_exposed=6)


# ---- random tests against an independent reference ----------------------
@lru_cache(maxsize=None)
def ref_complete(counts, n_melds):
    """Different algorithm: try removing ANY pair/meld, not only the lowest tile."""
    if n_melds == 0:
        return sum(counts) == 2 and max(counts) == 2
    c = list(counts)
    for kind, t in MELDS:
        ts = meld_tiles(kind, t)
        if all(c[x] >= ts.count(x) for x in set(ts)):
            for x in ts:
                c[x] -= 1
            ok = ref_complete(tuple(c), n_melds - 1)
            for x in ts:
                c[x] += 1
            if ok:
                return True
    return False


def test_random_constructed_hands_all_win():
    rng = random.Random(1)
    for _ in range(3000):
        assert is_win(random_complete_hand(rng))


def test_random_near_win_hands_match_reference():
    """Swap one tile of a winning hand (some stay winning, most do not)."""
    rng = random.Random(2)
    n_win = 0
    for _ in range(3000):
        c = random_complete_hand(rng)
        out = rng.choice([t for t in range(34) if c[t] > 0])
        c[out] -= 1
        inn = rng.choice([t for t in range(34) if c[t] < 4])
        c[inn] += 1
        got = is_win(c)
        assert got == ref_complete(tuple(c), 5), c
        n_win += got
    assert 0 < n_win < 3000          # the test really sees both outcomes


def test_random_one_suit_hands_match_reference():
    """Dense single-suit hands (many overlapping sequences) are the hard case."""
    rng = random.Random(3)
    n_win = 0
    for _ in range(3000):
        c = [0] * 34
        while sum(c) < 17:
            t = rng.randrange(9)
            if c[t] < 4:
                c[t] += 1
        got = is_complete(c, 5)
        assert got == ref_complete(tuple(c), 5), c
        n_win += got
    assert n_win > 0
