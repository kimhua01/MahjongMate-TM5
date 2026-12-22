"""Simulation: our policy vs. random discard."""
import random

from mahjong.shanten import shanten
from mahjong.simulate import (POLICIES, new_wall, p_ours, p_random, p_shanten_only, play,
                              run, summarize)
from mahjong.tiles import parse_counts


def test_wall_has_136_tiles_and_is_reproducible():
    w = new_wall(5)
    assert len(w) == 136 and all(w.count(t) == 4 for t in range(34))
    assert w == new_wall(5) and w != new_wall(6)


def test_policies_discard_a_tile_in_hand():
    rng = random.Random(0)
    hand = parse_counts("123m 456m 789m 123p 45p 77s E")
    for pol in (p_random, p_shanten_only, p_ours):
        for _ in range(5):
            y = pol(list(hand), [0] * 34, rng)
            assert hand[y] > 0
    assert p_ours(list(hand), [0] * 34, rng) == 27            # isolated E
    assert p_shanten_only(list(hand), [0] * 34, rng) == 27    # only E keeps shanten 0


def test_play_counts_draws_until_ready():
    """Replay the same game with the same policy: ready exactly at the reported draw."""
    wall = new_wall(3)
    draws, s_h, s0 = play(p_ours, wall, 60, random.Random(1))
    assert 1 <= draws <= 60
    hand = [0] * 34
    for t in wall[:16]:
        hand[t] += 1
    assert shanten(hand) == s0 > 0
    visible = [0] * 34
    for k in range(1, draws + 1):
        hand[wall[15 + k]] += 1
        y = p_ours(hand, visible, random.Random(1))
        hand[y] -= 1
        visible[y] += 1
        assert (shanten(hand) == 0) == (k == draws)


def test_ready_at_deal_is_zero_draws():
    deal = [t for t in range(34) for _ in range(parse_counts("123m 456m 789m 123p 45p 77s")[t])]
    wall = deal + new_wall(1)[:120]
    assert play(p_random, wall, 60, random.Random(0)) == (0, 0, 0)


def test_censored_value_when_never_ready():
    # 3 draws are too few for random discard: some games must come back censored (= 4)
    res = run(5, seed=2, max_draws=3, policies=["random"])
    assert all(d in range(0, 5) for d, _, _ in res["random"])
    assert any(d == 4 for d, _, _ in res["random"])           # 3 draws + 1 = not ready


def test_ours_beats_random_and_shanten_only_on_small_sample():
    res = run(30, seed=11, max_draws=60)
    s = summarize(res, 60, 16)
    assert s["ours"]["mean_draws_censored"] < s["random"]["mean_draws_censored"]
    assert s["ours"]["mean_draws_censored"] <= s["shanten_only"]["mean_draws_censored"]
    assert s["paired_draws_random_minus_ours"]["mean"] > 0
    assert set(POLICIES) == {"random", "shanten_only", "ours"}
