"""Tai of a winning hand (mahjong/scoring.py). The values are common rules, house rules vary
(config scoring.values; flowers = seat flowers only, no dealer tai: set 12/11);
these tests check which items are found, with the shipped values."""
import json

import pytest

from common.config import DEFAULT_PATH, Config
from mahjong import scoring as sc
from mahjong.tiles import parse_counts, parse_tiles, tile_index as ti

V = Config.load(DEFAULT_PATH).get("scoring.values", dict)


def run(text, win, melds=(), drawn=True, flowers="", **kw):
    ms = [(k, parse_tiles(t)) for k, t in melds]
    return sc.score(parse_counts(text), ms, ti(win), drawn, parse_tiles(flowers), V, **kw)


def keys(s):
    return {i.key: i.tai for i in s.items}


def test_every_item_has_a_value_in_the_config():
    assert set(sc.check_values(V)) == set(sc.NAMES)
    with pytest.raises(sc.ScoringError, match="no value"):
        sc.check_values({k: 1 for k in list(sc.NAMES)[1:]})
    for bad in (-1, 1.5, "2", True):
        with pytest.raises(sc.ScoringError):
            sc.check_values(dict(V, dragon=bad))


def test_concealed_and_self_drawn():
    h = "123m 456m 789p 234s 678s 55p"
    assert keys(run(h, "4m")) == {"concealed_self_drawn": V["concealed_self_drawn"]}
    k = keys(run(h, "4m", drawn=False))
    assert set(k) == {"concealed", "all_chows"}          # two-sided wait on 4m / 7m
    k = keys(run("456m 789p 234s 678s 55p", "4m", [("chow", "123m")]))
    assert k == {"self_drawn": V["self_drawn"]}


def test_single_wait_is_the_only_tile_type():
    h = "123m 456m 789p 234s 678s 55p"
    assert "single_wait" in keys(run(h, "5p", drawn=False))            # pair wait
    assert "single_wait" in keys(run(h, "2m", drawn=False))            # middle wait
    assert "single_wait" not in keys(run(h, "4m", drawn=False))


def test_all_chows_needs_no_flower_no_honor_and_a_discard():
    h = "123m 456m 789p 234s 678s 55p"
    assert "all_chows" not in keys(run(h, "4m", drawn=False, flowers="1f"))
    assert "all_chows" not in keys(run("123m 456m 789p 234s 678s EE", "4m", drawn=False))


def test_winds_and_dragons():
    k = keys(run("EEE WWW 123m 456p 789s 22s", "2m", drawn=False))
    assert k["round_wind"] == V["round_wind"] and k["seat_wind"] == V["seat_wind"]
    k = keys(run("CCC FFF 123m 456p 789s 22s", "2m", drawn=False))
    assert k["dragon"] == 2 * V["dragon"]
    k = keys(run("CCC FFF PP 123m 456p 789s", "2m", drawn=False))
    assert "small_dragons" in k and "dragon" not in k
    k = keys(run("CCC FFF PPP 123m 456p 22s", "2m", drawn=False))
    assert "big_dragons" in k and "dragon" not in k
    k = keys(run("EEE SSS WWW NN 123m 456p", "2m", drawn=False))
    assert "small_winds" in k and "seat_wind" not in k
    k = keys(run("EEE SSS WWW NNN 123m 55p", "2m", drawn=False))
    assert "big_winds" in k


def test_flushes_triplets_and_concealed_triplets():
    assert "full_flush" in keys(run("111m 234m 456m 678m 999m 55m", "5m"))
    assert "half_flush" in keys(run("111m 234m 456m 678m EEE 55m", "5m"))
    k = keys(run("EEE SSS WWW CCC FFF NN", "N"))
    assert "all_honors" in k and "all_triplets" in k and "five_concealed" in k
    h = "222m 555p 777s 123m 456s 99p"
    assert "three_concealed" in keys(run(h, "9p", drawn=False))
    # the triplet finished by a discard is not concealed
    assert "three_concealed" in keys(run(h, "2m", drawn=False))    # the 2m may complete 123m
    assert "three_concealed" not in keys(run(h, "7s", drawn=False))
    assert "three_concealed" in keys(run(h, "7s", drawn=True))


def test_flowers_of_the_west_seat():
    h = "123m 456m 789p 234s 678s 55p"
    assert keys(run(h, "4m", flowers="37f"))["own_flower"] == 2 * V["own_flower"]
    assert "own_flower" not in keys(run(h, "4m", flowers="12568f".replace("2", "4")))
    # shipped values (12/12): only the seat flowers, also with a full set or all 8
    assert V["flower_set"] == 0 and V["eight_flowers"] == 0
    for f in ("1234f 7f", "12345678f"):
        k = keys(run(h, "4m", flowers=f))
        assert k["own_flower"] == 2 * V["own_flower"]
        assert "flower_set" not in k and "eight_flowers" not in k
    # with values the set rules still work
    items = lambda f, **kw: {i.key: i.tai for i in sc._flower_items(
        parse_tiles(f), "W", dict(V, **kw))}
    assert items("1234f 7f", flower_set=2) == {"flower_set": 2, "own_flower": V["own_flower"]}
    assert items("12345678f", flower_set=2, eight_flowers=8) == {"eight_flowers": 8}


def test_only_the_flowers_with_the_seat_number_count():
    """Our set (data/photos/Mahjong.jpg): number 3 is printed on 秋 (3f) and 菊 (7f) = West."""
    from mahjong.tiles import tile_name_zh
    assert [tile_name_zh(ti(t)) for t in ("3f", "7f")] == ["秋", "菊"]
    h = "123m 456m 789p 234s 678s 55p"
    for k in range(1, 9):
        got = keys(run(h, "4m", flowers="%df" % k)).get("own_flower", 0)
        assert got == (V["own_flower"] if k in (3, 7) else 0), k


def test_the_best_decomposition_is_used():
    # 222333444 m = three triplets or three runs: the three concealed triplets pay more
    s = run("222333444m 678s 123p 99p", "9p", drawn=False)
    assert "three_concealed" in keys(s)
    n = sum(1 for _ in sc.decompositions(parse_counts("222333444m 678s 123p 99p"), 5))
    assert n == 2


def test_all_claimed_and_dealer_discard():
    melds = [("pong", "111m"), ("chow", "345p"), ("pong", "777s"), ("chow", "678m"),
             ("pong", "EEE")]
    k = keys(run("99p", "9p", melds, drawn=False, from_dealer=True))
    assert k["all_claimed"] == V["all_claimed"] and "single_wait" not in k
    assert V["from_dealer"] == 0 and "from_dealer" not in k          # no dealer tai (12/11)


def test_an_incomplete_hand_is_refused():
    with pytest.raises(sc.ScoringError, match="not a complete"):
        run("123m 456m 789p 234s 679s 55p", "4m")


def test_text_and_dict():
    s = run("EEE WWW 123m 456p 789s 22s", "2m", flowers="37f")
    assert s.lines_zh()[-1] == "合計 %d 台" % s.total
    d = json.loads(json.dumps(s.as_dict()))
    assert d["total"] == sum(i["tai"] for i in d["items"])
    assert all(i["en"].isascii() for i in d["items"])
