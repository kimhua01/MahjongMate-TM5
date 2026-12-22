import pytest

from mahjong.tiles import (
    N_ALL, N_TYPES, TileError, counts_to_str, counts_to_zh, is_honor, is_suited,
    number_of, parse_counts, parse_tiles, suit_of, tile_index, tile_name,
    tile_name_zh, tiles_to_str, to_counts,
)


def test_index_table_matches_the_tile_order():
    assert tile_name(0) == "1m" and tile_name(8) == "9m"
    assert tile_name(9) == "1p" and tile_name(17) == "9p"
    assert tile_name(18) == "1s" and tile_name(26) == "9s"
    assert [tile_name(t) for t in range(27, 34)] == list("ESWNCFP")
    assert [tile_name_zh(t) for t in range(27, 34)] == list("東南西北中發白")
    assert tile_name(34) == "1f" and tile_name(41) == "8f"
    assert tile_name_zh(0) == "一萬" and tile_name_zh(13) == "五筒"
    assert tile_name_zh(18) == "一條" and tile_name_zh(34) == "春"


def test_name_roundtrip_all_42():
    for t in range(N_ALL):
        assert tile_index(tile_name(t)) == t


def test_parse_example_from_plan():
    tiles = parse_tiles("123m 456p 77s EEE")
    assert tiles == [0, 1, 2, 12, 13, 14, 24, 24, 27, 27, 27]
    counts = parse_counts("123m 456p 77s EEE")
    assert sum(counts) == 11 and counts[27] == 3 and counts[24] == 2
    assert counts_to_str(counts) == "123m 456p 77s EEE"


def test_canonical_string_sorts():
    assert tiles_to_str(parse_tiles("P E 9s 1m 5p 1m")) == "11m 5p 9s EP"
    assert counts_to_zh(parse_counts("1m E")) == "一萬 東"


def test_suit_number_helpers():
    assert suit_of(0) == 0 and suit_of(9) == 1 and suit_of(26) == 2
    assert suit_of(27) == 3 and suit_of(40) == 4
    assert number_of(13) == 5 and number_of(30) == 0
    assert is_suited(26) and not is_suited(27) and is_honor(33) and not is_honor(34)


@pytest.mark.parametrize("bad", ["0m", "12", "m", "1x", "1E", "9f", "11111m", "2f2f"])
def test_bad_input_rejected(bad):
    with pytest.raises(TileError):
        if bad in ("11111m", "2f2f"):
            to_counts(parse_tiles(bad), N_ALL)
        else:
            parse_tiles(bad)


def test_flowers_not_in_34_array():
    with pytest.raises(TileError):
        parse_counts("1f")
    assert sum(to_counts(parse_tiles("1f 8f"), N_ALL)) == 2


def test_bad_index():
    for bad in (-1, 42, True, 1.0):
        with pytest.raises(TileError):
            tile_name(bad)
    assert N_TYPES == 34
