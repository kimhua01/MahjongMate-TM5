"""Tile encoding.

Index  Tiles
0-8    萬 characters 1-9   "1m".."9m"
9-17   筒 dots 1-9         "1p".."9p"
18-26  條 bamboo 1-9       "1s".."9s"
27-33  honors              E S W N C F P  (東 南 西 北 中 發 白)
34-41  flowers (stretch)   "1f".."8f" = 春 夏 秋 冬 梅 蘭 菊 竹

Hands are usually stored as a count array of length 34 (flowers are kept
apart, they never belong to a meld).

Text notation: digits followed by a suit letter, honors as letters,
whitespace ignored, e.g. "123m 456p 77s EEE" or "19m19p19sESWNCFP".
"""
from __future__ import annotations

from typing import Iterable, Sequence

N_TYPES = 34          # playable tile types (flowers excluded)
N_ALL = 42            # including the 8 flowers
FLOWER_BASE = 34

SUITS = "mps"                   # 萬 筒 條, in index order
HONORS = "ESWNCFP"              # 東 南 西 北 中 發 白
SUIT_ZH = ("萬", "筒", "條")
HONOR_ZH = ("東", "南", "西", "北", "中", "發", "白")
FLOWER_ZH = ("春", "夏", "秋", "冬", "梅", "蘭", "菊", "竹")
NUM_ZH = ("一", "二", "三", "四", "五", "六", "七", "八", "九")


class TileError(ValueError):
    """Bad tile text, bad index, or an impossible tile count."""


# ---- single tiles ---------------------------------------------------------
def is_suited(t: int) -> bool:
    return 0 <= t < 27


def is_honor(t: int) -> bool:
    return 27 <= t < 34


def is_flower(t: int) -> bool:
    return 34 <= t < 42


def suit_of(t: int) -> int:
    """0 = 萬, 1 = 筒, 2 = 條, 3 = honors, 4 = flowers."""
    _check_index(t)
    if t < 27:
        return t // 9
    return 3 if t < 34 else 4


def number_of(t: int) -> int:
    """1..9 for suited tiles; 0 for honors and flowers."""
    _check_index(t)
    return t % 9 + 1 if t < 27 else 0


def max_copies(t: int) -> int:
    return 1 if is_flower(t) else 4


def tile_name(t: int) -> str:
    """Short code, e.g. 0 -> '1m', 27 -> 'E', 34 -> '1f'."""
    _check_index(t)
    if t < 27:
        return "%d%s" % (t % 9 + 1, SUITS[t // 9])
    if t < 34:
        return HONORS[t - 27]
    return "%df" % (t - 33)


def tile_name_zh(t: int) -> str:
    """Chinese name, e.g. 0 -> '一萬', 27 -> '東', 34 -> '春'."""
    _check_index(t)
    if t < 27:
        return NUM_ZH[t % 9] + SUIT_ZH[t // 9]
    if t < 34:
        return HONOR_ZH[t - 27]
    return FLOWER_ZH[t - 34]


def tile_index(name: str) -> int:
    """Inverse of tile_name: '1m' -> 0, 'E' -> 27, '1f' -> 34."""
    tiles = parse_tiles(name)
    if len(tiles) != 1:
        raise TileError("expected exactly one tile, got %r" % name)
    return tiles[0]


def _check_index(t: int) -> None:
    if not isinstance(t, int) or isinstance(t, bool) or not 0 <= t < N_ALL:
        raise TileError("tile index out of range: %r" % (t,))


# ---- text <-> tiles ---------------------------------------------------------
def parse_tiles(text: str) -> list[int]:
    """'123m 456p EE' -> [0, 1, 2, 12, 13, 14, 27, 27] (in text order).

    Digits wait for a suit letter (m, p, s, f). Honor letters stand alone.
    """
    out: list[int] = []
    pending: list[int] = []
    for ch in text:
        if ch.isspace():
            continue
        if ch.isdigit():
            pending.append(int(ch))
        elif ch in "mps":
            if not pending:
                raise TileError("suit letter %r without digits in %r" % (ch, text))
            base = 9 * SUITS.index(ch)
            for d in pending:
                if not 1 <= d <= 9:
                    raise TileError("bad number %d%s in %r" % (d, ch, text))
                out.append(base + d - 1)
            pending = []
        elif ch == "f":
            if not pending:
                raise TileError("'f' without digits in %r" % text)
            for d in pending:
                if not 1 <= d <= 8:
                    raise TileError("flower number must be 1-8, got %d in %r" % (d, text))
                out.append(FLOWER_BASE + d - 1)
            pending = []
        elif ch in HONORS:
            if pending:
                raise TileError("digits before honor %r in %r" % (ch, text))
            out.append(27 + HONORS.index(ch))
        else:
            raise TileError("unknown character %r in %r" % (ch, text))
    if pending:
        raise TileError("digits without a suit letter at the end of %r" % text)
    return out


def to_counts(tiles: Iterable[int], size: int = N_TYPES) -> list[int]:
    """Tile indices -> count array. Raises if a type exceeds its copy limit."""
    counts = [0] * size
    for t in tiles:
        _check_index(t)
        if t >= size:
            raise TileError("tile %s does not fit a count array of size %d"
                            % (tile_name(t), size))
        counts[t] += 1
    check_counts(counts)
    return counts


def parse_counts(text: str) -> list[int]:
    """'123m 456p EE' -> count array of length 34 (flowers not allowed)."""
    return to_counts(parse_tiles(text), N_TYPES)


def check_counts(counts: Sequence[int]) -> None:
    """Raise TileError on negative counts or more copies than exist."""
    if len(counts) not in (N_TYPES, N_ALL):
        raise TileError("count array must have length 34 or 42, got %d" % len(counts))
    for t, c in enumerate(counts):
        if c < 0 or c > max_copies(t):
            raise TileError("impossible count %d for %s" % (c, tile_name(t)))


def counts_to_tiles(counts: Sequence[int]) -> list[int]:
    return [t for t, c in enumerate(counts) for _ in range(c)]


def tiles_to_str(tiles: Iterable[int]) -> str:
    """Canonical short text, sorted: [27, 0, 1] -> '12m E'."""
    tiles = sorted(tiles)
    groups: list[str] = []
    for s, letter in enumerate(SUITS):
        digits = "".join(str(t - 9 * s + 1) for t in tiles if t // 9 == s and t < 27)
        if digits:
            groups.append(digits + letter)
    honors = "".join(HONORS[t - 27] for t in tiles if is_honor(t))
    if honors:
        groups.append(honors)
    flowers = "".join(str(t - 33) for t in tiles if is_flower(t))
    if flowers:
        groups.append(flowers + "f")
    return " ".join(groups)


def counts_to_str(counts: Sequence[int]) -> str:
    return tiles_to_str(counts_to_tiles(counts))


def tiles_to_zh(tiles: Iterable[int]) -> str:
    return " ".join(tile_name_zh(t) for t in sorted(tiles))


def counts_to_zh(counts: Sequence[int]) -> str:
    return tiles_to_zh(counts_to_tiles(counts))
