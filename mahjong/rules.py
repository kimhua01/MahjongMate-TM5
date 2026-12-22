"""Win check for Taiwanese 16-tile Mahjong.

A complete hand is 5 melds + 1 pair. Exposed melds (chow, pong, kong) count
as melds, so with k exposed melds the concealed part must be
(5 - k) melds + 1 pair = 17 - 3k tiles.

Method: the suits are independent (sequences never cross suits), so the hand
is complete iff exactly one suit group holds "melds + pair" and every other
group holds "melds only". Each 9-tile suit is checked by backtracking on its
lowest tile (take it as a triplet or as the start of a sequence); results are
cached per suit pattern. Honors only form triplets or the pair.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Optional, Sequence

from .tiles import N_TYPES, check_counts

HAND_MELDS = 5                 # 5 melds + 1 pair
WIN_TILES = 3 * HAND_MELDS + 2  # 17


def concealed_size(n_exposed: int) -> int:
    """Tiles held when the hand can win (after a draw / with the claimed tile)."""
    if not 0 <= n_exposed <= HAND_MELDS:
        raise ValueError("n_exposed must be 0..%d, got %r" % (HAND_MELDS, n_exposed))
    return WIN_TILES - 3 * n_exposed


# ---- per-suit decomposition ------------------------------------------------
@lru_cache(maxsize=None)
def _suit_melds(c: tuple) -> Optional[tuple]:
    """Split a 9-count suit tuple into melds only. Returns the melds or None."""
    i = next((k for k, x in enumerate(c) if x), None)
    if i is None:
        return ()
    if c[i] >= 3:
        rest = list(c)
        rest[i] -= 3
        sub = _suit_melds(tuple(rest))
        if sub is not None:
            return (("tri", i),) + sub
    if i <= 6 and c[i + 1] and c[i + 2]:
        rest = list(c)
        rest[i] -= 1
        rest[i + 1] -= 1
        rest[i + 2] -= 1
        sub = _suit_melds(tuple(rest))
        if sub is not None:
            return (("seq", i),) + sub
    return None


@lru_cache(maxsize=None)
def _suit_melds_pair(c: tuple) -> Optional[tuple]:
    """Split a suit into melds + exactly one pair. Returns (pair, melds) or None."""
    if sum(c) % 3 != 2:
        return None
    for p, x in enumerate(c):
        if x >= 2:
            rest = list(c)
            rest[p] -= 2
            melds = _suit_melds(tuple(rest))
            if melds is not None:
                return p, melds
    return None


def _honor_melds(counts: Sequence[int], with_pair: bool):
    melds, pair = [], None
    for t in range(27, 34):
        c = counts[t]
        if c == 3:
            melds.append(("tri", t))
        elif c == 2 and with_pair and pair is None:
            pair = t
        elif c != 0:
            return None
    if with_pair and pair is None:
        return None
    return pair, melds


def win_decomposition(counts: Sequence[int], n_melds: int):
    """One way to split `counts` into n_melds melds + 1 pair.

    Returns (pair_tile, [(kind, first_tile), ...]) with kind 'tri' or 'seq',
    or None if the tiles are not complete. Tile indices are global (0..33).
    """
    counts = list(counts[:N_TYPES])
    if sum(counts) != 3 * n_melds + 2:
        return None
    groups = [tuple(counts[9 * s:9 * s + 9]) for s in range(3)]
    # The pair must be in the group whose size is 2 mod 3.
    sizes = [sum(g) for g in groups] + [sum(counts[27:34])]
    pair_groups = [k for k, n in enumerate(sizes) if n % 3 == 2]
    if len(pair_groups) != 1 or any(n % 3 == 1 for n in sizes):
        return None
    pg = pair_groups[0]
    pair = None
    melds: list = []
    for s in range(3):
        if s == pg:
            res = _suit_melds_pair(groups[s])
            if res is None:
                return None
            pair = 9 * s + res[0]
            sub = res[1]
        else:
            sub = _suit_melds(groups[s])
            if sub is None:
                return None
        melds.extend((kind, 9 * s + t) for kind, t in sub)
    hon = _honor_melds(counts, pg == 3)
    if hon is None:
        return None
    if pg == 3:
        pair = hon[0]
    melds.extend(hon[1])
    return pair, melds


def is_complete(counts: Sequence[int], n_melds: int) -> bool:
    """True if the tiles form exactly n_melds melds + 1 pair."""
    return win_decomposition(counts, n_melds) is not None


def is_win(concealed: Sequence[int], n_exposed: int = 0) -> bool:
    """Win check for the robot's concealed tiles plus its exposed melds.

    `concealed` is a 34-count array that already includes the winning tile
    (the drawn tile or the discard being claimed). A wrong tile count is a
    state error, so it raises instead of returning False.
    """
    check_counts(concealed)
    need = concealed_size(n_exposed)
    have = sum(concealed[:N_TYPES])
    if have != need:
        raise ValueError("win check needs %d concealed tiles with %d exposed melds, got %d"
                         % (need, n_exposed, have))
    return is_complete(concealed, HAND_MELDS - n_exposed)
