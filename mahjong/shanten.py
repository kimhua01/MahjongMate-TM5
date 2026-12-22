"""Shanten number (向聽數) for an n-meld hand (n = 5 in 16-tile Mahjong).

shanten = 2n - max(2m + min(t, n - m) + p)

  m  complete melds (triplet or sequence)
  t  partial melds (two tiles one draw from a meld: 11, 12, 13)
  p  1 if one pair is set aside as the hand's pair, else 0

The max is over every way to split the hand into such blocks. With n = 4
this is the usual 13-tile formula 8 - 2m - t - p; the n = 5 version is
checked against brute force (tests/test_shanten.py). -1 = complete hand,
0 = ready (聽牌).

Method: suits are independent, so each suit (and the honors) is split on
its own into the Pareto set of reachable (m, t) per pair flag p; the four
groups are then combined. Per-suit results are cached.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Sequence

from .rules import HAND_MELDS
from .tiles import N_TYPES


def _pareto(opts: set) -> frozenset:
    """Drop (m, t, p) options dominated by another option with the same p."""
    keep = set()
    for m, t, p in opts:
        if not any(m2 >= m and t2 >= t and p2 == p and (m2, t2) != (m, t)
                   for m2, t2, p2 in opts):
            keep.add((m, t, p))
    return frozenset(keep)


@lru_cache(maxsize=None)
def _group_options(c: tuple, suited: bool) -> frozenset:
    """All useful (m, t, p) splits of one group (9 suited counts or 7 honors).

    Recursion on the lowest tile i present: it is either the lowest tile of
    some block (triplet, sequence, pair, i+(i+1), i+(i+2)) or left isolated.
    Every split of the group is reached this way.
    """
    i = next((k for k, x in enumerate(c) if x), None)
    if i is None:
        return frozenset({(0, 0, 0)})
    out: set = set()

    def take(idx, dm, dt, dp):
        rest = list(c)
        for k in idx:
            rest[k] -= 1
        for m, t, p in _group_options(tuple(rest), suited):
            if p + dp <= 1:
                out.add((m + dm, t + dt, p + dp))

    n = len(c)
    if c[i] >= 3:
        take((i, i, i), 1, 0, 0)
    if suited and i + 2 < n and c[i + 1] and c[i + 2]:
        take((i, i + 1, i + 2), 1, 0, 0)
    if c[i] >= 2:
        take((i, i), 0, 0, 1)            # the hand's pair
        take((i, i), 0, 1, 0)            # a pair waiting for a triplet
    if suited and i + 1 < n and c[i + 1]:
        take((i, i + 1), 0, 1, 0)
    if suited and i + 2 < n and c[i + 2]:
        take((i, i + 2), 0, 1, 0)
    take((i,), 0, 0, 0)                  # isolated tile
    return _pareto(out)


def _best_value(counts: Sequence[int], n: int) -> int:
    groups = [_group_options(tuple(counts[9 * s:9 * s + 9]), True) for s in range(3)]
    groups.append(_group_options(tuple(counts[27:34]), False))
    # Combine groups one by one, keeping the Pareto set of (m, t, p) totals.
    acc = frozenset({(0, 0, 0)})
    for g in groups:
        acc = _pareto({(m1 + m2, t1 + t2, p1 + p2)
                       for m1, t1, p1 in acc for m2, t2, p2 in g if p1 + p2 <= 1})
    best = -1
    for m, t, p in acc:
        m = min(m, n)
        best = max(best, 2 * m + min(t, n - m) + p)
    return best


def shanten_n(counts: Sequence[int], n_melds: int) -> int:
    """Shanten of a hand that needs n_melds melds + 1 pair.

    The hand must hold 3n+1 tiles (waiting for a tile) or 3n+2 tiles
    (after a draw, before the discard).
    """
    counts = list(counts[:N_TYPES])
    size = sum(counts)
    if size not in (3 * n_melds + 1, 3 * n_melds + 2):
        raise ValueError("shanten for %d melds needs %d or %d tiles, got %d"
                         % (n_melds, 3 * n_melds + 1, 3 * n_melds + 2, size))
    return 2 * n_melds - _best_value(counts, n_melds)


def shanten(concealed: Sequence[int], n_exposed: int = 0) -> int:
    """Shanten of the robot's concealed tiles, given its exposed melds."""
    if not 0 <= n_exposed <= HAND_MELDS:
        raise ValueError("n_exposed must be 0..%d, got %r" % (HAND_MELDS, n_exposed))
    return shanten_n(concealed, HAND_MELDS - n_exposed)
