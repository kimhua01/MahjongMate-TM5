"""Decision policy: discard choice and claim decisions.

Inputs are count arrays of length 34:
  concealed  the robot's hidden tiles
  visible    every tile visible outside the robot's hidden hand: all discards
             on the table, all exposed melds (also the robot's own), and the
             tile currently offered for a claim
  n_exposed  number of melds the robot has exposed

unseen[t] = 4 - concealed[t] - visible[t]  (copies that may still be drawn)

Discard rule: minimum shanten -> most unseen effective tiles (有效進張)
-> discard the less useful tile type (honor < terminal < 2/8 < middle)
-> lowest index (so the result is deterministic).

Claim rule: WIN if the tile completes the hand. Otherwise PONG / CHOW only
if the hand after the claim and the forced discard is strictly better
(lower shanten, or the same shanten with more effective tiles) than passing.
Chow is only allowed from the previous player (上家, seat "left").
Known limits: one-step lookahead, no defense, no scoring.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from .rules import concealed_size, is_win
from .shanten import shanten
from .tiles import N_TYPES, TileError, number_of, tile_name

SEATS = ("left", "across", "right")     # 上家, 對家, 下家


class Action:
    WIN = "win"
    DISCARD = "discard"
    PONG = "pong"
    CHOW = "chow"
    PASS = "pass"


@dataclass
class DiscardOption:
    tile: int
    shanten: int
    n_effective: int                         # unseen copies of all effective tiles
    effective: Dict[int, int] = field(default_factory=dict)   # tile -> unseen copies

    def __str__(self):
        eff = " ".join("%s:%d" % (tile_name(t), n) for t, n in sorted(self.effective.items()))
        return "discard %s -> shanten %d, %d tiles [%s]" % (
            tile_name(self.tile), self.shanten, self.n_effective, eff)


@dataclass
class Decision:
    kind: str                                # one of Action.*
    tiles: List[int] = field(default_factory=list)
    # discard: [tile]; pong: [t, t] (tiles from the hand); chow: the two hand tiles
    shanten_after: Optional[int] = None
    n_effective_after: Optional[int] = None
    next_discard: Optional[int] = None       # planned discard after a claim
    reason: str = ""


# ---- basics ---------------------------------------------------------------------
def _c34(counts: Sequence[int]) -> List[int]:
    if len(counts) < N_TYPES:
        raise TileError("count array too short: %d" % len(counts))
    return list(counts[:N_TYPES])


def unseen_counts(concealed: Sequence[int], visible: Sequence[int]) -> List[int]:
    """4 - held - visible per tile. Raises TileError on an impossible state."""
    h, v = _c34(concealed), _c34(visible)
    out = []
    for t in range(N_TYPES):
        u = 4 - h[t] - v[t]
        if u < 0 or h[t] < 0 or v[t] < 0:
            raise TileError("impossible state: %d copies of %s seen (hand %d, table %d)"
                            % (h[t] + v[t], tile_name(t), h[t], v[t]))
        out.append(u)
    return out


def effective_tiles(concealed: Sequence[int], n_exposed: int, visible: Sequence[int]):
    """For a waiting hand (3n+1 tiles): (shanten, {tile: unseen copies}).

    A tile is effective if drawing it lowers the shanten. Tiles with no
    unseen copies are left out (they cannot be drawn).
    """
    h = _c34(concealed)
    unseen = unseen_counts(h, visible)
    s = shanten(h, n_exposed)
    eff = {}
    for t in range(N_TYPES):
        if unseen[t] == 0:
            continue
        h[t] += 1
        if shanten(h, n_exposed) < s:
            eff[t] = unseen[t]
        h[t] -= 1
    return s, eff


def _keep_value(t: int) -> int:
    """Lower = less useful to keep, discarded first on a tie."""
    n = number_of(t)
    if n == 0:
        return 0                 # honor
    return min(n, 10 - n)        # 1/9 -> 1, 2/8 -> 2, 3/7 -> 3, 4/6 -> 4, 5 -> 5


def rank_discards(concealed: Sequence[int], n_exposed: int,
                  visible: Sequence[int]) -> List[DiscardOption]:
    """All possible discards of a 3n+2 hand, best first."""
    h = _c34(concealed)
    need = concealed_size(n_exposed)
    if sum(h) != need:
        raise ValueError("discard needs %d concealed tiles with %d exposed melds, got %d"
                         % (need, n_exposed, sum(h)))
    unseen_counts(h, visible)                  # state check
    options = []
    for y in range(N_TYPES):
        if not h[y]:
            continue
        h[y] -= 1
        vis = list(visible[:N_TYPES])
        vis[y] += 1                            # the discard goes onto the table
        s, eff = effective_tiles(h, n_exposed, vis)
        h[y] += 1
        options.append(DiscardOption(y, s, sum(eff.values()), eff))
    options.sort(key=lambda d: (d.shanten, -d.n_effective, _keep_value(d.tile), d.tile))
    return options


# ---- own turn -------------------------------------------------------------------
def decide_own_turn(concealed: Sequence[int], n_exposed: int, visible: Sequence[int],
                    can_win: bool = True) -> Decision:
    """The robot holds 3n+2 tiles: win (self-drawn) or pick a discard.

    can_win=False right after a pong / chow (the hand cannot win then).
    """
    h = _c34(concealed)
    if can_win and is_win(h, n_exposed):
        return Decision(Action.WIN, reason="self-drawn win (自摸)")
    best = rank_discards(h, n_exposed, visible)[0]
    return Decision(Action.DISCARD, [best.tile], best.shanten, best.n_effective,
                    reason=str(best))


# ---- claims ---------------------------------------------------------------------
def _after_claim(h: List[int], used: List[int], n_exposed: int, visible: List[int]):
    """Hand after taking the offered tile with `used` hand tiles, then the best discard."""
    h2 = list(h)
    vis = list(visible)
    for t in used:
        h2[t] -= 1
        vis[t] += 1                            # our tiles join the exposed meld
    return rank_discards(h2, n_exposed + 1, vis)[0]


def decide_claim(concealed: Sequence[int], n_exposed: int, visible: Sequence[int],
                 tile: int, seat: str) -> Decision:
    """Another player discarded `tile` from `seat`: win, pong, chow or pass.

    `concealed` is the robot's waiting hand (3n+1 tiles). `visible` must
    already include the offered tile.
    """
    if seat not in SEATS:
        raise ValueError("seat must be one of %s, got %r" % (SEATS, seat))
    h = _c34(concealed)
    need = concealed_size(n_exposed) - 1
    if sum(h) != need:
        raise ValueError("claim check needs %d concealed tiles with %d exposed melds, got %d"
                         % (need, n_exposed, sum(h)))
    if not 0 <= tile < N_TYPES:
        raise TileError("offered tile must be 0..33, got %r" % (tile,))
    if visible[tile] < 1:
        raise ValueError("visible must include the offered tile %s" % tile_name(tile))

    # 1. win (胡) beats everything
    h_win = list(h)
    h_win[tile] += 1
    if is_win(h_win, n_exposed):
        return Decision(Action.WIN, [tile], -1, 0, reason="win on %s from %s"
                        % (tile_name(tile), seat))

    # 2. baseline: pass
    s0, eff0 = effective_tiles(h, n_exposed, visible)
    n0 = sum(eff0.values())
    base = (s0, -n0)

    candidates = []       # (key, order, kind, used tiles, option)
    if n_exposed < 5:
        if h[tile] >= 2:
            opt = _after_claim(h, [tile, tile], n_exposed, visible)
            candidates.append(((opt.shanten, -opt.n_effective), 0, Action.PONG,
                               [tile, tile], opt))
        if seat == "left" and tile < 27:
            n = tile % 9                       # 0..8 inside the suit
            for a, b in ((-2, -1), (-1, 1), (1, 2)):
                if 0 <= n + a <= 8 and 0 <= n + b <= 8 and h[tile + a] and h[tile + b]:
                    used = [tile + a, tile + b]
                    opt = _after_claim(h, used, n_exposed, visible)
                    candidates.append(((opt.shanten, -opt.n_effective), 1, Action.CHOW,
                                       used, opt))
    candidates.sort(key=lambda c: (c[0], c[1]))     # tie -> pong before chow
    if candidates and candidates[0][0] < base:
        key, _, kind, used, opt = candidates[0]
        return Decision(kind, used, opt.shanten, opt.n_effective, opt.tile,
                        reason="%s %s: shanten %d->%d, tiles %d->%d, then %s"
                        % (kind, tile_name(tile), s0, opt.shanten, n0, opt.n_effective,
                           tile_name(opt.tile)))
    return Decision(Action.PASS, [], s0, n0,
                    reason="pass on %s from %s: shanten %d, %d tiles"
                    % (tile_name(tile), seat, s0, n0))
