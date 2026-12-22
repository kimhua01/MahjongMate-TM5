"""Tai (台數) of the robot's own winning hand (extra goal, 12/11). Display only: it never
changes what the robot does.

`score(...)` tries every way to split the hand into 5 melds + 1 pair and every group the
winning tile can belong to, and returns the best total with its items. The value of every
item comes from the config (`scoring.values`: common Taiwanese rules, house rules vary;
12/11); an item with value 0 is left out. Flowers: only the seat flowers = the two with the
seat's number printed on them (West = 3: 3f and 7f). Not covered: kongs, 海底 / 槓上開花 and other
situation items, special flower wins, consecutive dealer.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

from .rules import HAND_MELDS, is_complete
from .tiles import FLOWER_BASE, N_TYPES, is_flower

WINDS = {"E": 27, "S": 28, "W": 29, "N": 30}
WIND_NUMBER = {"E": 0, "S": 1, "W": 2, "N": 3}      # own flowers: 春梅 東, 夏蘭 南, 秋菊 西, 冬竹 北
DRAGONS = (31, 32, 33)

# key -> (Chinese, English for the OpenCV window)
NAMES: Dict[str, Tuple[str, str]] = {
    "self_drawn": ("自摸", "SELF-DRAWN"),
    "concealed": ("門清", "CONCEALED HAND"),
    "concealed_self_drawn": ("門清自摸", "CONCEALED + SELF-DRAWN"),
    "single_wait": ("獨聽", "SINGLE WAIT"),
    "all_claimed": ("全求人", "ALL CLAIMED"),
    "round_wind": ("圈風刻", "ROUND WIND"),
    "seat_wind": ("門風刻", "SEAT WIND"),
    "dragon": ("三元牌刻", "DRAGON TRIPLET"),
    "own_flower": ("正花", "OWN FLOWER"),
    "flower_set": ("花槓", "FLOWER SET"),
    "eight_flowers": ("八仙", "EIGHT FLOWERS"),
    "all_chows": ("平胡", "ALL CHOWS"),
    "three_concealed": ("三暗刻", "3 CONCEALED TRIPLETS"),
    "four_concealed": ("四暗刻", "4 CONCEALED TRIPLETS"),
    "five_concealed": ("五暗刻", "5 CONCEALED TRIPLETS"),
    "all_triplets": ("碰碰胡", "ALL TRIPLETS"),
    "half_flush": ("混一色", "HALF FLUSH"),
    "full_flush": ("清一色", "FULL FLUSH"),
    "all_honors": ("字一色", "ALL HONORS"),
    "small_dragons": ("小三元", "SMALL 3 DRAGONS"),
    "big_dragons": ("大三元", "BIG 3 DRAGONS"),
    "small_winds": ("小四喜", "SMALL 4 WINDS"),
    "big_winds": ("大四喜", "BIG 4 WINDS"),
    "from_dealer": ("莊家放槍", "DISCARD FROM DEALER"),
}


class ScoringError(ValueError):
    pass


@dataclass
class Item:
    key: str
    tai: int
    count: int = 1

    @property
    def zh(self) -> str:
        return NAMES[self.key][0] + ("×%d" % self.count if self.count > 1 else "")

    @property
    def en(self) -> str:
        return NAMES[self.key][1] + (" x%d" % self.count if self.count > 1 else "")


@dataclass
class Score:
    total: int
    items: List[Item] = field(default_factory=list)
    pair: Optional[int] = None
    melds: List[Tuple[str, int]] = field(default_factory=list)    # concealed part

    def as_dict(self) -> dict:
        return dict(total=self.total, items=[dict(key=i.key, zh=i.zh, en=i.en, tai=i.tai)
                                             for i in self.items])

    def lines_zh(self) -> List[str]:
        out = ["%s  %d 台" % (i.zh, i.tai) for i in self.items] or ["（沒有台）"]
        return out + ["合計 %d 台" % self.total]


def check_values(values: Dict[str, object]) -> Dict[str, int]:
    """Every item must have an integer value >= 0 (missing values stop)."""
    missing = sorted(set(NAMES) - set(values))
    if missing:
        raise ScoringError("scoring.values has no value for: %s" % ", ".join(missing))
    unknown = sorted(k for k in values if k not in NAMES and not k.startswith("_"))
    if unknown:
        raise ScoringError("scoring.values: unknown item %s" % ", ".join(unknown))
    for k in NAMES:
        v = values[k]
        if isinstance(v, bool) or not isinstance(v, int) or v < 0:
            raise ScoringError("scoring.values.%s must be a whole number >= 0, got %r" % (k, v))
    return {k: int(values[k]) for k in NAMES}


def decompositions(counts: Sequence[int], n_melds: int
                   ) -> Iterator[Tuple[int, List[Tuple[str, int]]]]:
    """Every (pair tile, [(kind, first tile)]) with kind "tri" / "seq"."""
    c = list(counts[:N_TYPES])
    if sum(c) != 3 * n_melds + 2:
        return

    def melds(start: int, got: list):
        t = next((k for k in range(start, N_TYPES) if c[k]), None)
        if t is None:
            yield list(got)
            return
        if c[t] >= 3:
            c[t] -= 3
            got.append(("tri", t))
            yield from melds(t, got)
            got.pop()
            c[t] += 3
        if t < 27 and t % 9 <= 6 and c[t + 1] and c[t + 2]:
            for k in (t, t + 1, t + 2):
                c[k] -= 1
            got.append(("seq", t))
            yield from melds(t, got)
            got.pop()
            for k in (t, t + 1, t + 2):
                c[k] += 1

    for p in range(N_TYPES):
        if c[p] >= 2:
            c[p] -= 2
            for m in melds(0, []):
                yield p, m
            c[p] += 2


def waits(counts: Sequence[int], win_tile: int, n_melds: int) -> List[int]:
    """Every tile type that would have completed the hand without `win_tile`."""
    c = list(counts[:N_TYPES])
    c[win_tile] -= 1
    out = []
    for t in range(N_TYPES):
        if c[t] < 4:
            c[t] += 1
            if is_complete(c, n_melds):
                out.append(t)
            c[t] -= 1
    return out


def _flower_items(flowers: Sequence[int], seat_wind: str, v: Dict[str, int]) -> List[Item]:
    f = {t - FLOWER_BASE for t in flowers}
    if len(f) == 8 and v["eight_flowers"]:
        return [Item("eight_flowers", v["eight_flowers"])]
    out, own = [], 0
    for base in (0, 4):
        group = {base + k for k in range(4)}
        if group <= f and v["flower_set"]:
            out.append(Item("flower_set", v["flower_set"]))
        elif base + WIND_NUMBER[seat_wind] in f:
            own += 1
    if own:
        out.insert(0, Item("own_flower", own * v["own_flower"], own))
    return out


def score(concealed: Sequence[int], melds: Sequence[Tuple[str, Sequence[int]]],
          win_tile: Optional[int], self_drawn: bool, flowers: Sequence[int],
          values: Dict[str, object], round_wind: str = "E", seat_wind: str = "W",
          from_dealer: bool = False) -> Score:
    """Best tai of a complete hand.

    concealed: 34 counts of the concealed tiles INCLUDING the winning tile.
    melds: exposed melds as in GameState.melds: ("pong" | "chow", [3 tiles]).
    win_tile: the drawn / claimed tile; None = not known (dealer's first 17 tiles): the
    items that need it are left out."""
    v = check_values(values)
    if round_wind not in WINDS or seat_wind not in WINDS:
        raise ScoringError("winds must be E, S, W or N")
    if any(not is_flower(t) for t in flowers) or len(set(flowers)) != len(flowers):
        raise ScoringError("bad flower list %r" % (list(flowers),))
    n = HAND_MELDS - len(melds)
    if win_tile is not None and concealed[win_tile] < 1:
        raise ScoringError("the winning tile is not in the concealed counts")
    exposed = [("tri" if k == "pong" else "seq", min(ts)) for k, ts in melds]
    all_tiles = [t for t, k in enumerate(concealed[:N_TYPES]) if k]
    all_tiles += [t for _, ts in melds for t in ts]
    suits = {t // 9 for t in all_tiles if t < 27}
    has_honor = any(t >= 27 for t in all_tiles)
    single = win_tile is not None and len(waits(concealed, win_tile, n)) == 1

    base: List[Item] = []

    def add(to, key, times=1):
        if times and v[key]:
            to.append(Item(key, times * v[key], times))

    if not melds and self_drawn and v["concealed_self_drawn"]:
        add(base, "concealed_self_drawn")
    else:
        if not melds:
            add(base, "concealed")
        if self_drawn:
            add(base, "self_drawn")
    if len(melds) == HAND_MELDS and not self_drawn:
        add(base, "all_claimed")
    elif single:
        add(base, "single_wait")
    if not suits:
        add(base, "all_honors")
    elif len(suits) == 1:
        add(base, "half_flush" if has_honor else "full_flush")
    if from_dealer and not self_drawn:
        add(base, "from_dealer")
    fl = _flower_items(flowers, seat_wind, v)

    best: Optional[Score] = None
    for pair, conc in decompositions(concealed, n):
        every = exposed + conc
        tris = [t for k, t in every if k == "tri"]
        items = list(base)
        if len(tris) == HAND_MELDS:
            add(items, "all_triplets")
        if (not tris and not has_honor and not flowers and not self_drawn and not single
                and win_tile is not None):
            add(items, "all_chows")
        dragons = [t for t in tris if t in DRAGONS]
        winds = [t for t in tris if t in WINDS.values()]
        if len(dragons) == 3 and v["big_dragons"]:
            add(items, "big_dragons")
        elif len(dragons) == 2 and pair in DRAGONS and v["small_dragons"]:
            add(items, "small_dragons")
        else:
            add(items, "dragon", len(dragons))
        if len(winds) == 4 and v["big_winds"]:
            add(items, "big_winds")
        elif len(winds) == 3 and pair in WINDS.values() and v["small_winds"]:
            add(items, "small_winds")
        else:
            if WINDS[round_wind] in winds:
                add(items, "round_wind")
            if WINDS[seat_wind] in winds:
                add(items, "seat_wind")
        # the group the winning tile completes: a triplet finished by a discard is not concealed
        n_conc = sum(1 for k, _ in conc if k == "tri")
        if not self_drawn and win_tile is not None and ("tri", win_tile) in conc:
            other = pair == win_tile or any(k == "seq" and t <= win_tile <= t + 2
                                            for k, t in conc)
            n_conc -= 0 if other else 1
        add(items, {3: "three_concealed", 4: "four_concealed",
                    5: "five_concealed"}.get(n_conc, "three_concealed"),
            1 if n_conc >= 3 else 0)
        items += fl
        total = sum(i.tai for i in items)
        if best is None or total > best.total:
            best = Score(total, items, pair, conc)
    if best is None:
        raise ScoringError("not a complete hand")
    return best


def values_from_config(cfg) -> Dict[str, int]:
    return check_values(cfg.get("scoring.values", dict))
