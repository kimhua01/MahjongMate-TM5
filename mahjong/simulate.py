"""Simulation: our discard policy vs. random discard (evaluation table).

Metric: draws to a ready hand (聽牌, shanten 0 after the discard). Also the
shanten after `horizon` draws, because random discard almost never gets ready
(its draw count is censored and says little on its own).

One-player game ("solitaire"): shuffle the 136 tiles (no flowers), deal 16,
then draw one tile and discard one per turn. Only the robot's own discards
are visible (no opponents). Every policy plays the SAME shuffled walls
(paired comparison). Games that are not ready after `max_draws` draws are
counted as max_draws + 1 (censored) and reported separately.

Policies:
  random        discard a uniformly random tile of the hand
  shanten_only  minimum shanten after the discard, random tie-break
  ours          mahjong.policy.rank_discards (shanten -> unseen effective
                tiles -> keep-value -> index)

  .venv/bin/python -m mahjong.simulate --games 1000 --seed 1
writes data/results/t0_9_simulation.{md,json}.

Limits: no claims (chow / pong), no opponents' discards, no self-drawn win
check (we stop at "ready"). Taiwanese reference: with 144 tiles, 16 dealt to
each of 4 players and a dead wall of 16, one player draws at most about 16
times, so "ready within 16 draws" is the practical number.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
import sys
import time
from typing import Callable, Dict, List, Optional

from .policy import rank_discards
from .shanten import shanten
from .tiles import N_TYPES

Policy = Callable[[List[int], List[int], random.Random], int]


def p_random(hand: List[int], visible: List[int], rng: random.Random) -> int:
    tiles = [t for t in range(N_TYPES) for _ in range(hand[t])]
    return rng.choice(tiles)


def p_shanten_only(hand: List[int], visible: List[int], rng: random.Random) -> int:
    best, choices = None, []
    for y in range(N_TYPES):
        if hand[y]:
            hand[y] -= 1
            s = shanten(hand)
            hand[y] += 1
            if best is None or s < best:
                best, choices = s, [y]
            elif s == best:
                choices.append(y)
    return rng.choice(choices)


def p_ours(hand: List[int], visible: List[int], rng: random.Random) -> int:
    return rank_discards(hand, 0, visible)[0].tile


POLICIES: Dict[str, Policy] = {
    "random": p_random,
    "shanten_only": p_shanten_only,
    "ours": p_ours,
}


def new_wall(seed: int) -> List[int]:
    wall = [t for t in range(N_TYPES) for _ in range(4)]
    random.Random(seed).shuffle(wall)
    return wall


def play(policy: Policy, wall: List[int], max_draws: int, rng: random.Random,
         horizon: int = 16):
    """(draws until ready, shanten after `horizon` draws, shanten after the deal).

    Draws: 0 = ready right after the deal; max_draws + 1 = not ready in time.
    Shanten after the horizon is 0 for a hand that became ready earlier.
    """
    hand = [0] * N_TYPES
    for t in wall[:16]:
        hand[t] += 1
    s = s0 = shanten(hand)
    if s <= 0:
        return 0, 0, s0
    visible = [0] * N_TYPES
    s_h = None
    for k in range(1, max_draws + 1):
        hand[wall[15 + k]] += 1
        y = policy(hand, visible, rng)
        hand[y] -= 1
        visible[y] += 1
        s = shanten(hand)
        if k == horizon:
            s_h = s
        if s <= 0:
            return k, 0 if s_h is None else s_h, s0
    return max_draws + 1, s_h if s_h is not None else s, s0


def run(games: int, seed: int, max_draws: int, policies=None, horizon: int = 16):
    """policy -> list of (draws, shanten at horizon, shanten after deal)."""
    names = list(policies or POLICIES)
    out: Dict[str, list] = {n: [] for n in names}
    for g in range(games):
        wall = new_wall(seed * 1_000_003 + g)
        for n in names:
            out[n].append(play(POLICIES[n], wall, max_draws,
                               random.Random(seed + 7919 * g), horizon))
    return out


def _paired(a: List[int], b: List[int]) -> dict:
    d = [x - y for x, y in zip(a, b)]
    m = statistics.fmean(d)
    se = statistics.stdev(d) / math.sqrt(len(d)) if len(d) > 1 else float("nan")
    return dict(mean=m, ci95=[m - 1.96 * se, m + 1.96 * se],
                second_better=sum(x > 0 for x in d), equal=sum(x == 0 for x in d),
                first_better=sum(x < 0 for x in d))


def summarize(results: Dict[str, list], max_draws: int, horizon: int) -> dict:
    s = {}
    draws = {n: [r[0] for r in rs] for n, rs in results.items()}
    sh = {n: [r[1] for r in rs] for n, rs in results.items()}
    for n, xs in draws.items():
        done = [x for x in xs if x <= max_draws]
        s[n] = dict(
            games=len(xs),
            ready_within_horizon=sum(x <= horizon for x in xs) / len(xs),
            ready_within_max=len(done) / len(xs),
            mean_draws_censored=statistics.fmean(xs),
            median_draws=statistics.median(xs),
            mean_draws_of_ready=statistics.fmean(done) if done else None,
            mean_shanten_at_horizon=statistics.fmean(sh[n]),
        )
    first = next(iter(results.values()))
    s["mean_shanten_after_deal"] = statistics.fmean(r[2] for r in first)
    for a, b in (("random", "ours"), ("shanten_only", "ours")):
        if a in draws and b in draws:
            s["paired_draws_%s_minus_%s" % (a, b)] = _paired(draws[a], draws[b])
            s["paired_shanten_%s_minus_%s" % (a, b)] = _paired(sh[a], sh[b])
    return s


def report(summary: dict, args, seconds: float) -> str:
    L = ["# Simulation: our discard policy vs. random discard", "",
         "Generated by `.venv/bin/python -m mahjong.simulate --games %d --seed %d --max-draws %d`"
         % (args.games, args.seed, args.max_draws),
         "(%.0f s). One-player game, 136 tiles, 16 dealt, same walls for every policy." % seconds,
         "Metric: draws until the hand is ready (shanten 0). Not ready after %d draws = counted "
         "as %d." % (args.max_draws, args.max_draws + 1), "",
         "Mean shanten right after the deal: %.2f." % summary["mean_shanten_after_deal"], "",
         "| Policy | Ready within %d draws | Ready within %d | Median draws | Mean draws (censored) | Mean draws of ready games | Mean shanten after %d draws |"
         % (args.horizon, args.max_draws, args.horizon), "|---|---|---|---|---|---|---|"]
    for n in POLICIES:
        if n in summary:
            r = summary[n]
            L.append("| %s | %.1f %% | %.1f %% | %.1f | %.2f | %s | %.2f |" % (
                n, 100 * r["ready_within_horizon"], 100 * r["ready_within_max"],
                r["median_draws"], r["mean_draws_censored"],
                "%.2f" % r["mean_draws_of_ready"] if r["mean_draws_of_ready"] else "-",
                r["mean_shanten_at_horizon"]))
    L.append("")
    for key, label in (("paired_draws_random_minus_ours", "draws, random − ours"),
                       ("paired_shanten_random_minus_ours",
                        "shanten after %d draws, random − ours" % args.horizon),
                       ("paired_draws_shanten_only_minus_ours", "draws, shanten_only − ours"),
                       ("paired_shanten_shanten_only_minus_ours",
                        "shanten after %d draws, shanten_only − ours" % args.horizon)):
        p = summary.get(key)
        if p:
            L.append("- Paired %s: mean %.2f, 95 %% CI [%.2f, %.2f]; ours better in %d games, "
                     "equal in %d, worse in %d." % (label, p["mean"], p["ci95"][0], p["ci95"][1],
                                                    p["second_better"], p["equal"],
                                                    p["first_better"]))
    L += ["", "Limits: no claims, no opponents, no win check; the CI uses a normal "
          "approximation on censored values."]
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--games", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--max-draws", type=int, default=60)
    ap.add_argument("--horizon", type=int, default=16)
    ap.add_argument("--out", default=os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "results"))
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    res = run(args.games, args.seed, args.max_draws, horizon=args.horizon)
    seconds = time.perf_counter() - t0
    summ = summarize(res, args.max_draws, args.horizon)
    text = report(summ, args, seconds)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "t0_9_simulation.md"), "w", encoding="utf-8") as fp:
        fp.write(text)
    with open(os.path.join(args.out, "t0_9_simulation.json"), "w", encoding="utf-8") as fp:
        json.dump(dict(args=vars(args), summary=summ, draws=res), fp)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
