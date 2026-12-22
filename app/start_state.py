"""Start a game from a prepared state (12/14): one file per scenario.

On 12/14 every failed game was restarted from turn 1, five times, while the table was already
in a later state (game_203623: the program expected position 13 full and 17 empty, the table
had the opposite). A scenario file says exactly how the table must look and what the robot
already knows, so a failed scenario restarts from its own start:

  python3 -m app.main --start data/demo/lab07/s3_pong.json

File (JSON; tools/demo_script.py checks the whole scenario on the simulated table):
  {"name": "s3_pong",
   "start": {"row": "1m 1m 5m 6m 2p 3p 4p - 3s 4s - 5s - - C C 9s",    17 positions, - = empty
             "melds": ["chow 3s 4s 5s"],         the robot's exposed melds (flat beyond tile 17)
             "seen": ["S", "9p", "4m", "E", "N"],  other tiles already seen (every discard so far)
             "draw_position": 14,               where the robot's next draw goes (waiting only)
             "after_claim": false},             true = own turn right after a chow / pong push
   "turns": [...], "robot_discards": [...], "end": "waiting" | "game_over", ...}
A start without melds and with 16 tiles in 1..16 is the normal game start; a file with "hand"
(16 tiles, the 12/21 demo script) instead of "start" means exactly that. "needs" = the features
of the run (app/features.py). The visible counts = seen + the meld tiles (a chow /
pong shows all three). Pure logic: nothing moves, no file is written.
"""
from __future__ import annotations

import json
from typing import List, Optional, Tuple

from mahjong.game import N_POSITIONS
from mahjong.tiles import N_TYPES, parse_tiles, tile_index, tile_name

MELD_KINDS = ("chow", "pong")


class StartError(ValueError):
    pass


def _tiles(text) -> List[int]:
    if isinstance(text, list):
        return [tile_index(t) for t in text]
    toks = str(text).split()
    try:
        return [tile_index(t) for t in toks]
    except Exception:
        return list(parse_tiles(str(text)))


def parse_row(text) -> List[Optional[int]]:
    toks = text if isinstance(text, list) else str(text).split()
    if len(toks) != N_POSITIONS:
        raise StartError("start.row needs %d entries (tile or -), got %d" % (N_POSITIONS,
                                                                            len(toks)))
    return [None if t in ("-", None) else tile_index(t) for t in toks]


def parse_meld(text) -> Tuple[str, List[int]]:
    """"chow 3s 4s 5s" / "pong C C C" (or "chow 345s") -> (kind, [3 tiles])."""
    kind, _, rest = str(text).strip().partition(" ")
    if kind not in MELD_KINDS:
        raise StartError("meld %r: start with chow or pong" % text)
    tiles = sorted(_tiles(rest))
    if len(tiles) != 3 or not all(0 <= t < N_TYPES for t in tiles):
        raise StartError("meld %r: need 3 tiles" % text)
    if kind == "pong" and len(set(tiles)) != 1:
        raise StartError("meld %r: a pong is 3 equal tiles" % text)
    if kind == "chow":
        a, b, c = tiles
        if a >= 27 or a // 9 != c // 9 or b != a + 1 or c != a + 2:
            raise StartError("meld %r: a chow is 3 tiles in a row of one suit" % text)
    return kind, tiles


def from_dict(start: dict) -> dict:
    """The GameState arguments of a start block (checked)."""
    row = parse_row(start["row"])
    melds = [parse_meld(m) for m in start.get("melds", [])]
    seen = _tiles(start.get("seen", []))
    visible = [0] * N_TYPES
    for t in seen + [x for _, ts in melds for x in ts]:
        if not 0 <= t < N_TYPES:
            raise StartError("seen tile %s is not supported" % tile_name(t))
        visible[t] += 1
    return dict(row=row, melds=melds, visible=visible,
                draw_position=start.get("draw_position"),
                after_claim=bool(start.get("after_claim", False)))


def start_block(script: dict, path: str = "the scenario file") -> dict:
    if "start" in script:
        return script["start"]
    if "hand" in script:
        row = list(script["hand"])
        return dict(row=row + [None] * (N_POSITIONS - len(row)), draw_position=len(row) + 1)
    raise StartError("%s has no start block" % path)


def load(path: str) -> Tuple[dict, dict]:
    """(the whole scenario file, the GameState arguments of its start)."""
    with open(path, encoding="utf-8") as fp:
        script = json.load(fp)
    return script, from_dict(start_block(script, path))


def game_start_problem(args: dict) -> Optional[str]:
    """None when `args` (from_dict) is the normal game start that free start can read: 16 tiles
    in slots 1..16, slot 17 empty, no melds, nothing seen, not right after a claim."""
    row = args["row"]
    if any(t is None for t in row[:N_POSITIONS - 1]) or row[N_POSITIONS - 1] is not None:
        return "the row is not 16 tiles in slots 1..16 with slot 17 empty"
    if args["melds"] or any(args["visible"]) or args["after_claim"]:
        return "it starts in the middle of a game (melds, tiles seen or after a claim)"
    if args["draw_position"] not in (None, N_POSITIONS):
        return "the first draw does not go to slot %d" % N_POSITIONS
    return None


def describe(args: dict) -> str:
    row = " ".join("-" if t is None else tile_name(t) for t in args["row"])
    melds = ", ".join("%s %s" % (k, " ".join(tile_name(t) for t in ts))
                      for k, ts in args["melds"]) or "none"
    return "row %s | melds %s | next draw -> %s%s" % (
        row, melds, args["draw_position"], " | own turn after a claim" if args["after_claim"]
        else "")
