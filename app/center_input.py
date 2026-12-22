"""Typed center discard for Target without a center camera (12/05).

The teammate who plays the other three seats types each of their discards:

  L=上家 A=對家 R=下家
  Discard: tile + seat (e.g. 5p L, or 5p 1), then Enter. x = a person took the last discard
  (pong), v 4m 5m = the 2 tiles another seat laid down for a chow, g = game over, q = quit.

- tile = our codes (1m-9m, 1p-9p, 1s-9s, E S W N C F P); seat = L / A / R, or 1 / 2 / 3
  (1 = L = 上家, 2 = A = 對家, 3 = R = 下家). "5pL" without a space works too.
- Before it is used: "5p from L 上家 = 五筒. Correct? y/n" (y = use it, n = not used, type it
  again). An invalid code or seat, or a tile that would be a 5th copy, is refused.
- x = a person ponged the last typed discard (the tile left the zone): the robot's claim on
  it is cancelled, and the 2 other copies of that pong count as seen (12/16).
- v <tile> <tile> = the 2 tiles another seat laid down from its hand (a chow, or a pong of the
  robot's own discard): they count as seen. Any time, no y/n; a 5th copy is refused.
- g = game over (a person won). q = quit. Nothing is guessed.

How it reaches the game (mahjong/game.py unchanged): `TypedCenter` is the center reader in
place of the TM camera. It reports per seat zone the number of discards and the newest
one, as the camera would, so the claim rules (win / pong / chow from 上家 only / pass, the
claim window, cancel when the tile leaves the zone) are the same code. Typed entries wait
in a queue; the loop applies one per step, only while the robot waits for others
(phases waiting / claim window) and only after the previous one reached the game (its
count is in a confirmed snapshot), so the game never sees two new tiles at once.
Without a camera the robot's discard always goes to release spot 1 (as NoCenter).
"""
from __future__ import annotations

import select
import sys
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from common.config import ConfigError
from mahjong.game import SEAT_ZH, ZONES
from mahjong.policy import SEATS
from mahjong.tiles import tile_name, tile_name_zh
from vision.center_area import CenterResult, NewTile
from vision.tile_reader import Read

from .questions import CODES_TEXT, fifth_copy, parse_code

HINT = "L=上家 A=對家 R=下家"
NO_TAKE = ("x 沒有用：x 只給「別家剛打出、被另一家碰走」的牌。機器人打的牌被碰走，或別家吃牌："
           "請打 v 牌 牌（那一家從手上亮出來的 2 張），例如 v 4m 4m。")
V_HELP = "格式不對，沒有用：v 後面打 2 張牌（別家吃、碰時從手上亮出來的 2 張），例如 v 4m 5m。"
PROMPT = ("Discard: tile + seat (e.g. 5p L, or 5p 1), then Enter. x = a person took the last "
          "discard (pong), v 4m 5m = the 2 tiles another seat laid down for a chow, g = game over, "
          "q = quit.")
SEAT_KEYS = {"L": "left", "1": "left", "A": "across", "2": "across", "R": "right", "3": "right"}
SEAT_LETTER = {"left": "L", "across": "A", "right": "R"}


def seat_text(seat: str) -> str:
    return "%s %s" % (SEAT_LETTER[seat], SEAT_ZH[seat])


def parse_entry(text: str) -> Tuple[Optional[int], Optional[str], str]:
    """'5p L' / '5p 1' / '5pL' -> (tile, seat, ""); otherwise (None, None, why)."""
    toks = text.split()
    if len(toks) == 1 and len(toks[0]) >= 2 and toks[0][-1].upper() in SEAT_KEYS:
        toks = [toks[0][:-1], toks[0][-1]]
    if len(toks) != 2:
        # 12/14 game_202834: "9p A9p A" (typed twice) was refused in English only
        return None, None, ("格式不對，沒有用：一次只打一張牌，牌 空格 座位，例如 9p A。請重打。 "
                            "('%s': type the tile and the seat, e.g. 5p L (%s))"
                            % (text.strip(), HINT))
    tile = parse_code(toks[0])
    if tile is None:
        return None, None, ("牌的代碼不對，沒有用，請重打（例如 9p A）。 '%s' is not a tile code. "
                            "Codes: %s." % (toks[0], CODES_TEXT))
    seat = SEAT_KEYS.get(toks[1].upper())
    if seat is None:
        return None, None, ("座位不對，沒有用：L=上家 A=對家 R=下家，請重打。 '%s' is not a seat. "
                            "Seats: %s (or 1 2 3)." % (toks[1], HINT))
    return tile, seat, ""


class TypedCenter:
    """Center reader fed by typed discards (same `read()` result as CenterAreaReader)."""

    def __init__(self, n_spots: int):
        if n_spots < 1:
            raise ConfigError("pick.release_spots_xy needs at least one spot")
        self.n_spots = n_spots
        self.counts: Dict[str, int] = {z: 0 for z in ZONES}
        self.newest: Dict[str, int] = {}
        self.queue: List[tuple] = []            # ("add", seat, tile) | ("take", seat)
        self.last_seat: Optional[str] = None    # seat of the last accepted discard

    def queued_tiles(self) -> List[int]:
        return [e[2] for e in self.queue if e[0] == "add"]

    def apply(self, entry: tuple) -> None:
        if entry[0] == "add":
            _, seat, tile = entry
            self.counts[seat] += 1
            self.newest[seat] = tile
        else:
            seat = entry[1]
            self.counts[seat] = max(0, self.counts[seat] - 1)

    def settled(self, zone_state: Dict[str, Tuple[int, Optional[int]]]) -> bool:
        """True when every applied entry is in the last confirmed snapshot."""
        return all(zone_state.get(z, (0, None))[0] == self.counts[z] for z in SEATS)

    def read(self, img=None, ref_mask=None) -> CenterResult:
        new = [NewTile(seat, (0.0, 0.0), Read(tile, 1.0, 1.0, None, True), [])
               for seat, tile in self.newest.items() if self.counts[seat] > 0]
        return CenterResult(counts=dict(self.counts), outside=0, new_tiles=new,
                            free_spots=[True] + [False] * (self.n_spots - 1), mask=None)


@dataclass
class TypedResult:
    kind: str                       # "queued" | "refused" | "not_used" | "taken" | "seen" | "game_over" | "quit" | "empty"
    tile: Optional[int] = None
    seat: Optional[str] = None
    exchanges: List[dict] = field(default_factory=list)
    why: str = ""
    tiles: List[int] = field(default_factory=list)     # kind "seen" (typed v)


def handle_line(line: str, center: TypedCenter, ask: Callable[[str], str],
                say: Callable[[str], None], known: Optional[Sequence[int]]) -> TypedResult:
    """One typed line -> queued entry (after y), refusal, x / g / q. `known`: copies the
    robot knows of (hand + visible), without the queued entries (added here)."""
    text = (line or "").strip()
    res = TypedResult("empty", exchanges=[dict(prompt="(typed discard)", reply=text)])
    if not text:
        return res
    key = text.lower()
    if key == "q":
        res.kind = "quit"
        return res
    if key == "g":
        res.kind = "game_over"
        return res
    if key == "x":
        if center.last_seat is None:
            res.kind, res.why = "refused", "x: no discard of another seat to take"
            say(NO_TAKE)
            return res
        center.queue.append(("take", center.last_seat))
        res.kind, res.seat = "taken", center.last_seat
        center.last_seat = None                 # a second x takes nothing
        return res
    if key == "v" or key.startswith("v "):
        tiles = [parse_code(t) for t in text.split()[1:]]
        if len(tiles) != 2 or None in tiles or max(tiles) >= 34:
            res.kind, res.why = "refused", "v needs 2 tile codes"
            say(V_HELP)
            return res
        k = list(known) if known is not None else [0] * 34
        for t in center.queued_tiles():
            k[t] += 1
        for t in tiles:
            if fifth_copy(t, k):
                res.kind = "refused"
                res.why = "%s would be a 5th copy" % tile_name(t)
                say("沒有用：%s 已經看到 4 張了，請再看一次牌。" % tile_name(t))
                return res
            k[t] += 1
        res.kind, res.tiles = "seen", tiles
        return res
    tile, seat, why = parse_entry(text)
    if tile is None:
        res.kind, res.why = "refused", why
        say(why)
        return res
    res.tile, res.seat = tile, seat
    if known is not None:
        k = list(known)
        for t in center.queued_tiles():
            k[t] += 1
        if fifth_copy(tile, k):
            res.kind = "refused"
            res.why = "%s: all four %s are already known" % (tile_name(tile), tile_name(tile))
            say("%s: all four %s are already known (hand + tiles seen). Look at the tile "
                "again and type it again." % (tile_name(tile), tile_name(tile)))
            return res
    q = "%s from %s = %s. Correct? y/n " % (tile_name(tile), seat_text(seat), tile_name_zh(tile))
    while True:
        reply = ask(q)
        reply = "" if reply is None else str(reply)
        res.exchanges.append(dict(prompt=q.strip(), reply=reply))
        yn = reply.strip().lower()
        if yn in ("y", "n", ""):                 # "" = nobody answered (app/hands_free.py)
            break
        say("Press y or n.")
    if yn != "y":
        res.kind = "not_used"
        say("Not used. Type the discard again.")
        return res
    center.queue.append(("add", seat, tile))
    center.last_seat = seat
    res.kind = "queued"
    return res


def stdin_poll() -> Optional[str]:
    """One typed line if the teammate pressed Enter, else None (does not wait; Linux / macOS
    terminals, standard library only)."""
    try:
        ready, _, _ = select.select([sys.stdin], [], [], 0)
    except (OSError, ValueError, TypeError):
        return None
    if not ready:
        return None
    line = sys.stdin.readline()
    return line if line else None               # "" = end of input
