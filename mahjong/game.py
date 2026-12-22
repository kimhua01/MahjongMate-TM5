"""Game state machine for the robot's seat.

Pure logic: no hardware, no clock. The app calls `update(snapshot, now)` after
every confirmed perception result (two images agree) and executes the
returned commands on the arm. `now` is in seconds from any fixed origin.

Hand row (webcam, read only while the arm is at the photo pose):
- 17 fixed positions 1..17 (tape marks). Start: 16 tiles in 1..16, position 17
  empty (dealer: all 17).
- A drawn tile goes into the gap left by the robot's most recent discard
  (`draw_position`, suggested) or another gap; the webcam reads only the gaps
  (`read_positions()`).
- After a pong / chow the 2 pushed positions stay empty for the whole game (`closed`,
  12/16): whatever the cameras see there is ignored. The pushed tiles lie flat in their slots
  until the robot has put down its discard; only then the teammates take them to the meld
  area, so the discard never waits for them. "-" positions of a start from the middle of a
  game are closed too, except the draw position. A flower's position is not closed (its
  replacement goes there).
- The other empty positions are discard gaps (`gaps`). A draw is accepted in any of them; the
  most recent one is only the suggestion on the screen. The claimed tile never goes into
  the row (melds lie flat beyond position 17).
Count rule, m = number of exposed melds, n = standing tiles seen:
- n = 16 - 3m: wait;  n = 17 - 3m: own turn (self-drawn win check, then reveal
  or discard);  any other n, or tiles at unexpected positions: status CHECK, no motion.
- After a pong / chow push, discard only after a snapshot shows 14 - 3m
  (old m) = 17 - 3m (new m) tiles at the expected positions (closed ones left out).
- After a discard, the next snapshot must show its position empty, otherwise
  CHECK (pick failed?). A draw is accepted only after that.

Center area (TM camera at the photo pose): every seat
discards in its own zone. The vision layer reports per zone (left 上家,
across 對家, right 下家, robot) the number of tiles and the newest tile.
A count increase in a seat's zone = a new discard by that seat. A tile
appearing in the robot's zone never opens a claim window. Chow only from "left".
Flowers (extra goal, 12/11; `flowers` True): a drawn flower is pushed ("flower"
command); the teammate lays it in the robot's meld area and puts the replacement into the
SAME position, which is read; another flower is pushed again. At the start of the game ALL
flowers go out in one push; the replacements may come in any order and at any time (the
robot does not know whose turn it is: the teammates keep the seat order), each is read, a
flower among them is pushed alone. The phase ends when every open slot holds a normal tile.
Other seats' discards seen during it are kept and handled then. Flowers are kept in
`self.flowers` and never count in n. Other seats' flowers lie in front of their own seat,
never in the center zones.

Claim timing and the human side:
- The window starts when the robot has SEEN the tile; `status` then shows
  "SEEN ..." on screen. The teammate leaves the tile in the zone until then.
- Win on a discard: at once. Pass: nod at once.
- Pong: wait `claim_window_s`; chow: wait `chow_window_s` (longer, 12/16: the TM camera
  must see that another seat ponged the tile). A human WIN or PONG takes the tile out of
  the zone during the window (zone count drops); the robot then cancels its
  claim. A human CHOW waits until the window ends. While the app sets `claim_hold` (the camera
  does not see the claimed tile clearly on its place) the claim waits past the window.
- During the window `status` never says whether the robot wants the tile.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .policy import SEATS, Action, Decision, decide_claim, decide_own_turn, unseen_counts
from .rules import HAND_MELDS
from .tiles import N_TYPES, TileError, is_flower, tile_name, tile_name_zh, tiles_to_str

N_POSITIONS = 17                     # hand row positions 1..17
ROBOT_ZONE = "robot"
ZONES = SEATS + (ROBOT_ZONE,)
SEAT_ZH = {"left": "上家", "across": "對家", "right": "下家", ROBOT_ZONE: "robot"}


def wait_count(n_melds: int) -> int:
    return 3 * (HAND_MELDS - n_melds) + 1          # 16 - 3m


# 12/15: game_203623 put the drawn tile into 17 instead of 13
DRAW_ZH = "機器人摸的牌請直立放進第 %d 格"


@dataclass
class Snapshot:
    """One confirmed perception result (two images agree).

    standing: positions 1..17 where the webcam sees a standing tile.
    reads:    tile read at a position (only the positions the game asked for).
    zones:    zone -> (number of tiles in the zone, newest tile or None).
    offsets:  webcam left-right offset of a tile from its mark [mm, along the row].
    """
    standing: Sequence[int] = ()
    reads: Dict[int, int] = field(default_factory=dict)
    zones: Dict[str, Tuple[int, Optional[int]]] = field(default_factory=dict)
    offsets: Dict[int, float] = field(default_factory=dict)


@dataclass
class Command:
    """What the arm must do. `positions` (1..17) say which standing tiles to act on."""
    kind: str                       # "discard" | "pong" | "chow" | "nod" | "reveal" | "flower"
    positions: List[int] = field(default_factory=list)
    tiles: List[int] = field(default_factory=list)
    reason: str = ""
    teammate: str = ""              # instruction to show the teammate, if any
    offsets: Dict[int, float] = field(default_factory=dict)

    def __str__(self):
        s = "%s %s at %s" % (self.kind, tiles_to_str(self.tiles), self.positions)
        return s + (" | teammate: " + self.teammate if self.teammate else "")


class Phase:
    WAITING = "waiting"             # 16 - 3m tiles; other players are playing
    CLAIM_WINDOW = "claim_window"   # pong / chow decided, waiting for the window to end
    OWN_TURN = "own_turn"           # 17 - 3m tiles in the model; act after the camera agrees
    DISCARDED = "discarded"         # discard sent; waiting to see its position empty
    FLOWER = "flower"               # the robot's flower(s) wait for replacement
    GAME_OVER = "game_over"


class GameState:
    def __init__(self, row: Sequence[Optional[int]], claim_window_s: float,
                 draw_position: Optional[int] = None, claims: bool = True,
                 flowers: bool = False, melds: Optional[List[tuple]] = None,
                 visible: Optional[Sequence[int]] = None, after_claim: bool = False,
                 chow_window_s: Optional[float] = None):
        """`row`: the tiles at positions 1..17 (index 0 = position 1; None = empty),
        teammate-confirmed. 16 tiles: wait for a draw into `draw_position` (default:
        the only empty position). 17 tiles (dealer): own turn first.
        `claims` False (Minimum, config game.claims_enabled): other seats' discards are
        counted as visible and the claim decision is logged, but the robot never acts on
        them (no win on a discard, pong, chow or nod).
        Start from the middle of a game (12/15; app/start_state.py): `melds` = the robot's
        exposed melds [(kind, [3 tiles])], `visible` = counts of every tile seen outside the
        concealed hand (discards and the meld tiles), `after_claim` = own turn right after a
        chow / pong push (discard only, no self-drawn win)."""
        if claim_window_s is None or claim_window_s < 0:
            raise ValueError("claim_window_s must be a number >= 0 (config game.claim_window_s)")
        self.window = float(claim_window_s)
        self.chow_window = self.window if chow_window_s is None else float(chow_window_s)
        if self.chow_window < self.window:
            raise ValueError("chow_window_s must be >= claim_window_s (config game.chow_window_s)")
        self.claim_hold = False               # set by the app before update() (app/loop.py)
        self.claims = bool(claims)
        self.flowers_on = bool(flowers)
        self.win: Optional[dict] = None       # set when the robot wins (mahjong/scoring.py)
        self.events: List[dict] = []          # for the log file; the app drains it
        self.check_info: Optional[dict] = None    # kind of the last CHECK of update()
        self.status = "waiting"               # one line for the teammates' screen
        self._reset(list(row), [(k, list(ts)) for k, ts in (melds or [])],
                    list(visible) if visible is not None else [0] * N_TYPES, draw_position)
        if after_claim:
            if self.phase != Phase.OWN_TURN or not self.melds:
                raise ValueError("after_claim needs 17 - 3m standing tiles and a meld")
            self.after_claim = True

    # ---- state helpers ----------------------------------------------------------
    def _reset(self, row: List[Optional[int]], melds: List[tuple], visible: List[int],
               draw_position: Optional[int]):
        if len(row) != N_POSITIONS:
            raise ValueError("row must list %d positions (None = empty), got %d"
                             % (N_POSITIONS, len(row)))
        for t in row:
            if t is not None and not (0 <= t < N_TYPES or (self.flowers_on and is_flower(t))):
                raise TileError("hand tile must be 0..33%s, got %r"
                                % ("" if self.flowers_on else " (flowers: game.flowers_enabled)",
                                   t))
        self.row: List[Optional[int]] = row
        self.melds: List[tuple] = melds        # (kind, [tiles]) exposed by the robot
        self.visible: List[int] = visible      # seen outside the concealed hand
        self.gaps: List[int] = []              # discard gaps, most recent last
        self.closed: set = set()               # never refilled: ignored by every camera check
        self.after_claim = False
        self.last_discard: Optional[int] = None
        self.zone_prev: Dict[str, Tuple[int, Optional[int]]] = {z: (0, None) for z in ZONES}
        self.pending: Optional[dict] = None    # claim waiting for its window
        self.flowers: List[int] = []           # flowers already pushed out
        self.flower: Optional[dict] = None     # slots {position: flower}, draw: waiting
        self.kept: List[dict] = []             # discards seen during the start flower phase
        self.flower_resume = Phase.WAITING
        self.last_draw: Optional[int] = None
        n, w = len(self.occupied()), wait_count(len(melds))
        empty = [p for p in range(1, N_POSITIONS + 1) if self.row[p - 1] is None]
        if n == w:
            if draw_position is None:
                if len(empty) != 1:
                    raise ValueError("%d empty positions: say where the next draw goes "
                                     "(draw_position)" % len(empty))
                draw_position = empty[0]
            if draw_position not in empty:
                raise ValueError("draw_position %r is not an empty position" % (draw_position,))
            self.gaps = [draw_position]
            self.phase = Phase.WAITING
        elif n == w + 1:
            self.phase = Phase.OWN_TURN
        else:
            raise ValueError("hand has %d tiles, expected %d (wait) or %d (own turn) with %d "
                             "exposed melds" % (n, w, w + 1, len(melds)))
        self.closed = set(empty) - set(self.gaps)
        unseen_counts(self.concealed(), self.visible)
        fl = [self.row[p - 1] for p in self._flower_positions()]
        if len(set(fl)) != len(fl):
            raise ValueError("a flower stands twice in the row: %s" % tiles_to_str(fl))
        if fl:
            self.flower_resume, self.phase = self.phase, Phase.FLOWER

    def _flower_positions(self) -> List[int]:
        return [p for p in self.occupied() if is_flower(self.row[p - 1])]

    @property
    def n_exposed(self) -> int:
        return len(self.melds)

    @property
    def draw_position(self) -> Optional[int]:
        return self.gaps[-1] if self.gaps else None

    def occupied(self) -> List[int]:
        return [p for p in range(1, N_POSITIONS + 1) if self.row[p - 1] is not None]

    def read_positions(self) -> List[int]:
        """Positions the webcam must read in the next snapshot."""
        if self.phase in (Phase.WAITING, Phase.CLAIM_WINDOW):
            return sorted(self.gaps)
        if self.phase == Phase.FLOWER and self.flower is not None:
            return sorted(self.flower["slots"])
        return []

    def concealed(self) -> List[int]:
        c = [0] * N_TYPES
        for t in self.row:
            if t is not None and t < N_TYPES:
                c[t] += 1
        return c

    def n_concealed(self) -> int:
        return sum(self.concealed())

    def _log(self, kind: str, **data):
        self.events.append(dict(event=kind, phase=self.phase, **data))
        if kind == "error":
            self.status = "CHECK: " + data.get("msg", "")

    def _position_of(self, tile: int, exclude: Sequence[int] = ()) -> int:
        for p in range(1, N_POSITIONS + 1):
            if self.row[p - 1] == tile and p not in exclude:
                return p
        raise RuntimeError("tile %s not in hand model" % tile_name(tile))

    # ---- main entry -------------------------------------------------------------
    def update(self, snap: Snapshot, now: float) -> List[Command]:
        if self.phase == Phase.GAME_OVER:
            return []
        self.check_info = None
        if self.phase == Phase.FLOWER:
            return self._flower_step(snap, now)
        hand = self._check_hand(snap)
        if hand == "check":
            return []                          # no motion; zones are read again later
        if hand == "draw":
            if self.pending is not None:
                self._cancel("robot's draw arrived before the window ended")
            new = self._zone_events(snap)
            if new is not None:
                self._log("warning", msg="new discard ignored: draw in the same snapshot",
                          seat=new[0], tile=tile_name(new[1]))
            return self._on_draw(snap)
        if self.phase == Phase.OWN_TURN:
            new = self._zone_events(snap)
            if new is not None:
                self._log("warning", msg="new discard ignored during the robot's turn",
                          seat=new[0], tile=tile_name(new[1]))
            return [self._own_turn(snap)]

        new = self._zone_events(snap)
        if new is not None:
            if self.pending is not None:
                self._cancel("newer discard")
            return self._on_discard(new[0], new[1], now, snap)
        if (self.pending is not None and now >= self.pending["deadline"]
                and not self.claim_hold):
            return self._execute_claim(snap)
        return []

    # ---- hand row (webcam) --------------------------------------------------------
    def _check(self, msg: str, kind: str = "other", **data) -> str:
        self._log("error", msg=msg, **data)
        self.check_info = dict(kind=kind, **data)
        return "check"

    def _check_hand(self, snap: Snapshot) -> str:
        """'ok', 'draw' or 'check' (status CHECK set)."""
        seen = set(snap.standing) - self.closed
        bad = [p for p in seen if isinstance(p, bool) or not isinstance(p, int)
               or not 1 <= p <= N_POSITIONS]
        if bad:
            return self._check("webcam positions out of range: %s" % sorted(map(str, bad)))
        model = set(self.occupied())
        m = self.n_exposed
        n, w = len(seen), wait_count(m)
        if self.phase == Phase.DISCARDED:
            p = self.last_discard
            if seen == model:
                self.phase = Phase.WAITING
                self._log("discard_confirmed", position=p)
                self.status = ("waiting | robot's next draw goes into position %d | " + DRAW_ZH) % (p, p)
                return "ok"
            if seen == model | {p}:
                return self._check("position %d still has a standing tile after the discard: "
                                   "pick failed? Put the tile in the robot's zone" % p,
                                   kind="not_empty", position=p)
            if model <= seen and len(seen - model) == 1 and seen - model <= set(self.gaps):
                self.phase = Phase.WAITING     # the draw already stands in another gap: the
                self._log("discard_confirmed", position=p)       # next look reads it
                self.status = "waiting | a new tile at position %d, reading it" % min(seen - model)
                return "ok"
            return self._check_mismatch(seen, model, n, w)
        if self.phase == Phase.OWN_TURN:
            if seen == model:
                return "ok"
            return self._check_mismatch(seen, model, n, w + 1)
        # WAITING or CLAIM_WINDOW: the model has 16 - 3m tiles
        if seen == model:
            return "ok"
        if n == w + 1 and model <= seen and seen - model <= set(self.gaps):
            return "draw"                      # any gap (12/16), draw_position suggested
        return self._check_mismatch(seen, model, n, w)

    def teammate_confirms_empty(self, position: int) -> None:
        """The teammate says the discarded position is empty although the webcam still sees a
        standing tile there (12/08): the discard counts as confirmed, so the
        next tile seen at that position counts as the robot's draw."""
        if self.phase != Phase.DISCARDED or position != self.last_discard:
            raise RuntimeError("no unconfirmed discard at position %d" % position)
        self.phase = Phase.WAITING
        self._log("discard_confirmed", position=position, by="teammate")
        self.status = ("waiting | box %d counts as empty (teammate); the robot's next draw "
                       "goes into position %d" % (position, position))

    def _check_mismatch(self, seen, model, n, expected) -> str:
        m = self.n_exposed
        if n != expected:
            return self._check("%d standing tiles, expected %d (%d exposed melds: %d = wait, "
                               "%d = own turn)" % (n, expected, m, wait_count(m),
                                                   wait_count(m) + 1),
                               missing=sorted(model - seen), extra=sorted(seen - model))
        return self._check("standing tiles at unexpected positions: missing %s, extra %s"
                           % (sorted(model - seen), sorted(seen - model)),
                           missing=sorted(model - seen), extra=sorted(seen - model))

    def _on_draw(self, snap: Snapshot) -> List[Command]:
        (g,) = set(snap.standing) - self.closed - set(self.occupied())
        tile = snap.reads.get(g)
        if tile is None:
            self._check("no webcam read for the new tile at position %d" % g)
            return []
        if is_flower(tile) and self.flowers_on:
            cmds = self._flower_out({g: tile}, snap, draw=True)
            if cmds:                           # [] = CHECK (misread): still waiting
                self.after_claim = False
                self.phase = Phase.FLOWER
            return cmds
        if not 0 <= tile < N_TYPES:
            self._check("tile %s at position %d is not supported (flowers: "
                        "game.flowers_enabled)" % (tile_name(tile), g))
            return []
        c = self.concealed()
        c[tile] += 1
        try:
            unseen_counts(c, self.visible)
        except TileError as exc:
            self._check("read at position %d rejected: %s" % (g, exc), tile=tile_name(tile))
            return []                          # wait for a better read
        if g != self.draw_position:
            self._log("draw_elsewhere", position=g, suggested=self.draw_position)
        self.gaps.remove(g)
        self.row[g - 1] = tile
        self.last_draw = tile
        self.after_claim = False
        self.phase = Phase.OWN_TURN
        self._log("draw", tile=tile_name(tile), position=g, hand=tiles_to_str(self._tiles()))
        return [self._own_turn(snap)]

    # ---- flowers (extra goal) ------------------------------------------------------
    @property
    def start_flowers(self) -> bool:
        """True during the flower phase at the start of the game (not for a drawn flower)."""
        return self.phase == Phase.FLOWER and (self.flower is None or not self.flower["draw"])

    def _flower_out(self, slots: Dict[int, int], snap: Snapshot, draw: bool) -> List[Command]:
        """Push the flowers {position: tile} out in one push; every replacement comes into
        one of the open slots."""
        for k, t in slots.items():
            if t in self.flowers:
                self._check("flower %s at position %d was already out: misread?"
                            % (tile_name(t), k))
                return []
        order = sorted(slots)
        tiles = [slots[p] for p in order]
        self.flowers += tiles
        for p in order:
            self.row[p - 1] = None
        if self.flower is None:
            self.flower = dict(slots={}, draw=draw)
        self.flower["slots"].update(slots)
        at = ", ".join(map(str, order))
        names = " ".join(tile_name_zh(t) for t in tiles)
        teammate = ("arm back at the photo pose: lay %s in the meld area beyond position 17, "
                    "replacement tile(s) into position %s" % (names, at))
        self._log("flower", tiles=[tile_name(t) for t in tiles], positions=order, draw=draw)
        self.status = "robot's flower %s (position %s) | %s" % (names, at, teammate)
        return [Command("flower", order, tiles, "flower", teammate, _offsets(snap, order))]

    def _flower_step(self, snap: Snapshot, now: float) -> List[Command]:
        if self.start_flowers:
            self._keep_discards(snap)
            if self.check_info is not None:
                return []
        seen, model = set(snap.standing) - self.closed, set(self.occupied())
        first = self.flower is None                   # start of the game: nothing pushed yet
        slots = {} if first else self.flower["slots"]
        filled = seen - model
        if model - seen or filled - set(slots):
            self._check_mismatch(seen, model, len(seen), len(seen))
            return []
        # read every new tile; nothing is stored unless all of them are fine
        c, new = self.concealed(), {}
        for p in sorted(filled):
            tile = snap.reads.get(p)
            if tile is None:
                self._check("no webcam read for the replacement at position %d" % p)
                return []
            if tile == slots[p]:
                self._check("the flower %s still stands at position %d: push failed? Lay it in "
                            "the meld area beyond position 17" % (tile_name_zh(tile), p),
                            kind="flower_standing", position=p)
                return []
            if is_flower(tile):
                if tile in self.flowers or tile in new.values():
                    self._check("flower %s at position %d was already seen: misread?"
                                % (tile_name(tile), p))
                    return []
            else:
                c[tile] += 1
                try:
                    unseen_counts(c, self.visible)
                except TileError as exc:
                    self._check("read at position %d rejected: %s" % (p, exc),
                                tile=tile_name(tile))
                    return []
            new[p] = tile
        if not first and self.flower["draw"] and new:
            (p, tile), = new.items()                  # a flower drawn during play: one slot
            if is_flower(tile):
                return self._flower_out({p: tile}, snap, True)
            self.flower = None
            self._log("flower_replaced", tile=tile_name(tile), position=p)
            self.phase = Phase.WAITING
            return self._on_draw(snap)
        for p, tile in new.items():
            self.row[p - 1] = tile
            del slots[p]
            self._log("flower_replaced", tile=tile_name(tile), position=p)
        out = self._flower_positions()
        if out:
            # at the start all of them in one push; a replacement that is a flower alone (a
            # second one still stands in the model and is pushed on the next step)
            return self._flower_out({p: self.row[p - 1] for p in (out if first else out[:1])},
                                    snap, False)
        if slots:
            self.status = "waiting for the flower replacement at position %s" % ", ".join(
                map(str, sorted(slots)))
            return []
        self.flower = None
        self.phase = self.flower_resume
        self._log("flower_phase_end", hand=tiles_to_str(self._tiles()))
        if self.phase == Phase.OWN_TURN:
            return [self._own_turn(snap)]
        self.status = "waiting | all flowers replaced"
        return self._kept_discards(now, snap)

    def _keep_discards(self, snap: Snapshot) -> None:
        """A discard of another seat during the flower phase at the start: kept, logged, and
        handled when the phase ends (12/11). One that leaves its zone again is dropped."""
        new = self._zone_events(snap)
        self.kept = [k for k in self.kept if self.zone_prev[k["seat"]][0] >= k["count"]]
        if new is not None:
            seat, tile = new
            self.kept.append(dict(seat=seat, tile=tile, count=self.zone_prev[seat][0]))
            self._log("discard_kept", seat=seat, tile=tile_name(tile))

    def _kept_discards(self, now: float, snap: Snapshot) -> List[Command]:
        """The newest kept discard is handled like one seen now; older ones (the game went on
        without the robot) only count as visible."""
        kept, self.kept = self.kept, []
        for k in kept[:-1]:
            vis = list(self.visible)
            try:
                vis[k["tile"]] += 1
                unseen_counts(self.concealed(), vis)
            except (TileError, IndexError) as exc:
                self._log("warning", msg="kept discard rejected: %s" % exc, seat=k["seat"])
                continue
            self.visible = vis
        return self._on_discard(kept[-1]["seat"], kept[-1]["tile"], now, snap) if kept else []

    def _own_turn(self, snap: Snapshot) -> Command:
        d = decide_own_turn(self.concealed(), self.n_exposed, self.visible,
                            can_win=not self.after_claim)
        self._log("own_turn", after_claim=self.after_claim, decision=d.kind,
                  hand=tiles_to_str(self._tiles()))
        if d.kind == Action.WIN:
            return self._win("self-drawn win (自摸)", snap, self.last_draw, None)
        y = d.tiles[0]
        pos = self._position_of(y)
        self.row[pos - 1] = None
        self.gaps.append(pos)
        self.last_discard = pos
        self.visible[y] += 1
        self.after_claim = False
        self.phase = Phase.DISCARDED
        teammate = ("put the robot's next drawn tile into position %d (" + DRAW_ZH + ")") % (pos, pos)
        self._log("discard", tile=tile_name(y), position=pos, reason=d.reason)
        self.status = "robot discards %s (position %d) | %s" % (tile_name(y), pos, teammate)
        return Command("discard", [pos], [y], d.reason, teammate, _offsets(snap, [pos]))

    # ---- center area (TM camera) --------------------------------------------------
    def _zone_events(self, snap: Snapshot) -> Optional[Tuple[str, int]]:
        """Update zone counts; return the newest discard (seat, tile) of another seat."""
        new = None
        for z in ZONES:
            if z not in snap.zones:
                continue                       # zone not reported: keep the old count
            cnt, newest = snap.zones[z]
            pc, pn = self.zone_prev[z]
            self.zone_prev[z] = (cnt, newest)
            if self.pending is not None and z == self.pending["seat"] and (
                    cnt < self.pending["count"] or newest != self.pending["tile"]):
                self._cancel("tile left the zone (another seat won or ponged)")
            if cnt <= pc:
                continue
            if cnt > pc + 1:
                self._log("warning", msg="%d new tiles in one zone; only the newest is used"
                          % (cnt - pc), zone=z)
            if z == ROBOT_ZONE:
                self._log("robot_zone", count=cnt,
                          tile=None if newest is None else tile_name(newest))
                continue                       # never opens a claim window
            if newest is None:
                self._check("new tile in the %s zone, but no read" % SEAT_ZH[z])
                continue
            if new is not None:
                self._log("warning", msg="two new discards in one snapshot",
                          seats=[new[0], z])
            new = (z, newest)
        return new

    def _on_discard(self, seat: str, tile: int, now: float, snap: Snapshot) -> List[Command]:
        if not 0 <= tile < N_TYPES:
            self._log("error", msg="discard %d not supported" % tile, seat=seat)
            return []
        vis = list(self.visible)
        vis[tile] += 1
        try:
            unseen_counts(self.concealed(), vis)
        except TileError as exc:
            self._log("error", msg="discard read rejected: %s" % exc, seat=seat)
            return []
        self.visible = vis
        d = decide_claim(self.concealed(), self.n_exposed, self.visible, tile, seat)
        self._log("discard_seen", seat=seat, tile=tile_name(tile), decision=d.kind,
                  reason=d.reason)
        seen = "SEEN %s from %s" % (tile_name(tile), SEAT_ZH[seat])
        if not self.claims:
            self.status = seen + ": claims off (Minimum)" + (
                (" | robot's next draw goes into position %d | " + DRAW_ZH) % (self.draw_position,
                                                                       self.draw_position)
                if self.draw_position else "")
            return []
        if d.kind == Action.WIN:
            return [self._win("win on %s from %s" % (tile_name(tile), seat), snap, tile, seat)]
        if d.kind == Action.PASS:
            self.status = seen + ": robot passes"
            return [Command("nod", [], [tile], d.reason)]
        window = self.chow_window if d.kind == Action.CHOW else self.window
        self.pending = dict(seat=seat, tile=tile, decision=d, deadline=now + window,
                            count=self.zone_prev[seat][0])
        self.phase = Phase.CLAIM_WINDOW
        # same text whether or not the robot will claim: do not reveal the hand
        self.status = seen + ": window (win / pong: take it now; chow: wait)"
        return []

    def _end_pending(self):
        self.pending = None
        self.phase = Phase.WAITING

    def _cancel(self, reason: str):
        p = self.pending
        self._log("claim_cancelled", seat=p["seat"], tile=tile_name(p["tile"]),
                  claim=p["decision"].kind, reason=reason)
        self.status = "%s from %s gone: robot does not claim" % (
            tile_name(p["tile"]), SEAT_ZH[p["seat"]])
        self._end_pending()

    def _execute_claim(self, snap: Snapshot) -> List[Command]:
        p = self.pending
        d: Decision = p["decision"]
        positions: List[int] = []
        for t in d.tiles:
            positions.append(self._position_of(t, exclude=positions))
        for pos in positions:
            self.row[pos - 1] = None
        self.closed |= set(positions)           # empty for the rest of the game
        for t in d.tiles:
            self.visible[t] += 1                # our tiles are now exposed
        self.melds.append((d.kind, list(d.tiles) + [p["tile"]]))
        self.pending = None
        self.after_claim = True
        self.phase = Phase.OWN_TURN             # discard after the camera shows 17 - 3m
        self.status = "robot %s %s from %s" % (d.kind.upper(), tile_name(p["tile"]),
                                               SEAT_ZH[p["seat"]])
        self._log(d.kind, tile=tile_name(p["tile"]), seat=p["seat"],
                  used=tiles_to_str(d.tiles), positions=positions, reason=d.reason)
        return [Command(d.kind, positions, list(d.tiles), d.reason,
                        "lay the claimed %s from the %s zone and the 2 pushed tiles flat in "
                        "the meld area beyond position 17" % (tile_name(p["tile"]), SEAT_ZH[p["seat"]]),
                        _offsets(snap, positions))]

    def _win(self, reason: str, snap: Snapshot, tile: Optional[int],
             seat: Optional[str]) -> Command:
        """`tile`: the winning tile (None = not known); `seat`: who discarded it (None =
        self-drawn)."""
        positions = self.occupied()
        counts = self.concealed()
        if seat is not None:
            counts[tile] += 1
        self.win = dict(concealed=counts, melds=[(k, list(ts)) for k, ts in self.melds],
                        tile=tile, self_drawn=seat is None, seat=seat,
                        flowers=list(self.flowers))
        self.phase = Phase.GAME_OVER
        self.status = "robot WINS (%s)" % reason
        self._log("win", reason=reason, hand=tiles_to_str(self._tiles()))
        return Command("reveal", positions, self._tiles(), reason, "",
                       _offsets(snap, positions))

    def add_visible(self, tiles: Sequence[int], why: str) -> List[int]:
        """Tiles seen in another seat's meld (12/16): the 2 tiles a pong adds to the
        taken discard (typed x), or the 2 hand tiles of a chow (typed v). Never more than 4
        copies in all (capped, logged). Returns the tiles really added."""
        added = []
        for t in tiles:
            if 0 <= t < N_TYPES and self.concealed()[t] + self.visible[t] < 4:
                self.visible[t] += 1
                added.append(t)
        self._log("visible_added", tiles=tiles_to_str(added), why=why,
                  capped=len(added) < len(tiles), asked=[tile_name(t) for t in tiles])
        return added

    def _tiles(self) -> List[int]:
        return [t for t in self.row if t is not None]

    # ---- keyboard overrides ---------------------------------------------------
    def override_own_turn(self, tile: int) -> List[Command]:
        """Teammate says: the robot's drawn tile `tile` stands at the draw position."""
        self._log("override", what="own_turn", tile=tile_name(tile))
        if self.phase not in (Phase.WAITING, Phase.CLAIM_WINDOW, Phase.DISCARDED):
            raise ValueError("override_own_turn: the hand model is not waiting for a draw "
                             "(phase %s); use override_reset" % self.phase)
        self.pending = None
        self.phase = Phase.WAITING
        g = self.draw_position
        return self._on_draw(Snapshot(self.occupied() + [g], {g: tile}))

    def override_reset(self, row: Sequence[Optional[int]], melds: List[tuple],
                       visible: Sequence[int], draw_position: Optional[int] = None):
        """Teammate re-enters the whole state (row by position, melds, visible tiles)."""
        self._log("override", what="reset")
        self._reset(list(row), [(k, list(ts)) for k, ts in melds], list(visible),
                    draw_position)

    def override_game_over(self, reason: str = "teammate"):
        self._log("override", what="game_over", reason=reason)
        self.phase = Phase.GAME_OVER


def _offsets(snap: Snapshot, positions: Sequence[int]) -> Dict[int, float]:
    return {p: float(snap.offsets[p]) for p in positions if p in snap.offsets}
