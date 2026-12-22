"""A simulated table for offline runs of the whole program (tests, tools/demo_script.py).

Everything is the real code (game engine, policy, main loop, typed discards, actions, arm
scripts on a FakeArm) except the cameras: the perception here returns what really stands on
the simulated table. Positions come from guide A (layout.source "coordinates" forced), so no
image is needed. Nothing moves and no file is written outside the log folder.
"""
from __future__ import annotations

import copy
import os
import sys
import tempfile
from typing import Dict, List, Optional, Sequence

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from app.center_input import TypedCenter  # noqa: E402
from app.main import tai_scorer  # noqa: E402
from app.loop import GameLog, MainLoop  # noqa: E402
from common import session_layout as sl  # noqa: E402
from common.config import DEFAULT_PATH, Config  # noqa: E402
from mahjong.game import N_POSITIONS, ZONES, GameState  # noqa: E402
from mahjong.tiles import parse_tiles, tile_index  # noqa: E402
from robot.actions import Actions  # noqa: E402
from robot.arm import FakeArm  # noqa: E402
from robot.positions import SessionLayoutPositions  # noqa: E402
from vision.perception import Confirmed, Observation  # noqa: E402


class TruePerception:
    """Same interface as vision.perception.Perception, read from the simulated table."""
    hand = None

    def __init__(self, sim: "TableSim"):
        self.sim, self.center = sim, sim.center
        self.zone_state = {z: (0, None) for z in ZONES}

    def confirmed(self, read_positions=(), known=None, log=None, answered=None, ignored=(),
                  occupied=None) -> Confirmed:
        if self.sim.auto is not None:
            self.sim.clock += self.sim.WEBCAM_S
            self.sim.teammates()
        row = {p: t for p, t in self.sim.row.items() if p not in ignored}
        cen = self.center.read()
        zones = {z: (n, self.center.newest.get(z) if n else None)
                 for z, n in cen.counts.items()}
        self.zone_state = dict(zones)
        obs = Observation(sorted(row), {}, {p: row[p] for p in read_positions if p in row},
                          zones, list(cen.free_spots))
        return Confirmed(obs, 2, [])


class TableSim:
    def __init__(self, hand, speed_step: Optional[int] = None, config: str = DEFAULT_PATH,
                 changes: Optional[Dict[str, object]] = None, flowers: bool = False,
                 start: Optional[dict] = None, auto: bool = False):
        """`auto`: the discards come from a simulated TM camera (tools/tm_table.py) through the
        real detector and app/auto_center.py; the clock then runs with the arm and the images.
        `hand`: tile text (positions 1.. in this order) or a list of 17 tiles / None.
        `start`: GameState arguments of a scenario start (app/start_state.from_dict); then
        `hand` is ignored and the table is its row."""
        base = Config.load(config)
        d = copy.deepcopy(base._data)
        d["layout"]["source"] = "coordinates"
        d["game"]["claims_enabled"] = True
        d["game"]["center_input"] = "typed"
        if speed_step is not None:
            for k, v in d["speed_steps"]["S%d" % speed_step].items():
                sl._set(d, k, v)
        for k, v in (changes or {}).items():
            sl._set(d, k, v)
        cfg = Config(d, "table_sim")
        if auto:
            from tools import tm_table
            cfg = tm_table.lab_config(cfg)
        self.cfg, self.auto, self.table, self.events, self.typed_lines = cfg, None, None, [], 0
        if start is not None:
            hand = start["row"]
        tiles = parse_tiles(hand) if isinstance(hand, str) else list(hand)
        tiles += [None] * (N_POSITIONS - len(tiles))
        self.row: Dict[int, int] = {p: t for p, t in enumerate(tiles, 1) if t is not None}
        self.arm = FakeArm(cfg, echo=False)
        positions = SessionLayoutPositions(data=sl.method_b_layout(cfg))
        self.actions = Actions(self.arm, cfg, positions=positions)
        self.center = TypedCenter(len(cfg.get("pick.release_spots_xy", list)))
        self.clock, self.inbox, self.said = 0.0, [], []
        extra = {} if start is None else dict(
            draw_position=start["draw_position"], melds=start["melds"],
            visible=start["visible"], after_claim=start["after_claim"])
        self.game = GameState(tiles, cfg.get("game.claim_window_s", float),
                              flowers=flowers,
                              chow_window_s=cfg.get("game.chow_window_s", float), **extra)
        self.log = GameLog(folder=tempfile.mkdtemp())
        ask, poll, hold = lambda q="": "y", self._keyboard, None
        self.actions.go_photo()
        if auto:
            from app.auto_center import AutoCenter
            from vision.tm_discard import DiscardDetector
            det = DiscardDetector(cfg)
            self.table = tm_table.TmTable(cfg, det)
            self.auto = AutoCenter(cfg, self, self.arm, self._note, os.path.join(
                os.path.dirname(self.log.path), "camera"), detector=det, say=self.said.append)
            self.auto.attach(self.game, self.center)
            self.auto.first_baseline()
            ask, poll, hold = self.auto.ask_with(self._nobody), self.auto.poll_with(poll), (
                self.auto.hold)
        self.loop = MainLoop(self.game, TruePerception(self), self.actions, self.log,
                             clock=self.now, ask=ask, say=self.said.append, typed=self.center,
                             poll=poll, claim_hold=hold,
                             meld_area=cfg.get("layout.meld_area", str), tai=tai_scorer(cfg))

    # ---- full auto: nobody at the keyboard ------------------------------------------------
    IMAGE_S, WEBCAM_S = 3.0, 1.5          # 12/15 logs: one TM image 2.5-4.7 s; with the webcam
                                          # snapshot one look every 4.0-4.5 s (median)

    def now(self) -> float:
        """Seconds: the arm's motions + images (auto), or the clock of the typed runs."""
        return self.clock + (self.arm.sim_time_s if self.auto is not None else 0.0)

    def _note(self, e: dict) -> None:
        self.events.append(dict(e, at=round(self.now(), 1)))
        self.log.write(e)

    def _keyboard(self) -> Optional[str]:
        if not self.inbox:
            return None
        self.typed_lines += 1
        return self.inbox.pop(0)

    def _nobody(self, q="") -> str:
        raise AssertionError("the program asks, nobody is at the keyboard: %s" % q)

    def grab(self, arm):
        """The camera of AutoCenter (vision/center_camera.CenterCamera.grab)."""
        if list(arm.pose) != list(self.cfg.get_vector("robot.photo_pose", 6)):
            raise RuntimeError("not at the photo pose")
        self.clock += self.IMAGE_S
        self.teammates()
        return self.table.image()

    plan: List = []                       # [(time, function)]: what the teammates do when

    def teammates(self) -> None:
        for t, f in [p for p in self.plan if p[0] <= self.now()]:
            self.plan = [p for p in self.plan if p[1] is not f]
            f()

    def later(self, seconds: float, f) -> None:
        self.plan = self.plan + [(self.now() + seconds, f)]

    # ---- the teammates ------------------------------------------------------------------
    def type(self, *lines: str) -> None:
        self.inbox.extend(lines)

    def step(self) -> str:
        return self.loop.step()

    def status(self) -> str:
        return self.loop.status

    def wait(self, seconds: float) -> str:
        self.clock += seconds
        return self.step()

    def discard(self, tile: str, seat: str) -> str:
        """Another seat discards `tile`; `seat` = L / A / R (上家 / 對家 / 下家)."""
        self.type("%s %s" % (tile, seat))
        return self.step()

    def take_away(self, positions: Sequence[int]) -> None:
        for p in positions:
            self.row.pop(p, None)

    def put(self, position: int, tile) -> None:
        if position in self.row:
            raise ValueError("position %d is not empty" % position)
        self.row[position] = tile if isinstance(tile, int) else tile_index(tile)

    def draw(self, tile) -> int:
        """The teammate puts the robot's draw (or a flower's replacement: the lowest open
        slot) into its gap."""
        g = min(self.game.flower["slots"]) if self.game.flower else self.game.draw_position
        self.put(g, tile)
        return g

    def actions_done(self) -> List[dict]:
        return list(self.loop.actions_done)
