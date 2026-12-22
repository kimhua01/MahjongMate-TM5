"""Perception loop: two cameras -> one confirmed game Snapshot.

One observation = one webcam image (hand row) + one TM-camera image (center area),
both at the photo pose:
  hand row  standing positions, left-right offset of every standing tile [mm], and a
            read only at the positions the game asks for (the draw position);
  center    tiles per seat zone, the newest tile of a zone whose count went up, and
            which release spots are free.
A result goes to the game only when TWO CONSECUTIVE observations agree (same
standing positions, same reads, same zone counts and newest tiles, same free
spots, offsets within perception.agree_offset_mm). At most perception.max_images
observations per call; otherwise no snapshot (the loop shows CHECK and tries again).

An observation is unusable (a "problem", it never confirms) when:
  - a requested position has a standing tile whose read margin is below the min_margin
    of its camera (webcam: vision.hand_camera.min_margin; TM camera:
    vision.match.min_margin);
  - a zone count went up but not exactly one new tile was found there, or the new
    tile's read is below the margin (count increases of 2+ in one zone are refused:
    the newest tile is unknown);
  - a read would be a 5th copy: known copies (the game's concealed hand + visible
    tiles) + the copies read now > 4 (an impossible state). The
    game rejects such reads too, but only after storing the new zone count, so that
    discard would be lost; here the snapshot is just tried again.
The robot's own zone never makes a problem: the game only logs it, and an own
discard may lie face-down or be unreadable (its copies are already counted as visible).
Positions that do not count (12/16; `row_filter`, before the two images are compared,
so a flicker there cannot stop a snapshot; what was dropped is in the log line):
  - `ignored`: slots the game never refills (chow / pong pushes): nothing there counts;
  - `occupied` given: a tile in a slot the game knows as empty counts only when the bottom rim
    of its face is seen (RowResult.rim >= occ_new_min_rim): a flat tile behind the row that is
    seen through the empty slot has none.
Zone state (count, newest) and the reference image for "new tiles" change only when
a snapshot is confirmed (`commit`). The newest tile of a zone changes only when its
count goes up; when the count drops it stays (game: the tile left the zone).
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, replace
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from common.config import Config, ConfigError
from mahjong.game import ROBOT_ZONE, ZONES, Snapshot
from mahjong.tiles import N_TYPES, max_copies, tile_name
from .center_area import CenterAreaReader, CenterResult, NewTile
from .hand_row import HandRowReader, RowResult

KEYS = ["perception.agree_offset_mm", "perception.max_images"]


@dataclass
class Observation:
    standing: List[int]
    offsets: Dict[int, float]
    reads: Dict[int, int]                       # accepted reads at requested positions
    zones: Dict[str, Tuple[int, Optional[int]]]
    free_spots: List[bool]
    problems: List[str] = field(default_factory=list)
    detail: dict = field(default_factory=dict)  # for the log file
    center_mask: Optional[np.ndarray] = None
    # doubtful hand reads that a teammate can answer (app/questions.py): one dict per
    # problem with kind "margin" or "copy", pos, label, runner_up
    doubts: List[dict] = field(default_factory=list)

    def snapshot(self) -> Snapshot:
        return Snapshot(standing=list(self.standing), reads=dict(self.reads),
                        zones=dict(self.zones), offsets=dict(self.offsets))

    def summary(self) -> dict:
        return dict(standing=self.standing, offsets=self.offsets,
                    reads={p: tile_name(t) for p, t in self.reads.items()},
                    zones={z: [c, None if t is None else tile_name(t)]
                           for z, (c, t) in self.zones.items()},
                    free_spots=self.free_spots, problems=self.problems,
                    doubts=[dict(d, label=_name(d["label"]), runner_up=_name(d["runner_up"]))
                            for d in self.doubts], **self.detail)


def _name(t: Optional[int]) -> Optional[str]:
    return None if t is None else tile_name(t)


@dataclass
class Confirmed:
    obs: Optional[Observation]                  # None: no two observations agreed
    images: int
    problems: List[str]
    doubts: List[dict] = field(default_factory=list)   # of the last observation with problems
    frames: List[np.ndarray] = field(default_factory=list)  # webcam images of this step (saved on CHECK)
    kind: str = ""          # "moving": every image was clean but no two consecutive ones agreed
    moving: List[int] = field(default_factory=list)   # boxes that differed between those images
    doubt_image: Optional[np.ndarray] = None    # the webcam image the doubts come from


class Cameras:
    """Both cameras at the photo pose: hand = HandCamera (grab(arm_pose, photo_pose)),
    center = CenterCamera (grab(arm)), or None without a center camera (Minimum)."""

    def __init__(self, arm, photo_pose: Sequence[float], hand, center):
        self.arm, self.photo_pose, self.hand, self.center = arm, list(photo_pose), hand, center

    def grab(self):
        return (self.hand.grab(self.arm.pose, self.photo_pose),
                None if self.center is None else self.center.grab(self.arm))


class NoCenter:
    """Center reader when vision.center_camera.enabled is false (12/04, Minimum): no
    image; every zone counts 0 (other players' discards are not seen) and only release
    spot 1 is offered, so the discard always goes to spot 1 (a teammate keeps it clear)."""

    def __init__(self, n_spots: int):
        if n_spots < 1:
            raise ConfigError("pick.release_spots_xy needs at least one spot")
        self.n_spots = n_spots

    def read(self, img, ref_mask=None) -> CenterResult:
        return CenterResult(counts={z: 0 for z in ZONES}, outside=0, new_tiles=[],
                            free_spots=[True] + [False] * (self.n_spots - 1), mask=None)


def row_filter(row: RowResult, ignored: Sequence[int] = (),
               occupied: Optional[Sequence[int]] = None, min_rim: float = 0.0
               ) -> Tuple[RowResult, dict]:
    """(the row without the positions that do not count, what was dropped for the log)."""
    ign = sorted(set(row.standing) & set(ignored))
    thru = [] if occupied is None else sorted(
        p for p in row.standing if p not in occupied and p not in ign
        and row.rim.get(p, 1.0) < min_rim)
    if not ign and not thru:
        return row, {}
    drop = set(ign) | set(thru)
    out = replace(row, standing=[p for p in row.standing if p not in drop],
                  offsets={p: v for p, v in row.offsets.items() if p not in drop},
                  reads={p: v for p, v in row.reads.items() if p not in drop})
    return out, {k: v for k, v in (("ignored_closed", ign), ("seen_through", thru)) if v}


def moved_positions(a: Observation, b: Observation, offset_tol: float) -> List[int]:
    """Boxes where two observations differ (standing, read, or offset beyond offset_tol)."""
    out = set(a.standing) ^ set(b.standing)
    out |= {p for p in set(a.reads) | set(b.reads) if a.reads.get(p) != b.reads.get(p)}
    out |= {p for p in set(a.standing) & set(b.standing)
            if abs(a.offsets.get(p, 0.0) - b.offsets.get(p, 0.0)) > offset_tol}
    return sorted(out)


def agree(a: Observation, b: Observation, offset_tol: float) -> bool:
    if (sorted(a.standing) != sorted(b.standing) or a.reads != b.reads or a.zones != b.zones
            or a.free_spots != b.free_spots):
        return False
    return all(abs(a.offsets[p] - b.offsets[p]) <= offset_tol for p in a.standing)


class Perception:
    def __init__(self, cfg: Config, hand: HandRowReader, center: CenterAreaReader, cameras):
        cfg.require(KEYS)
        self.tol = cfg.get("perception.agree_offset_mm", float)
        self.max_images = cfg.get("perception.max_images", int)
        if self.max_images < 2 or self.tol < 0:
            raise ConfigError("perception.max_images must be >= 2 (two images must agree) "
                              "and agree_offset_mm >= 0")
        self.hand, self.center, self.cameras = hand, center, cameras
        self.ref_mask: Optional[np.ndarray] = None
        self.zone_state: Dict[str, Tuple[int, Optional[int]]] = {z: (0, None) for z in ZONES}
        self.last_hand_img: Optional[np.ndarray] = None

    # ---- one observation ------------------------------------------------------
    def interpret(self, row: RowResult, cen: CenterResult, read_positions: Sequence[int],
                  known: Optional[Sequence[int]] = None,
                  answered: Optional[Dict[int, int]] = None) -> Observation:
        """`answered`: {position: tile} the teammate gave for a doubtful read (override,
        app/questions.py); used instead of the template read while a tile stands there."""
        problems: List[str] = []
        doubts: List[dict] = []
        new_labels: List[int] = []
        reads = {}
        answered = answered or {}
        for pos in read_positions:
            r = row.reads.get(pos)
            if r is None:
                continue                                   # no tile there: the game decides
            if pos in answered:
                reads[pos] = answered[pos]
                new_labels.append(answered[pos])
                continue
            if not r.accepted:
                doubts.append(dict(kind="margin", pos=pos, label=r.label,
                                   runner_up=r.runner_up))
                problems.append("position %d: read %s, margin %.3f below the minimum (second "
                                "best %s)" % (pos, tile_name(r.label), r.margin,
                                              tile_name(r.runner_up) if r.runner_up is not None
                                              else "-"))
                continue
            reads[pos] = r.label
            new_labels.append(r.label)
        zones = {}
        for seat in ZONES:
            cnt = cen.counts.get(seat, 0)
            pc, pn = self.zone_state[seat]
            newest = pn if cnt > 0 else None
            if cnt > pc:
                news = [t for t in cen.new_tiles if t.seat == seat]
                if seat == ROBOT_ZONE:          # own discards: logged only, never a problem
                    ok = [t for t in news if t.read.accepted]
                    newest = ok[-1].read.label if len(ok) == 1 else None
                elif cnt - pc != 1 or len(news) != 1:
                    problems.append("%s zone: %d -> %d tiles, %d new tile(s) found; one new "
                                    "tile at a time" % (seat, pc, cnt, len(news)))
                elif not news[0].read.accepted:
                    r = news[0].read
                    problems.append("%s zone: new tile read %s, margin %.3f below the minimum"
                                    % (seat, tile_name(r.label), r.margin))
                else:
                    newest = news[0].read.label
                    new_labels.append(newest)
            zones[seat] = (cnt, newest)
        if known is not None:
            for t, n in Counter(new_labels).items():
                if 0 <= t < N_TYPES and known[t] + n > max_copies(t):
                    problems.append("read %s would be copy %d (known %d): misread?"
                                    % (tile_name(t), known[t] + n, known[t]))
                    at = [p for p, lab in reads.items() if lab == t and p not in answered]
                    # same wrong read at several flower slots: ask about the first one
                    n_ans = sum(1 for p, lab in reads.items() if lab == t and p in answered)
                    if at and n == len(at) + n_ans:
                        r = row.reads[at[0]]
                        doubts.append(dict(kind="copy", pos=at[0], label=t,
                                           runner_up=r.runner_up))
        detail = dict(new_center_tiles=[t.as_dict() for t in cen.new_tiles],
                      outside_blobs=cen.outside,
                      read_detail={p: r.as_dict() for p, r in row.reads.items()})
        if answered:
            detail["answered_by_teammate"] = {p: tile_name(t) for p, t in answered.items()}
        return Observation(sorted(row.standing), dict(row.offsets), reads, zones,
                           list(cen.free_spots), problems, detail, cen.mask, doubts)

    def observe(self, read_positions: Sequence[int] = (),
                known: Optional[Sequence[int]] = None,
                answered: Optional[Dict[int, int]] = None, ignored: Sequence[int] = (),
                occupied: Optional[Sequence[int]] = None) -> Observation:
        hand_img, center_img = self.cameras.grab()
        self.last_hand_img = hand_img
        row, dropped = row_filter(self.hand.read(hand_img, read_positions), ignored, occupied,
                                  getattr(self.hand, "new_min_rim", 0.0))
        cen = self.center.read(center_img, self.ref_mask)
        obs = self.interpret(row, cen, read_positions, known, answered)
        obs.detail.update(dropped)
        return obs

    # ---- two-image agreement --------------------------------------------------
    def confirmed(self, read_positions: Sequence[int] = (),
                  known: Optional[Sequence[int]] = None,
                  log: Optional[Callable[[dict], None]] = None,
                  answered: Optional[Dict[int, int]] = None, ignored: Sequence[int] = (),
                  occupied: Optional[Sequence[int]] = None) -> Confirmed:
        prev, problems, doubts, frames, moving = None, [], [], [], set()
        doubt_img = None
        for k in range(1, self.max_images + 1):
            obs = self.observe(read_positions, known, answered, ignored, occupied)
            frames.append(self.last_hand_img)
            if log is not None:
                log(dict(event="observation", n=k, **obs.summary()))
            if obs.problems:
                problems, doubts = obs.problems, obs.doubts
                doubt_img = self.last_hand_img
                prev = None
                continue
            if prev is not None and agree(prev, obs, self.tol):
                self.commit(obs)
                return Confirmed(obs, k, [], frames=frames)
            if prev is not None:
                moving |= set(moved_positions(prev, obs, self.tol))
            prev = obs
        if not problems:
            problems = ["%d images, no two consecutive ones agree (tiles moving? hand in view?)"
                        % self.max_images]
            return Confirmed(None, self.max_images, problems, doubts, frames, "moving",
                             sorted(moving), doubt_image=doubt_img)
        return Confirmed(None, self.max_images, problems, doubts, frames,
                         doubt_image=doubt_img)

    def commit(self, obs: Observation) -> None:
        self.ref_mask = obs.center_mask
        self.zone_state = dict(obs.zones)
