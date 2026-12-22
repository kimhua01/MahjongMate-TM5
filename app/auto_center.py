"""Typed center input filled in by the TM camera (scenario "needs": {"center": "auto"}).

Target keeps game.center_input "typed": this module only produces the typed lines ("7m R", "x")
that a teammate would type, and answers the "Correct? y/n" of that line with y. The keyboard
still works at the same time and comes first (q, g, x, or a correction).

When it looks (one or two TM images per loop step, vision.center_camera source, the same
Vision_DoJob(job1) as tools/pick_test.py snap): only in the phases waiting / claim window, with no
typed line still queued, and with the arm at robot.photo_pose (CenterCamera.grab refuses any
other pose). A discard is reported when two images in a row accept the same tile in the same
seat (centres within 6 px). Then that image is the baseline.

Baseline (12/16): the old image stays the baseline while the robot acts. The photo pose
repeats to <= 0.8 px (12/15 images, hours and many motions apart), so a discard laid down while
the arm still moves, or right after it stops, is seen as new. Nobody has to wait for "baseline
taken" on the screen. Only the first image of a game (`first_baseline`, before the first turn)
needs an empty or untouched center. A typed discard still makes the next image the baseline.

Tiles that leave the table (12/16, reworked for that baseline): when two still images agree,
the place of every tile that is gone gets the background of that place. Then the same two
images are checked again, so a new discard laid down at the same time is reported at once. A
tile that only moved inside its own seat's zone (same tile gone and new in the same images) is
no new discard.

Pong by another seat during the robot's chow window: the place of the claimed discard is
compared with how it looked with the tile and before the tile. Gone in two images in a row with
no motion between them -> the line "x" (the claim is cancelled, +2 copies, as typed). A hand over
the tile is neither "there" nor "gone". `hold()` is True until the tile is seen on its place
again: the chow waits past its window, it is never made on an unclear image.

Not clear: a new tile whose seat is not clear, or any other refused change (low score,
several changes), that looks the same in two images -> gripper clap + one message, repeated every
ui.clap_every_s until the center is clear (two equal images again), a discard is typed, or the
tile is gone. No Enter. Two looks without any TM image clap too.

Melds of the other seats (vision.auto_center.meld_zones, default false; scenario "needs":
{"meld_zones": true}): after a discard of another seat left the table, vision/meld_zone.py looks
for its three tiles at a wall; two equal images -> the two other tiles count as seen, once. After
an x / v (camera or typed) they are counted already: the meld is read and logged ("meld_seen",
counted "x" / "v", nothing added). A typed x / v after the camera counted the meld is ignored.

Not handled: g (a person won: type g, or stop the program), the 2 hand tiles of another seat's
chow (unknown, documented limit), the robot's flowers. The robot's own discards stay in the
robot's sector (masked); a teammate who moves one into another seat's sector makes it look like
that seat's discard.
"""
from __future__ import annotations

import math
import os
import time
from typing import Callable, List, Optional, Tuple

import cv2
import numpy as np

from app import attention
from vision.edge_review import retry_edge
from mahjong.game import Phase
from mahjong.tiles import tile_name
from vision.meld_zone import read_meld
from vision.tm_discard import LETTER, DiscardDetector, light_mask

SEAT_UNCLEAR = "請把剛出的牌往自己那家的中間移一點"
TILE_UNCLEAR = "請把剛出的牌擺正、跟其他牌分開一點"
NO_IMAGE = "TM 相機沒有新的影像：請看終端機 4、5"
SAME_PX = 6                               # the same tile in two images: centres this close
BACK_PX = 40                              # a covered tile that is seen again ...
BACK_IMAGES = 10                          # ... at most this many images later (then a new one)
MELD_IMAGES = 20                          # images to look for the meld of a taken discard
GONE_SHARE = 0.10                         # light share of a discard's place once it is gone
GREY_STEP = 25                            # a pixel of a tile's place changed (grey levels)
SAME_SHARE = 0.15                         # at most this share of changed pixels = looks the same
FIRST_LOOKS = 3                           # tries for the first image of a game
NO_IMAGE_LOOKS = 2                        # looks without an image before the clap
WATCH = (Phase.WAITING, Phase.CLAIM_WINDOW)


def _inside(shape, quad) -> "np.ndarray":
    mask = np.zeros(shape[:2], np.uint8)
    cv2.fillConvexPoly(mask, np.int32(np.round(quad)), 1)
    return mask > 0


def _share(light, quad) -> float:
    return float(light[_inside(light.shape, quad)].mean())


def _changed(a, b) -> float:
    """Share of changed pixels of two equal pixel lists (n, 3)."""
    d = np.abs(a.astype(np.int16).mean(axis=1) - b.astype(np.int16).mean(axis=1))
    return float((d > GREY_STEP).mean())


class AutoCenter:
    def __init__(self, cfg, camera, arm, log: Callable[[dict], None], folder: str,
                 detector: Optional[DiscardDetector] = None, say: Callable[[str], None] = print):
        self.camera, self.arm, self.log, self.say = camera, arm, log, say
        self.detector = detector or DiscardDetector(cfg)
        self.folder = folder
        os.makedirs(folder, exist_ok=True)
        self.game = self.typed = None
        self.base = None
        self.stale = True                     # next image = baseline (first one, typed discard)
        self.typed_n: Optional[int] = None    # discards entered when one was typed by hand
        self.sent = None                      # (line, discards entered before it, baseline)
        self.refused_line: Optional[str] = None
        self.acted = False                    # the robot acted since the last image
        self.pending = None                   # (tile, seat, centre) of the first image
        self.auto_line: Optional[str] = None  # the line the next "Correct?" belongs to
        self.n = 0
        self.last_reason = None
        self.refused = None                   # (info, frame) of the last refused image
        self.no_image = 0
        self.signal = None                    # attention.Watch while the teammates are asked
        self.placed = []                      # known discards: dict(label, seat, center, quad, ...)
        self.gone = []                        # those that left the table
        self.prev = None                      # the last image, only while the scene moved
        self.holding = False                  # the claimed tile is not clearly on its place
        self.taken_prev = None                # the last image if the claimed tile was gone in it
        self.covered_prev = None              # ... if its place was covered or looked different
        self.meld_zones = cfg.get("vision.auto_center.meld_zones", bool)
        self.meld = None                      # dict(tile, base, until, seen, last) of a taken one
        self.by_hand = None                   # "x" / "v": counted for the last discard
        self.auto_x = False                   # the camera gave the x of the last discard
        self.meld_counted = False             # ... or counted its meld
        self.n_melds = 0                      # the robot's melds when the last discard was seen

    def attach(self, game, typed) -> None:
        self.game, self.typed = game, typed

    # ---- the hooks for MainLoop ----------------------------------------------------------
    def poll_with(self, keyboard: Callable[[], Optional[str]]) -> Callable[[], Optional[str]]:
        def poll():
            line = keyboard()
            if line is not None and self.sent is not None:
                self._check_sent()                # before an x lowers the count again
            key = "" if line is None else line.strip().lower()[:1]
            if (key == "x" and self.auto_x) or (key in ("x", "v") and self.meld_counted):
                self.say("TM 相機已經看到那張牌被拿走，這個 %s 不用再算一次。" % key)
                self.log(dict(source="auto_center", event="typed_%s_ignored" % key))
                return None                   # else the 2 other copies would count twice
            if line is not None:
                self.pending = None
                if self._is_discard(line):
                    self.typed_n = self._typed_count()    # see poll(): used or refused?
                    self.auto_x = self.meld_counted = False
                    self._newer_discard()
                if key in ("x", "v"):
                    self.by_hand = key                        # counted by hand already
                    if self.meld is not None and self.meld["last"]:
                        self.meld["counted"] = key
                if line.strip():
                    self._clear("typed")
                return line
            return self.poll()
        return poll

    def ask_with(self, ask: Callable[[str], str]) -> Callable[[str], str]:
        def a(q):
            if self.auto_line is not None and str(q).strip().endswith("Correct? y/n"):
                line, self.auto_line = self.auto_line, None
                self.say("%sy   (TM camera: %s)" % (q, line))
                self.log(dict(source="auto_center", event="auto_confirm", line=line))
                return "y"
            return ask(q)
        return a

    def hold(self) -> bool:
        """The robot's chow must wait (the claimed tile is covered, gone or not seen)."""
        return self.holding and self._chow() is not None

    # ---- one look ------------------------------------------------------------------------
    def first_baseline(self) -> None:
        """Before the first turn, as soon as the arm stands at the photo pose."""
        for k in range(FIRST_LOOKS):
            try:
                frame = self.camera.grab(self.arm)
                break
            except Exception as exc:            # one lost image must not end the start
                self._note("no image: %s" % exc)
                if k + 1 == FIRST_LOOKS:
                    raise
        self.n += 1
        self._baseline(frame)

    def poll(self) -> Optional[str]:
        self.auto_line = None
        g = self.game
        if g is None or g.phase not in WATCH or getattr(g, "start_flowers", False):
            self._clear("phase")
            self.acted, self.pending, self.prev = True, None, None
            self.holding, self.taken_prev, self.covered_prev = False, None, None
            return None
        if self.typed is not None and self.typed.queue:
            return None
        if self.typed_n is not None:          # typed by hand and used: the next image holds it
            self.stale = self.stale or self.typed_n < 0 or self._typed_count() != self.typed_n
            self.typed_n = None
        if self.sent is not None:
            self._check_sent()
        frame = self._grab()
        if frame is None:
            return None
        if self.stale or self.base is None:
            self._baseline(frame)
            return None
        if self._chow() is not None:
            line = self._watch_claim(frame)
            if line is not None or self.holding:
                return line
        else:
            self.holding, self.taken_prev, self.covered_prev = False, None, None
        return self._look(frame)

    def _check_sent(self) -> None:
        """The game refused the line of the camera (it would be a 5th copy, so one of the reads
        is wrong): ask once and read the tile again; refused again = ignored, the game goes on."""
        (line, n, base), self.sent = self.sent, None
        if n < 0 or self._typed_count() != n:
            self.refused_line = None
            return
        again, self.refused_line = line == self.refused_line, line
        self.log(dict(source="auto_center", event="line_refused", line=line, ignored=again))
        if not again:
            self.base = base
            self.placed.pop()
            self._ask(TILE_UNCLEAR, "tile_unclear", dict(reason="refused: %s" % line))

    def _typed_count(self) -> int:
        """Discards entered so far (in the queue or on the table)."""
        counts = getattr(self.typed, "counts", None)
        return -1 if counts is None else sum(counts.values()) + len(self.typed.queue)

    def _grab(self):
        try:
            frame = self.camera.grab(self.arm)
        except Exception as exc:                # not at the photo pose, no image
            self._note("no image: %s" % exc)
            self.pending = self.prev = self.refused = self.taken_prev = None
            self.holding = self._chow() is not None
            self.no_image += 1
            if self.signal is not None:
                self.signal.tick()
            elif self.no_image >= NO_IMAGE_LOOKS:
                self._ask(NO_IMAGE, "no_image", dict(reason=str(exc)))
            return None
        self.n += 1
        if self.no_image >= NO_IMAGE_LOOKS:
            self._clear("image again")
        self.no_image = 0
        return frame

    def _baseline(self, frame) -> None:
        first = self.base is None
        if not first:
            self._learn(self.detector.check(self.base, frame), frame)
            light = light_mask(frame) > 0
            self.placed = [t for t in self.placed if _share(light, t["quad"]) >= GONE_SHARE]
            self.gone = []
        self.base, self.stale, self.pending, self.acted = frame, False, None, False
        self.prev = self.refused = None
        if first:
            self.detector.set_first_baseline(frame)
        self.log(dict(source="auto_center", event="baseline", image=self._save(frame, "base"),
                      first=first, phase=getattr(self.game, "phase", None)))
        self.say("TM camera: baseline taken.")

    def _look(self, frame) -> Optional[str]:
        if self.meld is not None:
            self._look_for_meld(frame)
        info = self.detector.check(self.base, frame)
        if info.get("reason") == "multiple changes" and hasattr(self.detector, "play_area"):
            info = retry_edge(self.detector, self.base, frame, info)
            if "ignored_edge" in info:
                self.log(dict(source="auto_center", event="edge_retry",
                              edge=info["ignored_edge"], tile=tile_name(info["label"]),
                              seat=info["seat"], score=info["score"], margin=info["margin"],
                              image=self._save(frame, "edge")))
                if self.pending is None:
                    self.say("TM 相機：已排除畫面邊緣碎片，等下一張確認牌面和座位。")
        if self.acted:                          # first image after the robot's action
            self.acted = False
            self.log(dict(source="auto_center", event="after_action", reason=info.get("reason"),
                          image=self._save(frame, "after")))
            if info.get("reason") == "no new tile":
                self.base = frame               # fresh light; a discard would have been seen
        back = self._came_back(info)
        if back is not None:
            self.base, self.prev, self.pending, self.meld = frame, None, None, None
            self.log(dict(source="auto_center", event="tile_back", tile=tile_name(back["label"])))
            return None
        if info.get("reason") == "scene moved":
            done, line = self._tiles_left(frame)
            if done:
                return line
        else:
            self.prev = None
        if not info.get("accepted"):
            self.pending = None
            self._refused(info, frame)
            self._note(info.get("reason", "?") if info.get("seat_check") in (None, "ok")
                       else "%s (%s)" % (info.get("reason"), info.get("seat_check")), info, frame)
            return None
        self._clear("clear")
        self.last_reason = None
        tile, seat, centre = info["label"], info["seat"], info["center"]
        if (self.pending is None or self.pending[:2] != (tile, seat)
                or math.dist(self.pending[2], centre) > SAME_PX):
            self.pending = (tile, seat, centre)
            self._first = frame
            return None
        return self._report(info, self._first, frame)

    def _report(self, info: dict, first, frame) -> str:
        line = "%s %s" % (tile_name(info["label"]), LETTER[info["seat"]])
        paths = [self._save(first, "a"), self._save(frame, "b")]
        self.log(dict(source="auto_center", event="discard_seen", line=line,
                      score=info.get("score"), margin=info.get("margin"),
                      robot_xy=info.get("robot_xy"), images=paths))
        self.sent = (line, self._typed_count(), self.base)
        self._learn(info, frame)
        self.by_hand, self.auto_x, self.meld_counted = None, False, False
        self._newer_discard()
        self.base, self.pending, self.prev, self.auto_line = frame, None, None, line
        self.say("TM camera: %s" % line)
        return line

    # ---- the robot's chow: did another seat pong the tile? ----------------------------------
    def _chow(self) -> Optional[dict]:
        """The robot's waiting chow, else None."""
        p = getattr(self.game, "pending", None)
        if (p is None or getattr(self.game, "phase", None) != Phase.CLAIM_WINDOW
                or p["decision"].kind != "chow"):
            return None
        return p

    def _place(self, t: dict, frame) -> str:
        """"there" | "gone" | "covered": the place of the discard `t` in `frame`."""
        at = t["inside"]
        if _changed(frame[at], t["seen"]) <= SAME_SHARE:
            return "there"
        return "gone" if _changed(frame[at], t["before"]) <= SAME_SHARE else "covered"

    def _still(self, a, b) -> bool:
        """No motion between two images (walls and the robot's sector do not count)."""
        return self.detector.check(a, b).get("reason") == "no new tile"

    def _watch_claim(self, frame) -> Optional[str]:
        p = self._chow()
        t = next((t for t in reversed(self.placed) if t["label"] == p["tile"]
                  and t["seat"] == p["seat"]), None)
        if t is None:                           # typed by hand and not seen: only a typed x
            self.holding = False
            self._note("the claimed tile is not known to the camera")
            return None
        for again in (True, False):             # gone: the second image at once, not next step
            state = self._place(t, frame)
            self.log(dict(source="auto_center", event="claim_watch", state=state,
                          tile=tile_name(t["label"])))
            if state == "there":
                self.holding, self.taken_prev, self.covered_prev = False, None, None
                self._clear("claimed tile clear")
                return None
            self.holding = True
            if state == "gone":
                self.covered_prev = None
                if self.taken_prev is not None and self._still(self.taken_prev, frame):
                    return None if self._nudged(t, frame) else self._taken(t, frame)
                self.taken_prev = frame
            else:                               # a hand, or the tile was nudged
                before, self.covered_prev, self.taken_prev = self.covered_prev, frame, None
                if self.signal is not None:
                    self.signal.tick()
                if before is not None and self._still(before, frame) and not self._nudged(
                        t, frame) and self.signal is None:
                    self._ask(TILE_UNCLEAR, "tile_unclear", dict(
                        label=t["label"], reason="claimed tile not clear"))
                return None
            if not again:
                return None
            frame = self._grab()
            if frame is None:
                return None

    def _nudged(self, t: dict, frame) -> bool:
        """Two still images: does the claimed tile lie a bit beside its place, in the same zone
        (12/15: hands moved 2 of 9 discards a little)? Then it is remembered there."""
        base = self.base.copy()
        base[t["area"]] = t["under"]
        info = self.detector.check(base, frame)
        if not info.get("accepted") or (info["label"], info["seat"]) != (t["label"], t["seat"]):
            return False
        self.placed = [q for q in self.placed if q is not t]
        self.base = base
        self._learn(info, frame)
        self.base = frame
        self.holding, self.taken_prev, self.covered_prev = False, None, None
        self._clear("claimed tile clear")
        self.log(dict(source="auto_center", event="tile_moved", tile=tile_name(t["label"])))
        return True

    def _taken(self, t: dict, frame) -> str:
        paths = [self._save(self.taken_prev, "gone_a"), self._save(frame, "gone_b")]
        self._remove(t)
        self.holding, self.taken_prev, self.covered_prev = False, None, None
        self._clear("claimed tile taken")
        self.by_hand, self.auto_x = "x", True                     # x counts the 2 others
        self._expect_meld(t["label"])
        self.log(dict(source="auto_center", event="claimed_tile_taken", line="x",
                      tile=tile_name(t["label"]), images=paths))
        self.say("TM camera: %s 被拿走了（x），機器人不吃。" % tile_name(t["label"]))
        return "x"

    # ---- discards that leave the table ---------------------------------------------------
    @staticmethod
    def _is_discard(line: str) -> bool:
        """A typed tile + seat (not x, v, q, g or an empty line)."""
        key = line.strip().lower()
        return key not in ("", "x", "q", "g", "v") and not key.startswith("v ")

    def _learn(self, info: dict, frame) -> None:
        """Remember a discard on the table with the background under it (self.base)."""
        if info.get("quad") is None:
            return
        area, at = self._area(info["quad"]), _inside(self.base.shape, info["quad"])
        self.placed.append(dict(label=info["label"], seat=info.get("seat"),
                                center=info["center"], quad=info["quad"], area=area,
                                under=self.base[area].copy(), inside=at,
                                before=self.base[at].copy(), seen=frame[at].copy()))

    def _area(self, quad) -> "np.ndarray":
        mask = _inside(self.base.shape, quad).astype(np.uint8)
        return cv2.dilate(mask, np.ones((41, 41), np.uint8)) > 0

    def _remove(self, t: dict) -> None:
        base = self.base.copy()
        base[t["area"]] = t["under"]
        self.base = base
        # not list.remove(): the dicts hold arrays, == would compare them
        self.placed = [q for q in self.placed if q is not t]
        self.gone.append(dict(t, left_at=self.n))

    def _came_back(self, info: dict) -> Optional[dict]:
        if info.get("center") is None or info.get("label") is None:
            return None
        for t in [t for t in self.gone if self.n - t["left_at"] <= BACK_IMAGES]:
            if t["label"] == info["label"] and math.dist(t["center"], info["center"]) < BACK_PX:
                self.gone = [q for q in self.gone if q is not t]
                self.placed.append(t)
                return t
        return None

    def _lost_places(self, frame) -> List[Tuple["np.ndarray", "np.ndarray"]]:
        """(area, quad) of every other tile-sized light place of the baseline that is dark now."""
        base, now = light_mask(self.base), light_mask(frame)
        lost = ((base > 0) & (cv2.dilate(now, np.ones((5, 5), np.uint8)) == 0)
                & ~self.detector.ignore).astype(np.uint8) * 255
        lost[:120, :440] = 0                    # as vision/tm_discard.measure
        lost = cv2.morphologyEx(lost, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        cs = cv2.findContours(lost, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
        out = []
        for c in cs:
            if cv2.contourArea(c) > 200:
                one = np.zeros(lost.shape, np.uint8)
                cv2.drawContours(one, [c], -1, 1, -1)
                out.append((cv2.dilate(one, np.ones((41, 41), np.uint8)) > 0,
                            cv2.boxPoints(cv2.minAreaRect(c))))
        return out

    def _tiles_left(self, frame) -> Tuple[bool, Optional[str]]:
        """Light places became dark. Two still images -> the baseline forgets those tiles, and
        the same two images are looked at again. (handled, typed line or None)."""
        prev, self.prev = self.prev, frame
        if prev is None or not self._still(prev, frame):
            return False, None                    # not still yet (a hand in view)
        light, old = light_mask(frame) > 0, self.base
        left = [t for t in self.placed if _share(light, t["quad"]) < GONE_SHARE]
        for t in left:
            self._remove(t)
        names = [(t["label"], t["seat"]) for t in left]
        other = self._lost_places(frame)
        if other:
            base = self.base.copy()
            for area, quad in other:              # not seen as a discard before: read it there
                r = self.detector.reader.read_quad(old, quad)
                names.append((r.label if r.accepted else None, None))
                base[area] = frame[area]
            self.base = base
        self.prev = None
        self.log(dict(source="auto_center", event="tiles_left_the_table",
                      tiles=[tile_name(t["label"]) for t in left], others=len(other),
                      image=self._save(frame, "left")))
        if len(left) == 1:
            self._expect_meld(left[0]["label"])
        a, b = self.detector.check(self.base, prev), self.detector.check(self.base, frame)
        if b.get("reason") == "no new tile":
            self._clear("tile gone")
            return True, None
        if not (a.get("accepted") and b.get("accepted") and (a["label"], a["seat"]) == (
                b["label"], b["seat"]) and math.dist(a["center"], b["center"]) <= SAME_PX):
            return False, None                    # the next images decide (or the clap)
        if any(lab == b["label"] and seat in (None, b["seat"]) for lab, seat in names):
            self._learn(b, frame)
            self.base = frame
            self._clear("tile moved")
            self.log(dict(source="auto_center", event="tile_moved", tile=tile_name(b["label"])))
            return True, None
        self._clear("clear")
        return True, self._report(b, prev, frame)

    def _newer_discard(self) -> None:
        """A new discard: an x / v typed from now on is about this one, not about the meld."""
        self.n_melds = len(getattr(self.game, "melds", ()))
        if self.meld is not None:
            self.meld["last"] = False

    def _expect_meld(self, tile: int) -> None:
        """The discard `tile` left the table: look for its meld at a wall from now on."""
        if not self.meld_zones:
            return
        self.meld = None
        if len(getattr(self.game, "melds", ())) > self.n_melds:
            return                                # the robot took it: its meld is beyond tile 17
        self.meld = dict(tile=tile, base=self.base, until=self.n + MELD_IMAGES, seen=None,
                         counted=self.by_hand, last=True)

    def _look_for_meld(self, frame) -> None:
        m = self.meld
        tiles, info = read_meld(m["base"], frame, self.detector, m["tile"])
        if tiles is not None and tiles == m["seen"]:
            counted, added = m["counted"], []
            names = [tile_name(t) for t in tiles]
            if counted is None:                   # add_visible: never more than 4 copies
                added = self.game.add_visible(tiles, "meld zone (TM camera)")
                self.meld_counted = m["last"]
            # x means a pong: with another meld the +2 copies were wrong; logged, not guessed
            odd = counted == "x" and set(tiles) != {m["tile"]}
            self.log(dict(source="auto_center", event="meld_seen", taken=tile_name(m["tile"]),
                          seat=info["seat"], read=names, counted=counted,
                          tiles=[tile_name(t) for t in added], not_a_pong=odd,
                          scores=info["scores"], image=self._save(frame, "meld")))
            self.say("TM camera: 別家亮出 %s %s%s" % (
                tile_name(m["tile"]), " ".join(names), "" if counted is None else
                "（已經用 %s 算過，不再加）" % counted))
            self.meld = None
        elif self.n >= m["until"]:
            self.log(dict(source="auto_center", event="meld_not_read", taken=tile_name(m["tile"]),
                          counted=m["counted"], reason=info["reason"],
                          image=self._save(frame, "meld")))
            self.meld = None
        else:
            m["seen"] = tiles

    # ---- a change that cannot be used: clap, look again by itself ---------------------------
    def _refused(self, info: dict, frame) -> None:
        if info.get("reason") == "no new tile":
            self.refused = None
            self._clear("tile gone")
            return
        before, self.refused = self.refused, (info, frame)
        if self.signal is not None:               # a hand in view: keep asking
            self.signal.tick()
            return
        if before is None:
            return
        seat = info.get("seat_check") not in (None, "ok")
        same = (seat and before[0].get("label") == info["label"]
                and math.dist(before[0]["center"], info["center"]) <= SAME_PX)
        if same or self._still(before[1], frame):
            self._ask(SEAT_UNCLEAR if seat else TILE_UNCLEAR,
                      "seat_unclear" if seat else "tile_unclear", info)

    def _ask(self, message: str, event: str, info: dict) -> None:
        label = info.get("label")
        self.log(dict(source="auto_center", event=event, message=message,
                      tile=None if label is None else tile_name(label),
                      why=info.get("seat_check") if event == "seat_unclear" else
                      info.get("reason"), robot_xy=info.get("robot_xy")))
        self.signal = attention.watch(message + "（程式會自己再看）", [], "center", self.say)

    def _clear(self, why: str) -> None:
        self.refused = None
        if self.signal is not None:
            self.signal.close()
            self.signal = None
            self.log(dict(source="auto_center", event="question_closed", why=why))

    def _note(self, reason: str, info: Optional[dict] = None, frame=None) -> None:
        if reason == self.last_reason:
            return
        self.last_reason = reason
        if reason == "multiple changes":
            self.say("TM 相機：同時看到 %d 處變化，未接受新牌。請勿再出牌，先確認舊牌及牌牆位置。" % (info or {}).get("regions", 0))
        elif reason == "scene moved":
            self.say("TM 相機：桌面有移動，等待畫面穩定。")
        elif reason == "shape or size":
            self.say("TM 相機：輪廓不像完整單張牌，請確認牌面沒有被遮住。")
        entry = dict(source="auto_center", event="check", reason=reason)
        if info:
            entry.update({k: info.get(k) for k in ("lost_px", "regions", "label", "score",
                                                     "margin", "robot_xy") if k in info})
            entry["label"] = None if info.get("label") is None else tile_name(info["label"])
        if frame is not None:
            entry["image"] = self._save(frame, "check")
        self.log(entry)

    def _save(self, img, tag: str) -> str:
        path = os.path.join(self.folder, "auto_%s_%03d_%s.jpg" % (time.strftime("%H%M%S"),
                                                                   self.n, tag))
        cv2.imwrite(path, img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        return path
