"""Main loop: perceive -> decide -> act, one step at a time.

One `step()`:
  1. arm to the photo pose (if it is not there);
  2. perception: a snapshot confirmed by two agreeing images (vision/perception.py);
     none -> status CHECK with the reason, nothing moves, the next step tries again;
  3. game (mahjong/game.py): count rule on the hand row (16 - 3m wait, 17 - 3m own
     turn, anything else CHECK), self-drawn win check, discard choice; after a
     discard the next confirmed snapshot must show the position empty;
  4. act: a discard is a pick-and-tilt to the first free release spot (or a push in
     robot.discard_mode "push"). If the action stops before moving (CheckNeeded: no
     free spot, tile too far off its box), the step shows CHECK and the SAME discard
     is tried again on the next step with fresh images (the game already counts the
     tile as discarded). Reveal / nod / pong / chow need the push values (Target);
     without them they are shown on the screen only.
  5. a doubtful read at one box (low template margin or a 5th copy) on `ask_after` steps in a row
     -> one question to the teammate (app/questions.py); the answer is logged as an
     override and used for that box on the next step; Enter alone = look again; q = quit.
     Also (12/08): `ask_after` CHECK steps in a row of one of two kinds
     -> one question: "no two consecutive images agree" -> "Webcam sees movement at boxes
     A-B ... press Enter to look again"; "the discarded box still reads as standing" ->
     "Box N should be empty now. Is it empty? y / n" (y: the discard counts as confirmed;
     n: CHECK as before). Question and answer are logged (source teammate).
  7. 12/15: no CHECK of the same kind repeats more than `ask_after` times without a
     question. The positions of a chow / pong push never count again (game.closed,
     12/16: the flat tiles stay in their slots until the robot has discarded), without a
     question. Fallback (12/15): a repeated CHECK whose only difference is extra tiles
     in OTHER empty positions asks "14 倒下了嗎？y/n"; y = they count as empty from now on.
     Any other repeated CHECK asks the teammate to fix what it says and press Enter (q = stop).
`completed` is True after a step whose snapshot was accepted without any CHECK; app.main
--steps counts only those, so a CHECK always looks again (12/07 run 1 stopped at a CHECK).
  6. Target without a center camera (game.center_input "typed", 12/05): typed
     discards of the other seats ("5p L", y/n confirm, x / g / q; app/center_input.py) are
     read at the start of a step without waiting, and one queued entry per step goes into
     the center zones while the robot waits for others (phases waiting / claim window).
     During the flower phase at the start typed lines are only kept and logged (no y/n
     question, no clap; 12/11) and handled right after it; q and g work at once.
Every observation, game event, answer and action goes to the log (one JSON line each).
A CHECK step (no snapshot, or the discard refused before moving) also saves its webcam
images next to the log (webcam/check_<log>_<step>_<k>.jpg; 12/08: run 1 of
12/07 had no image), for at most `check_images_max` CHECK steps per run (ui.check_images_max).
SafetyError, ArmTimeout and driver errors are not caught here: the program stops.
"""
from __future__ import annotations

import json
import os
import time
from typing import Callable, Dict, List, Optional

from app import attention
from common import session_layout as sl
from mahjong.game import N_POSITIONS, Command, GameState, Phase
from mahjong.tiles import tile_name, tile_name_zh
from robot.actions import Actions, CheckNeeded
from vision.perception import row_filter

from .center_input import HINT, PROMPT, TypedCenter, handle_line, parse_entry, seat_text
from .questions import ask_empty, ask_moving, ask_tile


def tile_name_or_none(t):
    return None if t is None else tile_name(t)


class GameLog:
    """JSON lines in data/lab_MMDD/game_HHMMSS.jsonl (a new file, never overwritten)."""

    def __init__(self, folder: Optional[str] = None, prefix: str = "game", echo: bool = False):
        folder = folder or sl.data_dir()
        os.makedirs(folder, exist_ok=True)
        base = os.path.join(folder, "%s_%s" % (prefix, time.strftime("%H%M%S")))
        path, k = base + ".jsonl", 1
        while os.path.exists(path):
            k += 1
            path = "%s_%d.jsonl" % (base, k)
        self.path = path
        self.t0 = time.time()
        self.echo = echo
        with open(self.path, "x", encoding="utf-8"):
            pass

    def write(self, entry: dict) -> None:
        e = dict(t=round(time.time() - self.t0, 3), **entry)
        with open(self.path, "a", encoding="utf-8") as fp:
            fp.write(json.dumps(e, ensure_ascii=False, default=str) + "\n")
        if self.echo:
            print("[log] %s" % json.dumps(e, ensure_ascii=False, default=str)[:200])


MELD_AREAS = ("touching", "gap")


class MainLoop:
    def __init__(self, game: GameState, perception, actions: Actions, log: GameLog,
                 clock: Callable[[], float] = time.time,
                 ask: Optional[Callable[[str], str]] = None,
                 say: Callable[[str], None] = print, ask_after: int = 3,
                 typed: Optional[TypedCenter] = None,
                 poll: Optional[Callable[[], Optional[str]]] = None,
                 check_images_max: int = 0,
                 relocate: Optional[Callable[[List[int], List[int]], str]] = None,
                 neighbour_check: Optional[dict] = None,
                 refind: Optional[Callable[[object], dict]] = None,
                 meld_area: str = "touching",
                 tai: Optional[Callable[[dict], object]] = None, save_frames: bool = False,
                 claim_hold: Optional[Callable[[], bool]] = None):
        """`ask`: reads the teammate's answer (input); None = never ask (old behaviour).
        `ask_after`: steps in a row with a doubtful read at the same box before asking.
        `typed`: the typed center reader (game.center_input "typed"), with `poll` = one typed
        line or None without waiting (app/center_input.stdin_poll)."""
        self.game, self.perception, self.actions, self.log = game, perception, actions, log
        # 12/16: True while the TM camera does not see the claimed discard clearly on its
        # place (app/auto_center.py): the claim waits past its window
        self.claim_hold = claim_hold
        self.save_frames = save_frames    # real runs: the webcam image before every action
        # camera mode: relocate(expected standing positions, positions to ignore)
        # re-finds the row with the
        # TM camera and gives the actions the new positions before every arm action; it
        # raises app.row_camera.CameraStop (a RuntimeError: the game stops) if it cannot
        self.relocate = relocate
        # after-pick neighbour check: dict(points=webcam points px, min_ncc, search_px) or None
        self.neighbour_check = neighbour_check
        # 12/09: refind(webcam image) -> dict(ok, why | points_px, ...) re-runs the
        # webcam auto-find when the row becomes full (app/main.webcam_refinder); no clicks
        self.refind = refind
        self.row_full = False
        self.pushed_key: Optional[tuple] = None       # last pattern searched for a push
        # flat tiles of the meld area touch tile 17 ("touching") or lie 3 cm off ("gap")
        if meld_area not in MELD_AREAS:
            raise ValueError("layout.meld_area must be one of %s" % (MELD_AREAS,))
        self.meld_area = meld_area
        self.tai = tai                  # win dict -> mahjong.scoring.Score (extra goal)
        self.after_pick: Optional[dict] = None
        self.clock = clock
        self.ask, self.say, self.ask_after = ask, say, ask_after
        if ask_after < 1:
            raise ValueError("ui.ask_after_checks must be >= 1")
        self.answered: Dict[int, int] = {}            # teammate's answers, used once
        self.doubt_pos: Optional[int] = None
        self.doubt_count = 0
        self.quit = False
        self.retry: Optional[Command] = None          # discard stopped before moving
        self.status = game.status
        self.actions_done: List[dict] = []
        self.typed, self.poll = typed, poll
        self.held: List[str] = []             # typed lines kept during the start flower phase
        if check_images_max < 0:
            raise ValueError("ui.check_images_max must be >= 0")
        self.check_images_max = check_images_max
        self.check_steps_saved = 0
        self.n_step = 0
        self.completed = False
        self.check_key: Optional[tuple] = None        # kind of the CHECKs in a row
        self.check_count = 0
        self.frames: List = []
        self.forced_flat: set = set()                 # teammate: these tiles lie flat
        self.fix_what = ""
        self.flat_what: List[int] = []
        hand = getattr(perception, "hand", None)      # live_view draws the reader's faces
        if hasattr(hand, "face_quads"):
            attention.set_faces(hand.face_quads())
        if typed is not None and (poll is None or ask is None):
            raise ValueError("typed center input needs poll (typed lines) and ask (y/n)")

    def save_check_images(self) -> List[str]:
        """Webcam images of this CHECK step as JPEG next to the log (never overwritten)."""
        if self.check_steps_saved >= self.check_images_max or not self.frames:
            return []
        import cv2
        folder = os.path.join(os.path.dirname(self.log.path), "webcam")
        os.makedirs(folder, exist_ok=True)
        stem = os.path.splitext(os.path.basename(self.log.path))[0]
        out = []
        for k, img in enumerate(self.frames, 1):
            if img is None:
                continue
            path = os.path.join(folder, "check_%s_%d_%d.jpg" % (stem, self.n_step, k))
            if os.path.exists(path) or not cv2.imwrite(path, img, [cv2.IMWRITE_JPEG_QUALITY, 90]):
                continue
            out.append(path)
        self.check_steps_saved += 1
        return out

    def _save_frame(self, kind: str) -> Optional[str]:
        """The webcam image an action was decided on (real runs): shows the flat chow / pong
        tiles beside tile 17 (12/11). Never stops the game."""
        img = self._last_frame()
        if not self.save_frames or img is None:
            return None
        import cv2
        folder = os.path.join(os.path.dirname(self.log.path), "webcam")
        stem = os.path.splitext(os.path.basename(self.log.path))[0]
        path = os.path.join(folder, "%s_step%03d_%s.jpg" % (stem, self.n_step, kind))
        try:
            os.makedirs(folder, exist_ok=True)
            if os.path.exists(path):
                return None
            return path if cv2.imwrite(path, img, [cv2.IMWRITE_JPEG_QUALITY, 90]) else None
        except Exception as exc:
            self.log.write(dict(source="loop", event="frame_not_saved", error=repr(exc)))
            return None

    def known(self) -> List[int]:
        """Copies the robot already knows of: its concealed hand + visible tiles."""
        return [c + v for c, v in zip(self.game.concealed(), self.game.visible)]

    def ensure_photo(self) -> None:
        if self.actions.arm.pose is None or list(self.actions.arm.pose) != list(
                self.actions.photo_pose):
            self.actions.go_photo()

    def _drain_events(self) -> None:
        for e in self.game.events:
            self.log.write(dict(source="game", **e))
        self.game.events.clear()

    def step(self) -> str:
        if self.game.phase == Phase.GAME_OVER:
            return self.status
        if self.typed is not None:
            self._typed_input()
            if self.quit:
                return self.status
            self._apply_typed()
        self.completed = False
        self.ensure_photo()
        self.n_step += 1
        conf = self.perception.confirmed(self.game.read_positions(), self.known(),
                                         log=lambda e: self.log.write(dict(source="vision", **e)),
                                         answered=dict(self.answered) or None,
                                         ignored=sorted(self.game.closed),
                                         occupied=self.game.occupied())
        self.frames = list(getattr(conf, "frames", []) or [])
        if conf.obs is None:
            self.status = "CHECK: " + "; ".join(conf.problems)
            self.log.write(dict(source="loop", event="no_snapshot", problems=conf.problems,
                                images=conf.images, saved=self.save_check_images()))
            if getattr(conf, "kind", "") == "moving":
                self._count_check(("moving",), conf.moving)
            elif conf.doubts and len(conf.doubts) == len(conf.problems):
                self._count_check(None)
                self._maybe_ask(conf)
            else:
                self._count_fix("vision", "; ".join(conf.problems))
            return self.status
        self.doubt_pos, self.doubt_count = None, 0
        obs = conf.obs
        if self.after_pick is not None and self._neighbours_moved():
            return self.status
        self.log.write(dict(source="loop", event="snapshot", images=conf.images,
                            phase=self.game.phase, **obs.summary()))
        full = sorted(obs.standing) == list(range(1, N_POSITIONS + 1))
        if full and not self.row_full and self.refind is not None and self.frames:
            self._refind_webcam()
        self.row_full = full
        if self.retry is not None:
            again = self._retry_positions(obs)
            if again:
                tiles = dict(zip(self.retry.positions, self.retry.tiles))
                self.retry.positions, self.retry.tiles = again, [tiles[p] for p in again]
                self.retry.offsets = {p: obs.offsets.get(p, 0.0) for p in again}
                if self._execute(self.retry, obs):
                    self.completed = True
                return self.status
            self.retry = None                           # the teammate took the tile away
        self.answered = {}                              # an answer is used for one snapshot
        snap = obs.snapshot()
        snap = self._apply_flat(snap)
        self.game.claim_hold = bool(self.claim_hold is not None and self.claim_hold())
        cmds = self.game.update(snap, self.clock())
        self._drain_events()
        self.status = self.game.status
        info = self.game.check_info
        if info is not None and self._row_pushed(obs):
            return self.status
        if info is not None:
            self.log.write(dict(source="loop", event="game_check", kind=info.get("kind"),
                                saved=self.save_check_images()))
            if info.get("kind") == "not_empty":
                self._count_check(("not_empty", info["position"]))
            elif self._flat_candidates(info):
                self.flat_what = sorted(info["extra"])
                self._count_check(("flat",))
            else:
                self._count_fix("game", self.game.status)
            return self.status
        self._count_check(None)
        ok = True
        for cmd in cmds:
            ok = self._execute(cmd, obs) and ok
        self.completed = ok
        if self.game.win is not None and self.tai is not None:
            self._show_tai()
        return self.status

    def _retry_positions(self, obs) -> List[int]:
        """Positions of the refused command that still wait for it. A flower: only while the
        flower itself stands there, and not when a replacement already stands in another of
        its slots (then the game shows CHECK)."""
        cmd = self.retry
        if self.game.phase not in (Phase.DISCARDED, Phase.FLOWER):
            return []
        out = [p for p in cmd.positions if p in obs.standing]
        if cmd.kind == "flower":
            tiles = dict(zip(cmd.positions, cmd.tiles))
            if any(obs.reads.get(p) != tiles[p] for p in out):
                return []
        return out

    # ---- the robot won: its tai (extra goal) --------------------------------------------
    def _show_tai(self) -> None:
        try:
            s = self.tai(self.game.win)
        except Exception as exc:                # display only: never spoils the win
            self.log.write(dict(source="loop", event="tai_failed", error=repr(exc)))
            return
        self.log.write(dict(source="loop", event="tai", **s.as_dict()))
        self.say("\n".join(["", "=" * 40, "  機器人胡牌", "=" * 40]
                           + ["  " + ln for ln in s.lines_zh()] + ["=" * 40]))
        attention.win(dict(total=s.total, items=[[i.en, i.tai] for i in s.items]))

    # ---- the whole row was pushed along its line (12/16) ------------------------------------
    def _row_pushed(self, obs) -> bool:
        """The webcam boxes do not fit the game: do they fit when ALL of them are moved the same
        way along the row (one answer only)? Then the boxes move there, no question. The TM
        camera finds the slots again by itself before the next arm action and checks that the
        arm may go there (app/row_camera._anchor)."""
        key = (tuple(sorted(obs.standing)), tuple(self.game.occupied()))
        hand, img = getattr(self.perception, "hand", None), self._last_frame()
        if (self.relocate is None or img is None or key == self.pushed_key
                or not hasattr(hand, "find_shift")):
            return False
        self.pushed_key = key                     # one search per pattern (~1-2 s)
        want, closed = sorted(self.game.occupied()), sorted(self.game.closed)

        def matches(row):
            return sorted(row_filter(row, closed, want, hand.new_min_rim)[0].standing) == want
        try:
            shift = hand.find_shift(img, matches)
        except Exception as exc:                  # only a help: never stops the game
            self.log.write(dict(source="vision", event="row_shift_failed", error=repr(exc)))
            return False
        if shift is None or abs(shift) < 0.3:
            return False
        new = hand.shifted(shift)
        self.perception.hand = new
        pts = [[round(float(u), 1), round(float(v), 1)] for u, v in new.pts]
        if self.neighbour_check is not None:
            self.neighbour_check = dict(self.neighbour_check, points=pts)
        attention.set_faces(new.face_quads())
        self.log.write(dict(source="vision", event="webcam_row_shift", tiles=round(shift, 2),
                            standing_before=sorted(obs.standing), expected=want, points_px=pts))
        self.status = ("The whole row was moved about %.1f tile widths toward tile %d: webcam "
                       "boxes moved too. Looking again." % (abs(shift), 17 if shift > 0 else 1))
        self.say("整排牌被推動了大約 %.1f 張牌寬，webcam 的格子跟著移，程式繼續。" % abs(shift))
        return True

    # ---- row full again: webcam faces found again (12/09) ----------------------------------
    def _refind_webcam(self) -> None:
        """New webcam points from the last image of this snapshot; on failure the old points
        stay (logged). The next snapshot and the after-pick neighbour check use them."""
        info = self.refind(self.frames[-1])
        if not info.get("ok"):
            self.log.write(dict(source="vision", event="webcam_refind_failed",
                                why=info.get("why"), kept="old points",
                                max_shift_px=info.get("max_shift_px")))
            return
        if self.neighbour_check is not None:
            self.neighbour_check = dict(self.neighbour_check, points=info["points_px"])
        hand = getattr(self.perception, "hand", None)
        if hasattr(hand, "face_quads"):
            attention.set_faces(hand.face_quads())    # live_view: the new faces
        self.log.write(dict(source="vision", event="webcam_refind",
                            **{k: v for k, v in info.items() if k != "ok"}))

    # ---- after a pick: did a neighbour move? ----------------------------------------------
    def _neighbours_moved(self) -> bool:
        from vision.neighbour_check import moved_neighbours, neighbour_scores
        ap, self.after_pick = self.after_pick, None
        nc = self.neighbour_check
        if not self.frames:
            return False
        after = self.frames[-1]
        moved = moved_neighbours(ap["before"], after, nc["points"], ap["pos"], ap["standing"],
                                 nc["min_ncc"], nc["search_px"])
        scores = neighbour_scores(ap["before"], after, nc["points"],
                                  [k for k in (ap["pos"] - 1, ap["pos"] + 1)
                                   if k in ap["standing"]], nc["search_px"])
        self.log.write(dict(source="vision", event="neighbour_check", picked=ap["pos"],
                            scores=scores, moved=moved, min_ncc=nc["min_ncc"]))
        if not moved:
            return False
        self.frames = [ap["before"], after]
        saved = self.save_check_images()
        self.status = ("CHECK (nothing moved): box %s next to the picked box %d looks moved "
                       "in the webcam (face score %s, min %.2f)"
                       % (", ".join(map(str, moved)), ap["pos"],
                          ", ".join("%d: %.2f" % (k, scores[k]) for k in moved), nc["min_ncc"]))
        self.log.write(dict(source="loop", event="neighbour_moved", picked=ap["pos"],
                            moved=moved, saved=saved))
        self.say(self.status)
        self.say("Images saved: %s. If neighbours move again, redo the accuracy test "
                 "(python3 tools/row_cam.py accuracy)." % (", ".join(saved) or "none"))
        if self.ask is not None:
            with attention.about(moved, "neighbour_moved", self._view(moved, after)):
                ans = self.ask("Stand box %s straight and touching again, then press Enter "
                               "(q = stop): " % ", ".join(map(str, moved))).strip().lower()
            self.log.write(dict(source="teammate", event="question_neighbour_moved",
                                moved=moved, answer=ans or "enter"))
            if ans == "q":
                self.quit = True
                self.status = "Stopped with q. Nothing else is sent to the arm."
        return True

    # ---- what live_view shows for a question (12/09 18:46) ----------------------------------
    def _last_frame(self):
        return self.frames[-1] if self.frames else None

    def _view(self, boxes, img) -> Optional[dict]:
        """The reader's current face quads and the exact crops it matched in `img` (the image
        the question is about); None when the reader cannot give them (live_view then draws
        the session-file points and says so)."""
        hand = getattr(self.perception, "hand", None)
        if not hasattr(hand, "asked_view"):
            return None
        try:
            return hand.asked_view(img, list(boxes))
        except Exception as exc:                      # never let the viewer stop the game
            self.log.write(dict(source="loop", event="asked_view_failed", error=repr(exc)))
            return None

    # ---- extra tiles in empty positions that were not pushed (12/15 fallback) ----------------
    def _flat_candidates(self, info: dict) -> bool:
        """The only difference is extra tiles at empty positions (pushed ones never get here:
        game.closed). Not for the suggested draw position: an answer y would hide the draw."""
        extra = info.get("extra") or []
        return (info.get("missing") == [] and bool(extra)
                and self.game.draw_position not in extra)

    def _apply_flat(self, snap):
        """Positions the teammate said lie flat are not standing until the robot's next draw
        goes into one of them (12/15: not ended when one look agrees; the flat tiles
        flicker between looks)."""
        if not self.forced_flat:
            return snap
        g = self.game.draw_position
        if g in self.forced_flat:
            self.log.write(dict(source="loop", event="flat_override_end",
                                positions=sorted(self.forced_flat), why="draw position"))
            self.forced_flat = set()
            return snap
        if not (self.forced_flat & set(snap.standing)):
            return snap
        import copy
        snap = copy.copy(snap)
        snap.standing = [p for p in snap.standing if p not in self.forced_flat]
        self.log.write(dict(source="loop", event="flat_override",
                            positions=sorted(self.forced_flat)))
        return snap

    def _ask_flat(self, positions: List[int]) -> None:
        txt = "、".join(map(str, positions))
        if self.ask is None:
            self._count_fix("game", self.game.status)
            return
        self._count_check(None)
        while True:
            with attention.about(positions, "pushed_flat", self._view(positions,
                                                                     self._last_frame())):
                ans = self.ask("第 %s 格應該是空的，webcam 卻看到牌。%s 是倒下的牌嗎？y/n (q = stop): "
                               % (txt, txt)).strip().lower()
            if ans in ("y", "n", "q", ""):
                break
        self.log.write(dict(source="teammate", event="question_pushed_flat",
                            positions=positions, answer=ans))
        if ans == "q":
            self.quit = True
            self.status = "Stopped with q. Nothing else is sent to the arm."
        elif ans == "y":
            self.forced_flat |= set(positions)
            self.status = "第 %s 格算空的（隊友確認）。Looking again." % txt
        elif ans == "":
            self.status = "再看一次第 %s 格。" % txt
        else:
            self.status = ("第 %s 格還有直立的牌：請拿走，手離開後程式會再看一次。" % txt)

    def _ask_fix(self, what: str) -> None:
        """The same CHECK `ask_after` times in a row: the teammate fixes it, Enter = look again."""
        with attention.about([], "fix", None):
            ans = self.ask("同一個 CHECK 出現 %d 次：%s\n請照訊息處理好，手離開後按 Enter 再看一次 "
                           "(q = stop): " % (self.ask_after, what)).strip().lower()
        self.log.write(dict(source="teammate", event="question_fix", check=what,
                            answer=ans or "enter"))
        if ans == "q":
            self.quit = True
            self.status = "Stopped with q. Nothing else is sent to the arm."
        else:
            self.status = "Looking again (the teammate fixed: %s)." % what[:80]

    # ---- CHECK questions (12/08) -------------------------------------------------------
    def _count_fix(self, kind: str, what: str) -> None:
        """A CHECK the teammate must fix by hand (vision problem, wrong count, refused action):
        the same kind `ask_after` times in a row -> one question (12/15; game_203228
        repeated one CHECK 30 times without asking). The text may change between looks."""
        self.fix_what = what
        self._count_check(("fix", kind))

    def _count_check(self, key: Optional[tuple], positions: Optional[List[int]] = None) -> None:
        """Count CHECK steps of one kind in a row; ask once after ask_after of them."""
        if key is None:
            self.check_key, self.check_count = None, 0
            return
        self.check_count = self.check_count + 1 if key == self.check_key else 1
        self.check_key = key
        if self.ask is None:
            return
        if self.check_count < self.ask_after:
            self.status += " | look %d of %d, then a question" % (self.check_count,
                                                                 self.ask_after)
            return
        self.check_key, self.check_count = None, 0
        if key[0] == "fix":
            self._ask_fix(self.fix_what)
            return
        if key[0] == "flat":
            self._ask_flat(self.flat_what)
            return
        if key[0] == "moving":
            with attention.about(positions or [], "moving",
                                 self._view(positions or [], self._last_frame())):
                ans = ask_moving(self.ask, self.say, positions or [])
            self.log.write(dict(source="teammate", event="question_moving",
                                positions=positions or [], answer=ans.kind,
                                exchanges=ans.exchanges))
            if ans.kind == "quit":
                self.quit = True
                self.status = "Stopped with q. Nothing else is sent to the arm."
            else:
                self.status = "Looking again (the teammate cleared the row)."
            return
        pos = key[1]
        with attention.about([pos], "box_empty", self._view([pos], self._last_frame())):
            ans = ask_empty(self.ask, self.say, pos)
        self.log.write(dict(source="teammate", event="question_box_empty", pos=pos,
                            answer=ans.kind, exchanges=ans.exchanges))
        if ans.kind == "quit":
            self.quit = True
            self.status = "Stopped with q. Nothing else is sent to the arm."
        elif ans.kind == "empty":
            self.game.teammate_confirms_empty(pos)
            self._drain_events()
            self.retry = None
            self.status = self.game.status
            self.say("Box %d counts as empty. Please take away anything behind box %d: the "
                     "next tile the webcam sees there counts as the robot's draw." % (pos, pos))
        elif ans.kind == "look_again":
            self.status = "Looking again at box %d." % pos
        else:
            self.status = ("Box %d: a tile is still there (teammate). Put it in the robot's "
                           "zone; looking again." % pos)

    # ---- typed center discards (game.center_input "typed") -------------------------
    def prompt_lines(self) -> List[str]:
        """The hint and the prompt to print after each step (typed center input only)."""
        if self.typed is None or self.quit or self.game.phase == Phase.GAME_OVER:
            return []
        return [HINT, PROMPT]

    def _typed_input(self) -> None:
        for _ in range(20):                       # every line typed since the last step
            hold = self.game.start_flowers
            line = self.held.pop(0) if self.held and not hold else self.poll()
            if line is None:
                return
            if (hold and line.strip().lower() not in ("", "q", "g")
                    and line.split()[0].lower() != "v"):
                self._hold(line.strip())
                continue
            res = handle_line(line, self.typed, self.ask, self.say, self.known())
            if res.kind == "empty":
                continue
            self.log.write(dict(source="teammate", event="typed_discard", result=res.kind,
                                tile=tile_name_or_none(res.tile), seat=res.seat,
                                why=res.why, exchanges=res.exchanges))
            if res.kind == "queued":
                self.say("%s from %s (%s): will be used when the robot is waiting."
                         % (tile_name(res.tile), seat_text(res.seat), tile_name_zh(res.tile)))
            elif res.kind == "taken":
                self.say("The last discard from %s was taken by a person." % seat_text(res.seat))
            elif res.kind == "seen":
                added = self.game.add_visible(res.tiles, "typed v")
                self._drain_events()
                self.say("已記下別家亮出來的牌：%s" % " ".join(tile_name(t) for t in added))
            elif res.kind == "game_over":
                self.quit = True
                self.status = "Game over (a person won), typed g. Nothing else is sent to the arm."
                return
            elif res.kind == "quit":
                self.quit = True
                self.status = "Stopped with q. Nothing else is sent to the arm."
                return

    def _hold(self, line: str) -> None:
        """Keep a typed line until the flower phase ends (a code that cannot be right is
        refused at once)."""
        tile, seat, why = parse_entry(line)
        if tile is None and line.lower() != "x":
            self.say(why)
        else:
            self.held.append(line)
            why = ""
            self.say("Kept: %s. It is used when the flowers are replaced." % line)
        self.log.write(dict(source="teammate", event="typed_kept", line=line,
                            result="refused" if why else "kept", why=why,
                            tile=tile_name_or_none(tile), seat=seat))

    def _apply_typed(self) -> None:
        t = self.typed
        if (not t.queue or self.game.phase not in (Phase.WAITING, Phase.CLAIM_WINDOW)
                or not t.settled(self.perception.zone_state)):
            return
        entry = t.queue.pop(0)
        t.apply(entry)
        if entry[0] == "take" and entry[1] in t.newest:
            # 12/16: a pong shows 2 more copies of the taken tile
            self.game.add_visible([t.newest[entry[1]]] * 2, "typed x (pong by another seat)")
            self._drain_events()
        self.log.write(dict(source="loop", event="typed_applied", kind=entry[0], seat=entry[1],
                            tile=tile_name_or_none(entry[2]) if entry[0] == "add" else None,
                            counts=dict(t.counts)))

    def _maybe_ask(self, conf) -> None:
        """A doubtful read at one box (low template margin or a 5th copy) on ask_after steps in a
        row -> one question."""
        d = conf.doubts
        if self.ask is None or not d or len(d) != len(conf.problems):
            self.doubt_pos, self.doubt_count = None, 0
            return
        pos = min(x["pos"] for x in d)          # several flower replacements: one box at a time
        self.doubt_count = self.doubt_count + 1 if pos == self.doubt_pos else 1
        self.doubt_pos = pos
        if self.doubt_count < self.ask_after:
            self.status += " | look %d of %d, then a question" % (self.doubt_count,
                                                                 self.ask_after)
            return
        x = [y for y in d if y["pos"] == pos][-1]
        self.doubt_pos, self.doubt_count = None, 0
        with attention.about([pos], "tile", self._view([pos], getattr(conf, "doubt_image", None))):
            ans = ask_tile(self.ask, self.say, pos, x["label"], x["runner_up"], self.known(),
                           x["kind"], flowers=self.game.flowers_on)
        entry = dict(source="teammate", event="override_read", pos=pos, check=x["kind"],
                     read=tile_name_or_none(x["label"]),
                     runner_up=tile_name_or_none(x["runner_up"]), answer=ans.kind,
                     tile=tile_name_or_none(ans.tile), typed=ans.typed,
                     exchanges=ans.exchanges)
        self.log.write(entry)
        if ans.kind == "tile":
            self.answered[pos] = ans.tile
            self.status = ("Box %d = %s (%s), given by the teammate. Looking again."
                           % (pos, tile_name(ans.tile), tile_name_zh(ans.tile)))
        elif ans.kind == "quit":
            self.quit = True
            self.status = "Stopped with q. Nothing else is sent to the arm."
        else:
            self.status = "Looking again at box %d." % pos

    def _execute(self, cmd: Command, obs) -> bool:
        entry = dict(source="loop", event="action", kind=cmd.kind, positions=cmd.positions,
                     command=str(cmd))
        saved = self._save_frame(cmd.kind)
        if saved:
            entry["webcam_image"] = saved
        # a nod does not go near the tiles: no TM-camera look for it
        if self.relocate is not None and cmd.kind != "nod" and (
                cmd.kind == "discard" or self.actions.need_push):
            # the game state drops a discarded tile before the arm moves; physically it (and
            # every tile to push) still stands in its slot
            standing = sorted(set(self.game.occupied()) | set(cmd.positions or []))
            # chow / pong positions: flat tiles may still lie there, whatever the TM camera
            # sees in them does not count (not the ones this very command pushes)
            ignore = sorted(self.game.closed - set(cmd.positions or []))
            entry["positions_why"] = self.relocate(standing, ignore)
            entry["positions_source"] = self.actions.positions_source
        try:
            if cmd.kind == "discard":
                # every tile that still stands (the model already dropped the discarded one).
                # 12/16: a chow / pong position counts as occupied for the whole game (a
                # flat tile may still lie there), so the grip never shifts 3 mm toward it:
                # 12/15 images, shifted: the fingertip lands on the flat tile in 3 of 7 cases
                standing = sorted(set(self.game.occupied()) | set(cmd.positions or [])
                                  | self.game.closed | self.forced_flat)
                flat = self.meld_area == "touching" and bool(self.game.melds
                                                             or self.game.flowers)
                self.actions.execute(cmd, free_spots=obs.free_spots, standing=standing,
                                     beyond_17=flat)
            elif self.actions.need_push:
                self.actions.execute(cmd)
            else:
                entry.update(done=False, why="push values TBD (Target): shown on screen only")
                self.status += " | %s not done by the arm (push values TBD)" % cmd.kind
                self.log.write(entry)
                self.actions_done.append(entry)
                return True
        except CheckNeeded as exc:
            self.retry = cmd if cmd.kind in ("discard", "flower") else None
            self.status = "CHECK (nothing moved): %s" % exc
            entry.update(done=False, why=str(exc), saved=self.save_check_images())
            self.log.write(entry)
            self.actions_done.append(entry)
            self._count_fix("action", str(exc))
            return False
        self.retry = None
        if cmd.kind == "discard" and self.typed is not None:
            self.typed.last_seat = None         # a typed x never means an older discard
        if (cmd.kind == "discard" and self.neighbour_check is not None and self.frames
                and getattr(self.actions, "pick_cfg", False)):
            self.after_pick = dict(pos=cmd.positions[0], before=self.frames[-1],
                                   standing=sorted(set(self.game.occupied())))
        entry.update(done=True, free_spots=obs.free_spots)
        self.log.write(entry)
        self.actions_done.append(entry)
        return True
