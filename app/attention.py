"""Attention signal while a program waits for a teammate (12/09 17:40).

The team at the robot has three people (presenter, player, safety person); nobody watches the
screen, and the lab PC may have no speaker. While a program waits for an answer (a question,
請把牌推緊, a YES prompt, a STOP / switch message in a real run), it signals:

  a. gripper clap (primary): open / close the gripper `ui.clap_times` times through set_io,
     only when ALL of these program states hold (never guessed):
       - the arm object exists and no sequence is being collected,
       - the gripper holds no tile (Arm.holding, set by Actions.pick_discard),
       - the last motions were sent and waited for without an error (Arm.settled),
       - the last commanded pose is the photo pose or the top pose (each value within 0.01),
       - real arm: enough time since the last motion for the arm to stand still. The fixed
         waits are made for project speed 100 %, so at robot.project_speed_pct the
         arm can still run motion_s * (100 / pct - 1) s after our wait; plus
         ui.clap_still_margin_s. "tag" mode waits for the driver, so only the margin.
     Repeated every ui.clap_every_s until the answer. In any other state: no clap (logged).
     The clap is not a nod (nod = pass); the gripper is otherwise used only inside the pick.
     A dry run (FakeArm) prints the set_io commands.
  b. screen: a large coloured block in this terminal (ANSI; plain text when stdout is not a
     terminal) with the question, the box number(s) and 「請看 live_view 視窗」; the state file
     data/lab_MMDD/<ui.state_file> (written atomically, real runs only) drives
     tools/live_view.py (red frame, banner, the asked box, a zoomed crop).
  c. sound (extra only, ui.sound "auto"): the first that works of paplay + a freedesktop sound,
     spd-say "check screen", the terminal bell; one test sound at the start of a real run;
     repeated with the clap. If nothing works it is logged and the program goes on silently.
     Only the main program plays sounds; live_view never does.

Test tools (Attention(signal=False), 12/11: the clap and the repeated questions made the
teammates press Ctrl+C, and keys typed early answered the next question): no clap, no sound, no
wait at a STOP; the block is printed once and keys typed before a prompt are thrown away. Only
app.main uses the full signal.

Every signal, skip and answer time is logged through `log` (one dict per event).

Use: a program creates one Attention, `install()`s it, sets the arm with `set_arm()` once it
exists, asks through `ask()` (module level, so tools can patch builtins.input in tests) and
wraps a question with `about(boxes, kind)` to name the box(es). Nothing here moves the arm
except the clap, and nothing runs on import.
"""
from __future__ import annotations

import builtins
import contextlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from typing import Callable, List, Optional, Sequence

from common.config import Config, ConfigError

KEYS = ["ui.clap_every_s", "ui.clap_times", "ui.clap_pause_s", "ui.clap_still_margin_s",
        "ui.sound", "ui.state_file", "robot.photo_pose", "robot.project_speed_pct"]
SOUND_MODES = ("auto", "off")
SOUND_FILES = ("/usr/share/sounds/freedesktop/stereo/bell.oga",
               "/usr/share/sounds/freedesktop/stereo/complete.oga")
POSE_TOL = 0.01
LIVE_VIEW_HINT = "請看 live_view 視窗"


# ---- sound ------------------------------------------------------------------------------
def sound_candidates(which=shutil.which, exists=os.path.exists) -> List[tuple]:
    """(name, command or None) in the chosen order; the bell is always last."""
    out = []
    paplay = which("paplay")
    if paplay:
        for f in SOUND_FILES:
            if exists(f):
                out.append(("paplay " + os.path.basename(f), [paplay, f]))
                break
    spd = which("spd-say")
    if spd:
        out.append(("spd-say", [spd, "check screen"]))
    out.append(("terminal bell", None))
    return out


class Sound:
    """Chooses one way to make a sound with a test at the start; play() never blocks."""

    def __init__(self, mode: str, log: Callable[[dict], None], which=shutil.which,
                 exists=os.path.exists, run=subprocess.run, popen=subprocess.Popen,
                 bell_out=None):
        self.mode, self.log, self.run, self.popen = mode, log, run, popen
        self.bell_out = bell_out
        self.choice: Optional[tuple] = None
        self.cands = sound_candidates(which, exists) if mode == "auto" else []

    def _bell(self) -> None:
        out = self.bell_out or sys.__stdout__
        out.write("\a")
        out.flush()

    def test(self) -> Optional[str]:
        """Play one test sound; keep the first way that does not fail. Returns its name."""
        if self.mode == "off":
            self.log(dict(event="attention_sound", result="off (ui.sound)"))
            return None
        for name, cmd in self.cands:
            try:
                if cmd is None:
                    self._bell()
                else:
                    res = self.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                   timeout=5.0)
                    if res.returncode != 0:
                        self.log(dict(event="attention_sound", tried=name,
                                      result="exit code %d" % res.returncode))
                        continue
            except (OSError, subprocess.SubprocessError) as exc:
                self.log(dict(event="attention_sound", tried=name, result=repr(exc)))
                continue
            self.choice = (name, cmd)
            self.log(dict(event="attention_sound", result="test sound played", way=name,
                          note=None if cmd else "the bell cannot be checked by the program"))
            return name
        self.log(dict(event="attention_sound", result="no way to play a sound: silent"))
        return None

    def play(self) -> None:
        if self.choice is None:
            return
        name, cmd = self.choice
        try:
            if cmd is None:
                self._bell()
            else:
                self.popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except (OSError, subprocess.SubprocessError) as exc:
            self.log(dict(event="attention_sound", way=name, result="failed: %r; silent from "
                          "now on" % exc))
            self.choice = None


# ---- screen -----------------------------------------------------------------------------
def banner(question: str, boxes: Sequence[int], ansi: bool, stop: bool = False,
           waits: bool = False) -> str:
    """The large block printed above the prompt (plain text when `ansi` is False)."""
    head = ("程式停止了，請看下面的原因" if stop else "請處理（手臂停著，弄好後程式會自己繼續）"
            if waits else "等你們回答（手臂停著）")
    lines = ["", "#" * 60, "#  " + head, "#"]
    for q in (question.strip() or "-").splitlines():
        lines.append("#  " + q)
    if boxes:
        lines.append("#  格子：" + ", ".join(str(b) for b in boxes))
    lines += ["#  %s；%s" % (LIVE_VIEW_HINT, "不用按 Enter（按了就馬上再看）；q = 停止" if waits
                            else "答案打在這個終端機"), "#" * 60]
    if not ansi:
        return "\n".join(lines)
    color = "\033[1;97;41m"                   # bold white on red
    return "\n".join(color + ln.ljust(60) + "\033[0m" if ln else ln for ln in lines)


def stdout_is_terminal() -> bool:
    out = sys.__stdout__
    try:
        return bool(out is not None and out.isatty()) and os.environ.get("TERM") != "dumb"
    except (AttributeError, ValueError):
        return False


def write_state(path: str, state: dict) -> None:
    """Atomic write (tmp + os.replace): live_view never reads half a file."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = "%s.%d.tmp" % (path, os.getpid())
    with open(tmp, "w", encoding="utf-8") as fp:
        json.dump(state, fp, ensure_ascii=False)
    os.replace(tmp, path)


def flush_stdin() -> bool:
    """Throw away keys typed before the prompt (a terminal only). True = flushed."""
    try:
        if not sys.stdin.isatty():
            return False
        import termios
        termios.tcflush(sys.stdin.fileno(), termios.TCIFLUSH)
        return True
    except Exception:                             # no terminal, closed stdin: nothing to flush
        return False


# ---- the signal -------------------------------------------------------------------------
class Attention:
    def __init__(self, cfg: Config, program: str, log: Callable[[dict], None] = None,
                 real: bool = False, state_path: Optional[str] = None,
                 sound: Optional[Sound] = None, out: Callable[[str], None] = None,
                 ansi: Optional[bool] = None, clock: Callable[[], float] = time.monotonic,
                 signal: bool = True):
        cfg.require(KEYS)
        self.every = cfg.get("ui.clap_every_s", (int, float))
        self.times = cfg.get("ui.clap_times", int)
        self.pause = cfg.get("ui.clap_pause_s", (int, float))
        self.margin = cfg.get("ui.clap_still_margin_s", (int, float))
        mode = cfg.get("ui.sound", str)
        if mode not in SOUND_MODES:
            raise ConfigError("ui.sound must be one of %s, got %r" % (SOUND_MODES, mode))
        if self.every <= 0 or self.times < 1 or self.pause <= 0 or self.margin < 0:
            raise ConfigError("ui.clap_every_s, ui.clap_pause_s must be > 0, ui.clap_times "
                              ">= 1, ui.clap_still_margin_s >= 0")
        self.pct = cfg.get("robot.project_speed_pct", int)
        self.poses = [("photo pose", cfg.get_vector("robot.photo_pose", 6))]
        if cfg.has("vision.top.pose"):
            self.poses.append(("top pose", cfg.get_vector("vision.top.pose", 6)))
        self.program, self.real, self.signal = program, bool(real), bool(signal)
        self._log = log or (lambda e: None)
        self.state_path = state_path
        if sound is None and real and signal:
            sound = Sound(mode, self.log)
        self.sound = sound
        self.out = out or print
        self.ansi = stdout_is_terminal() if ansi is None else ansi
        self.clock = clock
        self.arm = None
        self.yes = False                     # the teammate typed YES: the run has started
        self.boxes: List[int] = []
        self.view: Optional[dict] = None     # asked_view() of the current question
        self.win: Optional[dict] = None      # the robot's tai (live_view shows it large)
        self.faces: Optional[list] = None    # 17 current webcam face quads (state file)
        self._waiting = False
        self.kind = "question"
        self.seq = 0
        self.lock = threading.Lock()

    def log(self, entry: dict) -> None:
        self._log(dict(entry, source="attention", program=self.program))

    # ---- set up ------------------------------------------------------------------------
    def start(self) -> None:
        """Real runs: one test sound and an empty state file (nobody is asked yet)."""
        if self.sound is not None:
            self.sound.test()
        self._state(False, "", [])

    def set_arm(self, arm) -> None:
        self.arm = arm

    def close(self) -> None:
        self._state(False, "", [])

    # ---- clap ----------------------------------------------------------------------------
    def clap_problem(self) -> Optional[tuple]:
        """None = the clap may run now; else (reason, seconds to wait or None)."""
        arm = self.arm
        if arm is None:
            return ("no arm yet", None)
        if getattr(arm, "_batch", None) is not None:
            return ("motions are being collected", None)
        if getattr(arm, "holding", False):
            return ("the gripper holds a tile", None)
        if not getattr(arm, "settled", False):
            return ("the last motion is not confirmed finished (or failed)", None)
        pose = getattr(arm, "pose", None)
        if pose is None or not any(all(abs(a - b) <= POSE_TOL for a, b in zip(pose, p))
                                   for _, p in self.poses):
            return ("not at the photo pose or the top pose", None)
        last = getattr(arm, "last_motion", None)
        if getattr(arm, "MOVES_HARDWARE", True) and last:
            behind = (last["motion_s"] * (100.0 / self.pct - 1.0)
                      if last.get("mode") == "fixed" else 0.0)
            left = last["end"] + behind + self.margin - time.monotonic()
            if left > 0:
                return ("the arm may still be moving (project speed %d %%)" % self.pct, left)
        return None

    def _signal(self, first: bool) -> Optional[float]:
        """One clap (if allowed) + one sound. Returns the seconds until the next try."""
        prob = self.clap_problem()
        if prob is None:
            try:
                self.arm.clap(self.times, self.pause)
                self.log(dict(event="attention_clap", seq=self.seq, result="clap",
                              times=self.times))
            except Exception as exc:              # a failed set_io: logged, no more claps
                self.log(dict(event="attention_clap", seq=self.seq,
                              result="failed: %s: %s" % (type(exc).__name__, exc)))
                self.arm = None
        elif first or prob[1] is not None:
            self.log(dict(event="attention_clap", seq=self.seq, result="no clap",
                          reason=prob[0]))
        if self.sound is not None:
            self.sound.play()
        if prob is not None and prob[1] is not None:
            return min(self.every, prob[1] + 0.1)
        return self.every

    def set_faces(self, faces) -> None:
        """The reader's current 17 face quads (start, after an in-game re-find): live_view
        draws them instead of the session-file points."""
        self.faces = [[[float(x), float(y)] for x, y in q] for q in faces] if faces else None
        if not self._waiting:
            self._state(False, "", [])

    def _asked(self, boxes: Sequence[int]) -> dict:
        """{pos: {quad, crop}} of the asked boxes from the current view. The crops (the
        exact images the reader matched) are saved once per question next to the state
        file (real runs) and logged by path."""
        v = self.view
        if not v:
            return {}
        if v.get("faces"):
            self.faces = [[[float(x), float(y)] for x, y in q] for q in v["faces"]]
        saved = v.setdefault("_saved", {})
        out = {}
        for pos in boxes:
            pos = int(pos)
            if not self.faces or not 1 <= pos <= len(self.faces):
                continue
            entry = dict(quad=self.faces[pos - 1], crop=None)
            crop = (v.get("crops") or {}).get(pos)
            if crop is not None and self.state_path:
                if pos not in saved:
                    saved[pos] = self._save_crop(crop, pos)
                entry["crop"] = saved[pos]
            out[str(pos)] = entry
        return out

    def _save_crop(self, crop, pos: int) -> Optional[str]:
        import cv2
        folder = os.path.dirname(os.path.abspath(self.state_path))
        path = os.path.join(folder, "ui_crop_%s_%d_box%02d.png"
                            % (time.strftime("%H%M%S"), self.seq, pos))
        tmp = path + ".tmp.png"
        try:
            os.makedirs(folder, exist_ok=True)
            if not cv2.imwrite(tmp, crop):
                raise OSError("cv2.imwrite failed")
            os.replace(tmp, path)
        except OSError as exc:
            self.log(dict(event="attention_crop", pos=pos, result="not saved: %r" % exc))
            return None
        return path

    def _state(self, waiting: bool, question: str, boxes: Sequence[int],
               stop: bool = False, asked: Optional[dict] = None) -> None:
        self._waiting = waiting
        if not self.state_path:
            return
        try:
            write_state(self.state_path, dict(
                waiting=waiting, stop=stop, program=self.program, kind=self.kind,
                question=question, boxes=list(boxes), seq=self.seq, pid=os.getpid(),
                time=time.strftime("%Y-%m-%d %H:%M:%S"), unix=time.time(),
                win=self.win, faces=self.faces, faces_source="game" if self.faces else None,
                asked=asked or {}))
        except OSError as exc:
            self.log(dict(event="attention_state", result="not written: %r" % exc))

    # ---- waiting -------------------------------------------------------------------------
    def wait(self, prompt: str, fn: Callable[[str], str], stop: bool = False,
             question: Optional[str] = None) -> str:
        """Signal, then fn(prompt) while a thread repeats the signal; returns the reply."""
        self.seq += 1
        boxes, kind = list(self.boxes), self.kind
        question = (prompt if question is None else question).strip()
        self.out(banner(question, boxes, self.ansi, stop))
        asked = self._asked(boxes)
        self._state(True, question, boxes, stop, asked)
        self.log(dict(event="attention_wait", seq=self.seq, kind=kind, boxes=boxes,
                      question=question, stop=stop,
                      crops={p: e["crop"] for p, e in asked.items() if e.get("crop")},
                      quads={p: e["quad"] for p, e in asked.items()}))
        t0 = self.clock()
        if not self.signal:                       # test tools: one block, no clap, no repeat
            flush_stdin()
            try:
                return fn(prompt)
            finally:
                self._state(False, "", [])
                self.log(dict(event="attention_answered", seq=self.seq,
                              seconds=round(self.clock() - t0, 1)))
        with self.lock:
            nxt = self._signal(True)
        done = threading.Event()

        def repeat(delay):
            while not done.wait(delay):
                with self.lock:
                    if done.is_set():
                        return
                    delay = self._signal(False)

        th = threading.Thread(target=repeat, args=(nxt,), daemon=True)
        th.start()
        try:
            reply = fn(prompt)
        finally:
            done.set()
            with self.lock:                       # a clap in progress ends first
                pass
            th.join(timeout=5.0)
            self._state(False, "", [])
            self.log(dict(event="attention_answered", seq=self.seq,
                          seconds=round(self.clock() - t0, 1)))
        return reply


class Watch:
    """The signal while the program itself looks for the end of the wait (12/16: the
    hand row is straightened, no Enter needed). No thread: the caller's loop calls tick(), so
    the clap, the webcam and the keyboard never use the driver at the same time."""

    def __init__(self, attn: Optional[Attention], message: str, boxes: Sequence[int] = (),
                 kind: str = "wait", say: Callable[[str], None] = print):
        self.a = attn
        self.next = None
        if attn is None:
            say(message)
            return
        self.t0 = attn.clock()
        attn.seq += 1
        self.kind, attn.kind = attn.kind, kind
        attn.out(banner(message, boxes, attn.ansi, waits=True))
        attn._state(True, message, list(boxes), asked=attn._asked(boxes))
        attn.log(dict(event="attention_wait", seq=attn.seq, kind=kind, boxes=list(boxes),
                      question=message, stop=False, auto=True))
        if attn.signal:
            self.next = attn.clock() + attn._signal(True)

    def tick(self) -> None:
        if self.next is not None and self.a.clock() >= self.next:
            self.next = self.a.clock() + self.a._signal(False)

    def close(self) -> None:
        if self.a is None:
            return
        self.a._state(False, "", [])
        self.a.kind = self.kind
        self.a.log(dict(event="attention_answered", seq=self.a.seq,
                        seconds=round(self.a.clock() - self.t0, 1)))


def watch(message: str, boxes: Sequence[int] = (), kind: str = "wait",
          say: Callable[[str], None] = print) -> Watch:
    return Watch(_CURRENT, message, boxes, kind, say)


# ---- module level: one Attention per program run ------------------------------------------
_CURRENT: Optional[Attention] = None


def install(attn: Optional[Attention]) -> None:
    global _CURRENT
    _CURRENT = attn


def current() -> Optional[Attention]:
    return _CURRENT


def set_arm(arm) -> None:
    if _CURRENT is not None:
        _CURRENT.set_arm(arm)


def started() -> None:
    """The teammate typed YES: from now on a STOP waits for Enter (stop())."""
    if _CURRENT is not None:
        _CURRENT.yes = True


def win(info: dict) -> None:
    """The robot won: live_view shows its tai until the next program starts."""
    a = _CURRENT
    if a is not None:
        a.win = info
        a._state(False, "", [])


@contextlib.contextmanager
def about(boxes: Sequence[int] = (), kind: str = "question", view: Optional[dict] = None):
    """Name the box(es) of the next question(s) (shown in the block and in live_view).
    `view` = HandRowReader.asked_view(image, boxes): the reader's current face quads and
    the exact crops it matched, so live_view shows the tile really asked about."""
    a = _CURRENT
    if a is None:
        yield
        return
    old = (a.boxes, a.kind, a.view)
    a.boxes, a.kind, a.view = [int(b) for b in boxes], kind, view
    try:
        yield
    finally:
        a.boxes, a.kind, a.view = old


def set_faces(faces) -> None:
    if _CURRENT is not None:
        _CURRENT.set_faces(faces)


def ask(prompt: str, fn: Optional[Callable[[str], str]] = None) -> str:
    """input() with the attention signal (plain input when no Attention is installed)."""
    fn = fn or (lambda p: builtins.input(p))
    if _CURRENT is None:
        return fn(prompt)
    return _CURRENT.wait(prompt, fn)


def asker(fn: Optional[Callable[[str], str]]) -> Optional[Callable[[str], str]]:
    """`fn` with the signal (None stays None: no questions in that run)."""
    if fn is None:
        return None
    return lambda prompt: ask(prompt, fn)


def stop(message: str, fn: Optional[Callable[[str], str]] = None) -> None:
    """Real runs after YES: a STOP / switch message waits for Enter with the signal, so the
    safety person sees it. Dry runs, stops before YES (the teammate who typed the command is
    at the keyboard), test tools (signal False) and runs without an Attention: nothing (the
    caller printed it)."""
    a = _CURRENT
    if a is None or not a.real or not a.yes or not a.signal:
        return
    fn = fn or (lambda p: builtins.input(p))
    a.kind = "stop"
    try:
        a.wait("看到後請按 Enter 結束：", _eof_ok(fn), stop=True, question=message)
    finally:
        a.kind = "question"


def _eof_ok(fn):
    def g(p):
        try:
            return fn(p)
        except EOFError:                          # no terminal (e.g. piped): nothing to wait
            return ""
    return g
