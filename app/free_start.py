"""Free start (`python3 -m app.main --free`, 12/17): the robot reads its own 16 tiles.

No scenario file: the teammates deal any 16 tiles, stand them in slots 1..16 (slot 17 empty), clear
the center and type YES. After YES nobody types:
  1. the TM camera checks the row (slots 1..16, app/row_camera.py: waits and claps by itself);
  2. the webcam finds the 16 faces again (vision/webcam_find, n = 16; the points of
     `row_cam.py setup` are kept when that fails);
  3. it reads the 16 tiles with the stricter reader (vision/checked_reader.py); two images in a
     row must agree. Anything doubtful (a box, a 5th copy, the same flower twice, a tile missing,
     a tile in slot 17) -> clap and read again, as long as it takes. A typed answer works too.
     Never a guess;
  4. with a scenario file (`--start FILE` whose needs.free is true, or --free --start FILE;
     12/17 17:06, script_1221b) the read hand is compared with the file's hand slot by slot. A
     difference is never resolved from the file: clap and ask; the teammates put the file's tile
     in that slot (the program looks again by itself) or type ok = start with the hand as read;
  5. the hand is printed and logged (event "free_hand") and the game starts; flowers in the hand
     go out first (mahjong/game.py).
The robot's seat and the dealer stay as in the config (robot = West, dealer 對家).
Pure flow: the arm is moved only by the caller.
"""
from __future__ import annotations

from collections import Counter
from typing import Callable, Dict, List, Optional

from app import attention
from app.questions import ask_tile
from common.config import Config
from mahjong.game import N_POSITIONS
from mahjong.tiles import N_TYPES, is_flower, tile_name, tile_name_zh

NAME = "free start (--free): the webcam reads the hand"
NEEDS = dict(center="auto", claims=True, flowers=True, reveal_level="tested", free=True)
SCRIPT = dict(name=NAME, needs=NEEDS)
START = list(range(1, N_POSITIONS))          # slots 1..16; slot 17 = the first draw
BORDER_KEY = "vision.hand_camera.free.wide_border_px"


class FreeStartQuit(RuntimeError):
    """A teammate typed q while the hand was read; nothing was pushed or picked."""


def stricter(cfg: Config, perception) -> None:
    """The webcam reads of this run (start hand, draws, replacements) use CheckedReader."""
    from vision.checked_reader import CheckedReader
    perception.hand.reader = CheckedReader(perception.hand.reader, cfg.get(BORDER_KEY, int))


def refind(cfg: Config, perception, spacing, img) -> dict:
    """Step 2: the faces of 16 tiles in `img` -> new webcam boxes. dict(ok, why | shift)."""
    import numpy as np
    from vision import face_geometry as fg
    from vision import webcam_find as wf
    from vision.hand_row import HandRowReader
    old = perception.hand
    try:
        pts, rep = wf.find_faces(img, n=len(START))
        geo = fg.build([img], pts, cfg.get("tiles.width_mm", float),
                       cfg.get("layout.pitch_mm", float))
        new = HandRowReader(cfg, pts, old.size, spacing, None, geo)
    except (wf.FindError, fg.GeometryError, ValueError) as exc:
        return dict(ok=False, why=str(exc)[:200])
    standing = new.read(img).standing
    if standing != START:
        return dict(ok=False, why="with the found faces the standing tiles are %s" % standing)
    new.reader = old.reader
    shift = float(np.linalg.norm(np.asarray(pts) - old.pts, axis=1).max())
    perception.hand = new
    return dict(ok=True, max_shift_px=round(shift, 1), found_by=rep.get("found_by"),
                points_px=[[round(float(u), 1), round(float(v), 1)] for u, v in pts])


def problem_of(conf) -> Optional[dict]:
    """What is wrong with one confirmed() result: dict(kind, boxes, text, doubt) or None."""
    obs = conf.obs
    if obs is None:
        if conf.doubts:
            d = min(conf.doubts, key=lambda x: x["pos"])
            return dict(kind="tile", boxes=sorted({x["pos"] for x in conf.doubts}), doubt=d,
                        text="; ".join(conf.problems))
        if conf.kind == "moving":
            return dict(kind="moving", boxes=conf.moving, text="牌排有東西在動：請把手離開牌排")
        return dict(kind="fix", boxes=[], text="; ".join(conf.problems))
    missing = sorted(set(START) - set(obs.standing))
    if missing:
        return dict(kind="fix", boxes=missing, text="第 %s 格看不到直立的牌：請把 16 張牌站好、靠緊，"
                    "放在第 1 到 16 格" % "、".join(map(str, missing)))
    if N_POSITIONS in obs.standing:
        return dict(kind="fix", boxes=[N_POSITIONS], text="第 17 格有牌：開始只要 16 張，請拿走第 17 格的牌")
    twice = [t for t, n in Counter(obs.reads.values()).items() if n > 1 and is_flower(t)]
    if twice:
        at = sorted(p for p, t in obs.reads.items() if t == twice[0])
        return dict(kind="tile", boxes=at, text="the flower %s was read twice" % tile_name(twice[0]),
                    doubt=dict(pos=at[0], label=twice[0], runner_up=None, kind="margin"))
    return None


def differences(row: List[Optional[int]], expected: List[Optional[int]]) -> List[int]:
    """Slots 1..16 where the read tile is not the file's tile."""
    return [k for k in START if row[k - 1] != expected[k - 1]]


def difference_text(row, expected, slots) -> str:
    return "讀到的手牌和劇本不一樣：" + "；".join(
        "第 %d 格 讀到 %s(%s)，劇本 %s(%s)" % (k, tile_name_zh(row[k - 1]), tile_name(row[k - 1]),
                                         tile_name_zh(expected[k - 1]), tile_name(expected[k - 1]))
        for k in slots)


def hand_text(row: List[Optional[int]]) -> List[str]:
    tiles = [t for t in row if t is not None]
    return ["=" * 60, "機器人自己讀到的手牌（第 1 到 16 格）",
            "  " + " ".join(tile_name(t) for t in tiles),
            "  " + " ".join(tile_name_zh(t) for t in tiles), "=" * 60]


def read_hand(perception, ask: Callable[[str], str], log: Callable[[dict], None],
              refinder: Optional[Callable[[object], dict]] = None,
              say: Callable[[str], None] = print,
              expected: Optional[List[Optional[int]]] = None) -> List[Optional[int]]:
    """The 17 entries of the start row (slot 17 = None). Asks (clap) and reads again until
    nothing is doubtful; q -> FreeStartQuit. `expected`: the scenario file's start row; a read
    hand that differs is asked about (fix the tile, or ok = keep the read hand)."""
    answered: Dict[int, int] = {}
    compared, kept = expected is not None, False
    find, look = refinder is not None, 0         # find: look for the faces of this row first
    while True:
        look += 1
        conf = perception.confirmed(START, [0] * N_TYPES,
                                    log=lambda e: log(dict(source="vision", **e)),
                                    answered=dict(answered) or None, occupied=START)
        if find and conf.frames:
            r = refinder(conf.frames[-1])
            log(dict(source="vision", event="free_refind", look=look, **r))
            if r["ok"]:
                find = False
                attention.set_faces(perception.hand.face_quads())
                continue                         # read again with the new boxes
        p = problem_of(conf)
        row = None if p is not None else [conf.obs.reads[k] for k in START] + [None]
        diff = [] if row is None or expected is None else differences(row, expected)
        if diff:
            p = dict(kind="script", boxes=diff, text=difference_text(row, expected, diff))
        if p is None:
            log(dict(source="loop", event="free_hand", looks=look, by_hand=sorted(answered),
                     row=[None if t is None else tile_name(t) for t in row],
                     script=None if not compared else "kept as read (ok)" if kept else "same",
                     reads={k: r for k, r in conf.obs.detail.get("read_detail", {}).items()}))
            say("\n".join(hand_text(row)))
            return row
        log(dict(source="loop", event="free_start_check", look=look, kind=p["kind"],
                 boxes=p["boxes"], text=p["text"]))
        say("開始的手牌還不確定：%s" % p["text"])
        find = refinder is not None and (find or p["kind"] != "tile")   # the row is touched
        view, img = None, conf.doubt_image if conf.doubt_image is not None else (
            conf.frames[-1] if conf.frames else None)
        try:
            view = perception.hand.asked_view(img, p["boxes"])
        except Exception as exc:                 # the viewer never stops the start
            log(dict(source="loop", event="asked_view_failed", error=repr(exc)))
        with attention.about(p["boxes"], "tile" if p["kind"] == "tile" else "fix", view):
            if p["kind"] == "script":
                reply = str(ask("%s。請把劇本的牌放進這幾格、站好，手離開，程式會自己再看。如果讀到的"
                                "才是桌上的牌，打 ok 用讀到的手牌開始（q = 停止）: " % p["text"])
                            or "").strip().lower()
                kind, tile = {"q": "quit", "ok": "keep"}.get(reply, "look_again"), None
                if kind == "look_again":
                    answered = {}
            elif p["kind"] == "tile":
                d = p["doubt"]
                a = ask_tile(ask, say, d["pos"], d["label"], d["runner_up"], None, d["kind"],
                             flowers=True)
                kind, tile = a.kind, a.tile
            else:
                reply = ask("%s。弄好後把手離開，程式會自己再看（q = 停止）: " % p["text"])
                kind, tile = ("quit" if str(reply or "").strip().lower() == "q"
                              else "look_again"), None
                answered = {}                    # tiles may have changed places
        log(dict(source="teammate", event="free_start_answer", answer=kind,
                 box=p["boxes"][:1], tile=None if tile is None else tile_name(tile)))
        if kind == "quit":
            raise FreeStartQuit("stopped with q while the start hand was read")
        if kind == "keep":                       # the teammates say the table is as read
            expected, kept = None, True
        if kind == "tile":
            answered[p["doubt"]["pos"]] = tile
