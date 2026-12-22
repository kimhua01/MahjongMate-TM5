"""One-key answer for a doubtful webcam read (12/04).

When the same box gives a doubtful read on `ui.ask_after_checks` steps in a row (a margin
below vision.hand_camera.min_margin, or a read that would be a 5th copy), the main loop asks
the teammate once:

  Box 17: 2m or 3m? Press 2 or 3, then Enter. If it is neither, type the tile (e.g. 5p) and
  press Enter. Press Enter alone to look again. q = quit.

- The two choices are the top two reads (a choice that would be a 5th copy is left out).
  A choice is one key (then Enter: the answer is read with input()): the number of a suited tile, the letter of an honor. If both
  choices have the same key (2m / 2p), the full codes are asked for.
- A typed tile uses our codes (1m-9m, 1p-9p, 1s-9s, E S W N C F P). Anything else is
  refused and asked again. A typed tile is shown with its Chinese name and accepted only
  after y ("5p = 五筒. Correct? y/n"); n asks the question again.
- A tile that would be a 5th copy (hand + visible tiles already hold all four) is refused.
- Enter alone = look again (no answer; the loop counts again). q = quit safely.
Nothing is guessed: the answer is the teammate's, and the loop logs it as an override.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence

from mahjong.tiles import (N_ALL, N_TYPES, TileError, is_honor, max_copies, number_of, tile_index,
                           tile_name, tile_name_zh)

CODES_TEXT = "1m-9m, 1p-9p, 1s-9s, E S W N C F P"


@dataclass
class Answer:
    kind: str                       # "tile" | "look_again" | "quit"
    tile: Optional[int] = None
    typed: bool = False             # typed code (confirmed with y) or one of the choices
    exchanges: List[dict] = field(default_factory=list)   # every prompt and reply, for the log


def key_of(t: int) -> str:
    return tile_name(t) if is_honor(t) else str(number_of(t))


def parse_code(text: str, flowers: bool = False) -> Optional[int]:
    """Our code -> tile index 0..33 (with `flowers` also 1f..8f); None if it is not valid."""
    s = text.strip()
    if len(s) == 1:
        s = s.upper()
    elif len(s) == 2:
        s = s[0] + s[1].lower()
    else:
        return None
    try:
        t = tile_index(s)
    except (TileError, ValueError, KeyError, IndexError):
        return None
    return t if 0 <= t < (N_ALL if flowers else N_TYPES) and tile_name(t) == s else None


def fifth_copy(t: int, known: Optional[Sequence[int]]) -> bool:
    return known is not None and t < len(known) and known[t] + 1 > max_copies(t)


def question_text(pos: int, choices: Sequence[int], label: Optional[int], kind: str) -> str:
    keys = [key_of(c) for c in choices]
    head = "Box %d" % pos
    if kind == "copy" and label is not None:
        head += " was read as %s, but all four %s are already known" % (tile_name(label),
                                                                        tile_name(label))
    if not choices:
        return ("%s. Type the tile (e.g. 5p) and press Enter. Press Enter alone to look "
                "again. q = quit. " % head)
    names = " or ".join(tile_name(c) for c in choices)
    if len(set(keys)) == len(keys):
        press = "Press %s, then Enter." % " or ".join(keys)
    else:
        press = "Type %s and press Enter." % names
    neither = "neither" if len(choices) > 1 else "not %s" % tile_name(choices[0])
    return ("%s: %s? %s If it is %s, type the tile (e.g. 5p) and press Enter. Press Enter "
            "alone to look again. q = quit. " % (head, names, press, neither))


def ask_tile(ask: Callable[[str], str], say: Callable[[str], None], pos: int,
             label: Optional[int], runner_up: Optional[int],
             known: Optional[Sequence[int]], kind: str = "margin",
             flowers: bool = False) -> Answer:
    """Ask until there is a confirmed tile, Enter alone (look again) or q (quit)."""
    choices = []
    for c in (label, runner_up):
        if c is not None and 0 <= c < (N_ALL if flowers else N_TYPES) and c not in choices and not fifth_copy(c, known):
            choices.append(c)
    keys = [key_of(c) for c in choices]
    by_key = ({k.upper(): c for k, c in zip(keys, choices)}
              if len(set(keys)) == len(keys) else {})
    q = question_text(pos, choices, label, kind)
    ans = Answer("look_again")

    def talk(prompt):
        reply = ask(prompt)
        reply = "" if reply is None else str(reply)
        ans.exchanges.append(dict(prompt=prompt.strip(), reply=reply))
        return reply.strip()

    while True:
        reply = talk(q)
        if reply == "":
            ans.kind = "look_again"
            return ans
        if reply.lower() == "q":
            ans.kind = "quit"
            return ans
        if reply.upper() in by_key:
            ans.kind, ans.tile, ans.typed = "tile", by_key[reply.upper()], False
            return ans
        t = parse_code(reply, flowers)
        if t is None:
            say("'%s' is not a tile code. Codes: %s. (2 or 3 alone works only for the choices "
                "shown.)" % (reply, CODES_TEXT))
            continue
        if fifth_copy(t, known):
            say("%s: all four %s are already known (hand + tiles seen). Look at the tile "
                "again." % (tile_name(t), tile_name(t)))
            continue
        while True:
            yn = talk("%s = %s. Correct? y/n " % (tile_name(t), tile_name_zh(t))).lower()
            if yn in ("y", "n", ""):            # "" = nobody answered (app/hands_free.py)
                break
            say("Press y or n.")
        if yn == "":
            ans.kind = "look_again"
            return ans
        if yn == "y":
            ans.kind, ans.tile, ans.typed = "tile", t, True
            return ans


# ---- two CHECK questions (12/08) ------------------------------------------------------------
def boxes_text(positions: Sequence[int]) -> str:
    if not positions:
        return "in the webcam images"
    a, b = min(positions), max(positions)
    return "at box %d" % a if a == b else "at boxes %d-%d" % (a, b)


def empty_question(pos: int) -> str:
    return "Box %d should be empty now. Is it empty? y / n (q = quit) " % pos


def moving_question(positions: Sequence[int]) -> str:
    return ("Webcam sees movement %s. Move hands and objects away from the row (front and "
            "back), then press Enter to look again. (q = quit) " % boxes_text(positions))


def _talk(ask: Callable[[str], str], ans: Answer, prompt: str) -> str:
    reply = ask(prompt)
    reply = "" if reply is None else str(reply)
    ans.exchanges.append(dict(prompt=prompt.strip(), reply=reply))
    return reply.strip().lower()


def ask_empty(ask: Callable[[str], str], say: Callable[[str], None], pos: int) -> Answer:
    """A discard is not confirmed: the box still reads as standing. y -> kind "empty"
    (continue as empty), n -> "not_empty" (the tile is still there), q -> "quit"."""
    ans = Answer("not_empty")
    while True:
        reply = _talk(ask, ans, empty_question(pos))
        if reply in ("y", "n", "q", ""):              # "" = look again (also by itself, 12/17)
            ans.kind = {"y": "empty", "n": "not_empty", "q": "quit", "": "look_again"}[reply]
            return ans
        say("Please press y (box %d is empty), n (a tile is still there) or q (quit)." % pos)


def ask_moving(ask: Callable[[str], str], say: Callable[[str], None],
               positions: Sequence[int]) -> Answer:
    """No two consecutive webcam images agree: Enter -> "look_again", q -> "quit"."""
    ans = Answer("look_again")
    reply = _talk(ask, ans, moving_question(positions))
    ans.kind = "quit" if reply == "q" else "look_again"
    return ans
