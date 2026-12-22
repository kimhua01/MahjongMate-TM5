"""Questions of the game that end by themselves (12/16 23:35).

In a full-auto run nobody sits at the keyboard after YES. Every question of app/loop.py ("look
again?", a doubtful tile, a box that should be empty) is asked with the clap as before, but the
program also looks again by itself: when hands were at the hand row and nothing has moved for
vision.top.free.still_s seconds, or when nobody came for relook_after_s seconds. That returns ""
= the answer "look again", never a guess. A typed answer works at any time.

No thread: the clap, the webcam and the keyboard take turns (as in app/row_camera._wait_fixed).
Nothing here moves the arm except the clap.
"""
from __future__ import annotations

import time
from typing import Callable, Optional

from app import attention


class HandsFree:
    def __init__(self, watch, poll: Callable[[], Optional[str]], relook_s: float,
                 log: Callable[[dict], None], say: Callable[[str], None] = print,
                 clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep):
        """`watch` = vision.stillness.StillWatch on the webcam."""
        self.watch, self.poll, self.relook_s = watch, poll, float(relook_s)
        self.log, self.say, self.clock, self.sleep = log, say, clock, sleep

    def ask(self, prompt: str) -> str:
        a = attention.current()
        attention.flush_stdin()                   # keys typed before the question
        signal = attention.watch(str(prompt).strip(), [] if a is None else a.boxes,
                                 "question" if a is None else a.kind, self.say)
        self.watch.reset()
        t0 = self.clock()
        why = line = None
        try:
            while why is None:
                still = self.watch.tick()
                line = self.poll()
                if line is not None:
                    why = "typed"
                elif still and self.watch.moved:
                    why = "still after motion"
                elif self.clock() - t0 >= self.relook_s and (still
                                                             or self.watch.error is not None):
                    why = "nobody came"
                else:
                    signal.tick()
                    self.sleep(0.1)
        finally:
            signal.close()
        self.log(dict(source="loop", event="question_closed", why=why,
                      waited_s=round(self.clock() - t0, 1), question=str(prompt).strip()[:120]))
        return "" if line is None else line.strip()
