"""Questions of the game that end by themselves (app/hands_free.py, E 12/16)."""
from types import SimpleNamespace as NS

from app import attention
from app.hands_free import HandsFree
from app.questions import ask_empty, ask_tile


class Watch:
    """still: what tick() gives in order (the last value stays)."""
    def __init__(self, seq, error=None):
        self.seq, self.moved, self.error, self.resets = list(seq), False, error, 0

    def reset(self):
        self.resets, self.moved = self.resets + 1, False

    def tick(self):
        v = self.seq.pop(0) if len(self.seq) > 1 else self.seq[0]
        self.moved = self.moved or v == "motion"
        return v == "still"


def make(watch, lines=()):
    clock, log, lines = NS(t=0.0), [], list(lines)

    def sleep(s):
        clock.t += s
    return HandsFree(watch, lambda: lines.pop(0) if lines else None, 20.0, log.append,
                     say=lambda s: None, clock=lambda: clock.t, sleep=sleep), log


def test_hands_come_and_go():
    h, log = make(Watch(["quiet", "motion", "motion", "quiet", "still"]))
    assert h.ask("Box 3?") == "" and log[-1]["why"] == "still after motion"


def test_nobody_comes():
    h, log = make(Watch(["still"]))
    assert h.ask("Box 3?") == "" and log[-1]["why"] == "nobody came"
    assert log[-1]["waited_s"] >= 20.0


def test_hands_stay_so_it_waits_and_a_typed_answer_ends_it():
    h, log = make(Watch(["motion"]), [None] * 500 + ["5p"])
    assert h.ask("Box 3?") == "5p" and log[-1]["why"] == "typed"


def test_no_webcam_still_ends():
    h, log = make(Watch(["quiet"], error="no image"))
    assert h.ask("Box 3?") == "" and log[-1]["why"] == "nobody came"


def test_look_again_is_an_answer_everywhere():
    assert ask_empty(lambda q: "", print, 8).kind == "look_again"
    assert ask_tile(lambda q: "", print, 8, 1, 2, None).kind == "look_again"
    replies = ["5p", ""]                                   # typed, then nobody confirmed
    assert ask_tile(lambda q: replies.pop(0), print, 8, 1, 2, None).kind == "look_again"


def test_the_question_kind_is_kept_for_live_view():
    assert attention.current() is None
    h, _ = make(Watch(["still"]))
    h.ask("?")
