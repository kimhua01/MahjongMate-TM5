#!/usr/bin/env python3
"""One game log in about 20 lines (12/14). Nothing moves, nothing is written.

  python3 tools/log_summary.py data/lab_1215/game_103012.jsonl
  python3 tools/log_summary.py data/lab_1215/game_*.jsonl          several logs, one after another

Prints: the start (config, positions, start file or row), every decision of the game, every
arm action with its arm groups and their time, every CHECK / STOP / error / teammate question
(the same message in a row is printed once with xN), and how the game ended.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from typing import List

DECISIONS = {"draw", "own_turn", "discard", "chow", "pong", "win", "self_drawn_win",
             "claim_cancelled", "flower", "flowers_out", "reveal", "game_over"}
PROBLEMS = {("game", "error"), ("loop", "no_snapshot"),
            ("loop", "stopped"), ("driver", "stop_failed"), ("driver", "stop_sent"),
            ("loop", "check"), ("driver", "sct_response")}


AUTO = ("discard_seen", "claimed_tile_taken", "seat_unclear", "tile_unclear", "no_image",
        "line_refused")
MELD = ("meld_seen", "meld_not_read")


def _short(text, n=110) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[:n - 3] + "..."


def load(path: str) -> List[dict]:
    out = []
    with open(path, encoding="utf-8") as fp:
        for line in fp:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except ValueError:
                    out.append(dict(t=None, source="?", event="bad_line", text=line[:80]))
    return out


def describe(e: dict) -> str:
    src, ev = e.get("source"), e.get("event")
    if src == "game":
        if ev == "discard_seen":
            return "seen %s from %s -> %s" % (e.get("tile"), e.get("seat"), e.get("decision"))
        if ev == "error":
            return "CHECK %s" % e.get("msg")
        bits = [ev] + ["%s %s" % (k, e[k]) for k in ("tile", "seat", "positions", "position",
                                                     "used", "decision") if k in e]
        if e.get("reason"):
            bits.append("(%s)" % e["reason"])
        return " ".join(str(b) for b in bits)
    if (src, ev) == ("loop", "game_check"):
        return "CHECK kind %s" % e.get("kind")
    if (src, ev) == ("loop", "no_snapshot"):
        return "CHECK no snapshot: %s" % "; ".join(e.get("problems", []))
    if (src, ev) == ("loop", "stopped"):
        return "STOPPED: %s" % e.get("error")
    if src == "driver" and ev in ("stop_failed", "stop_sent"):
        return "%s (%s) %s" % (ev, e.get("why"), e.get("error", ""))
    if src == "driver" and ev == "sct_response":
        return "robot reply: %s" % e.get("text")
    if src == "teammate":
        return "teammate %s: %s" % (ev, e.get("answer", e.get("result", "")))
    return "%s %s" % (src, ev)


def summary(events: List[dict]) -> List[str]:
    out: List[str] = []
    last, count = None, 0

    def emit(t, text):
        nonlocal last, count
        key = text
        if key == last:
            count += 1
            out[-1] = "%s  x%d" % (out[-1].split("  x")[0], count)
            return
        last, count = key, 1
        out.append("%7s  %s" % ("" if t is None else "%.1f" % t, _short(text)))

    groups, group_s = 0, 0.0
    end, gap, keys = None, None, None
    for e in events:
        src, ev, t = e.get("source"), e.get("event"), e.get("t")
        if (src, ev) == ("loop", "start"):
            emit(t, "start: %s | %s" % (e.get("config"), e.get("positions", "")))
        elif (src, ev) == ("loop", "start_state"):
            emit(t, "start state %s: melds %s, next draw -> %s, phase %s"
                 % (os.path.basename(str(e.get("file"))), e.get("melds"),
                    e.get("draw_position"), e.get("phase")))
        elif (src, ev) == ("loop", "banner"):
            for line in e.get("lines", []):
                emit(t, line)
        elif src == "auto_center" and ev in AUTO:
            emit(t, "TM camera %s %s" % (ev, e.get("line") or e.get("tile") or e.get("message")
                                         or ""))
        elif src == "auto_center" and ev in MELD:
            emit(t, "TM camera %s: taken %s, read %s at %s, counted before: %s, added now: %s%s"
                 % (ev, e.get("taken"), " ".join(e.get("read", [])) or "-", e.get("seat", "-"),
                    e.get("counted") or "no", " ".join(e.get("tiles", [])) or "nothing",
                    " (%s)" % e["reason"] if e.get("reason") else ""))
        elif (src, ev) == ("loop", "question_closed"):
            emit(t, "question ended by itself or typed: %s (%s)" % (e.get("question"),
                                                                    e.get("why")))
        elif (src, ev) == ("loop", "keyboard"):
            keys = e
        elif (src, ev) == ("loop", "row"):
            emit(t, "row: %s" % e.get("row"))
        elif (src, ev) == ("driver", "arrived"):
            groups += 1
            group_s += float(e.get("seconds", 0.0))
            if e.get("max_gap_s") is not None:
                gap = max(gap or 0.0, float(e["max_gap_s"]))
        elif (src, ev) == ("loop", "action"):
            emit(t, "ARM %s %s %s: %d groups, %.1f s moving%s"
                 % (e.get("kind"), e.get("positions"), "done" if e.get("done", True) else
                    "NOT done", groups, group_s,
                    "" if e.get("done", True) else " (%s)" % e.get("why")))
            groups, group_s = 0, 0.0
        elif src == "game" and (ev in DECISIONS or ev in ("discard_seen", "error")):
            emit(t, describe(e))
        elif (src, ev) in PROBLEMS or src == "teammate" and ev.startswith("question"):
            emit(t, describe(e))
        elif (src, ev) == ("camera", "look") and e.get("problems"):
            emit(t, "TM look: %s" % "; ".join(e["problems"]))
        elif (src, ev) == ("teammate", "typed_discard"):
            emit(t, "typed %s -> %s %s" % ((e.get("exchanges") or [{}])[0].get("reply"),
                                          e.get("result"), e.get("why", "")))
        elif (src, ev) == ("loop", "end"):
            end = e
    if groups:
        emit(None, "arm moves after the last action: %d groups, %.1f s" % (groups, group_s))
    if gap is not None:
        emit(None, "largest FeedbackState gap in an arrival wait: %.3f s (stop limit "
             "robot.feedback_stall_s)" % gap)
    if keys is not None:
        emit(None, "YES 以後的鍵盤輸入：%d 次 %s" % (keys.get("count", 0), keys.get("lines") or ""))
    if end is not None:
        emit(end.get("t"), "END phase %s: %s" % (end.get("phase"), end.get("status")))
    else:
        emit(None, "END: no end line (the program was killed or is still running)")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="+")
    args = ap.parse_args(argv)
    paths = [p for a in args.logs for p in (sorted(glob.glob(a)) or [a])]
    for p in paths:
        if not os.path.exists(p):
            print("no such file: %s" % p, file=sys.stderr)
            return 1
        print("== %s" % p)
        for line in summary(load(p)):
            print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
