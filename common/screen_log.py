"""Keep a copy of the screen text of one tool run, so it goes into the result file.

12/09: the teammates should not copy screen lines into the record sheet when the
program can save them. `Screen` copies everything printed to stdout / stderr while it is
active (the terminal still shows it as before); the tools put `lines` into their result
JSON in data/lab_MMDD/. What the teammates type at an input() prompt is not in it (the
programs log the values they use themselves). Standard library only; nothing else changes.
"""
from __future__ import annotations

import sys
from typing import List


class _Tee:
    def __init__(self, orig, screen: "Screen"):
        self._orig = orig
        self._screen = screen

    def write(self, s):
        self._screen._add(s)
        return self._orig.write(s)

    def flush(self):
        self._orig.flush()

    def __getattr__(self, name):              # isatty, fileno, encoding ... of the original
        return getattr(self._orig, name)


class Screen:
    """with Screen() as scr: ...  ->  scr.lines (the printed lines, newest last)."""

    def __init__(self, max_lines: int = 5000):
        self.max_lines = max_lines
        self._done: List[str] = []
        self._part = ""
        self._old = None

    def _add(self, s: str) -> None:
        text = self._part + str(s)
        parts = text.split("\n")
        self._part = parts.pop()
        self._done.extend(parts)
        if len(self._done) > self.max_lines:
            del self._done[:len(self._done) - self.max_lines]

    @property
    def lines(self) -> List[str]:
        return self._done + ([self._part] if self._part else [])

    def __enter__(self) -> "Screen":
        self._old = (sys.stdout, sys.stderr)
        sys.stdout, sys.stderr = _Tee(sys.stdout, self), _Tee(sys.stderr, self)
        return self

    def __exit__(self, *exc) -> bool:
        sys.stdout, sys.stderr = self._old
        return False
