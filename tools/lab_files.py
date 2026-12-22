"""Find the files of one lab session folder (data/lab_MMDD/) as the lab procedure saves them.

Folder layout (bring-back zip lab_MMDD.zip, unzipped into data/):
  report.txt                    record sheet (cp -n report_template.txt ...), lines
                                "key（hint）：value"
  session_layout_HHMMSS.json    copies written by tools/session_setup.py (teach, check,
                                columns, reuse); the one from `columns` has webcam points
  lab_values_HHMMSS.json        copies written by tools/pick_test.py set
  webcam/<name>.png             tools/webcam_grab.py grab --out .../webcam --name <name>
  camera/<name>.png             tools/pick_test.py snap --name <name>
Laptop only; nothing moves.
"""
from __future__ import annotations

import glob
import json
import os
import re


class LabFileError(Exception):
    """A file the lab procedure should have produced is missing or unreadable."""


def newest_session(lab: str, need_webcam: bool = False) -> str:
    """Newest session_layout_*.json of the folder (with webcam points if asked)."""
    files = sorted(glob.glob(os.path.join(lab, "session_layout_*.json")))
    if need_webcam:
        keep = []
        for f in files:
            with open(f, encoding="utf-8") as fp:
                if (json.load(fp) or {}).get("webcam"):
                    keep.append(f)
        files = keep
    if not files:
        raise LabFileError("no session_layout_*.json%s in %s (tools/session_setup.py %s)"
                           % (" with webcam points" if need_webcam else "", lab,
                              "columns" if need_webcam else "teach"))
    return files[-1]


def report_value(lab: str, key: str) -> str:
    """The value after `key（...）：` (full-width or ASCII colon) in <lab>/report.txt."""
    path = os.path.join(lab, "report.txt")
    if not os.path.exists(path):
        raise LabFileError("%s not found" % path)
    with open(path, encoding="utf-8") as fp:
        for line in fp:
            m = re.match(r"^\s*%s(?:（[^）]*）|\([^)]*\))?\s*[：:]\s*(.*)$" % re.escape(key), line)
            if m:
                return m.group(1).strip()
    raise LabFileError("%s: no line %s" % (path, key))


def need(path: str) -> str:
    if not os.path.isfile(path):
        raise LabFileError("%s not found" % path)
    return path


def webcam(lab: str, name: str) -> str:
    return need(os.path.join(lab, "webcam", name + ".png"))


def camera(lab: str, name: str) -> str:
    return need(os.path.join(lab, "camera", name + ".png"))
