"""Every SendScript id in our code must be letters and digits only.

Lab 12/02: tools/t1_8_queuetag.py sent id "t1_8"; the TM driver logged CPERR 04
after each Vision_DoJob(job1) and the ROS reply still said ok=True. Expression
Editor and Listen Node manual, CPERR table: code 04 belongs to the TMSCT Script ID.
"""
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]
FOLDERS = ("app", "common", "robot", "tools", "vision", "mahjong", "ros2_pkg")
ID_RE = re.compile(r"""\.id\s*=\s*(['"])(.*?)\1""")


def _script_ids():
    found = []
    for folder in FOLDERS:
        for path in sorted((ROOT / folder).rglob("*.py")):
            for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                for m in ID_RE.finditer(line):
                    found.append((path.relative_to(ROOT).as_posix(), n, m.group(2)))
    return found


def test_known_script_ids_are_found():
    files = {f for f, _, _ in _script_ids()}
    assert "tools/t1_8_queuetag.py" in files
    assert "robot/tm5.py" in files


def test_every_script_id_is_alphanumeric():
    bad = [(f, n, v) for f, n, v in _script_ids() if not (v.isascii() and v.isalnum())]
    assert not bad, "SendScript id must be letters and digits only: %r" % bad


def test_queuetag_tool_uses_t18():
    ids = [v for f, _, v in _script_ids() if f == "tools/t1_8_queuetag.py"]
    assert ids == ["t18"]
