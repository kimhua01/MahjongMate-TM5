"""`app.main --free` (12/17): the webcam reads the 16 start tiles, nothing comes from a file.
Real webcam images of 12/14 and 12/15; tile 17 is covered with the cloth in front of it."""
import copy
import glob
import json
import os
import time

import cv2
import numpy as np
import pytest

from app import free_start as fs
from app import main as app_main
from common import session_layout as sl
from common.config import DEFAULT_PATH, Config
from mahjong.tiles import tile_index as ti
from robot import tm5
from robot.arm import FakeArm
from tools import tm_table
from vision.perception import Confirmed, Observation

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAM = os.path.join(ROOT, "data", "lab_%s", "webcam", "%s")
needs_images = pytest.mark.skipif(not (tm_table.available() and os.path.exists(
    CAM % ("1215", "webcam_setup_raw_212111.jpg"))), reason="lab images not here")
# read by eye from the images (12/17)
ROWS = [("1215", "webcam_setup_raw_212111.jpg", "session_layout_212113.json",
         "1s 1m 1m 5m 2p 6m 3p 4p 3s 3s 4s 5s 5s S N C"),
        ("1215", "webcam_place_raw_220729.jpg", "session_layout_220730.json",
         "1m 1m 5m 6m 2p 3p 4p C 3s 4s 9m 5s 5s P 3p 7m"),
        ("1214", "flowers_180.png", "session_layout_202734.json",
         "1f 2f 3f 4f 5f 6f 7f 8f 3s 4s 5s 5s S N C C")]


def cloth(img, pts, pos, shift=0):
    """`img` without the tile at `pos`, moved `shift` px to the right (the boxes do not fit)."""
    from vision import face_geometry as fg
    q = np.asarray(fg.build([img], pts, 24.73, 24.7).quad(pos - 1), float)
    out = img.copy()
    x0, y0 = (q.min(axis=0) - (1, 45)).astype(int)
    x1, y1 = (q.max(axis=0) + (30, 12)).astype(int)
    h = y1 - y0
    out[y0:y1, x0:x1] = out[y1 + 20:y1 + 20 + h, x0:x1]
    return np.roll(out, shift, axis=1) if shift else out


def lab_row(day, name, session):
    from vision import webcam_find as wf
    img = cv2.imread(CAM % (day, name))
    with open(os.path.join(ROOT, "data", "lab_%s" % day, session), encoding="utf-8") as fp:
        data = json.load(fp)
    return img, wf.find_faces(img)[0], data


def obs(reads, standing=None, problems=(), doubts=()):
    return Observation(sorted(reads) if standing is None else standing, {}, dict(reads),
                       {}, [True], list(problems), {}, None, list(doubts))


class Fake:
    """confirmed() gives the prepared results one after the other."""
    hand = None

    def __init__(self, *results):
        self.results, self.answered = list(results), []

    def confirmed(self, read_positions, known, log=None, answered=None, occupied=None):
        assert list(read_positions) == list(range(1, 17)) and known == [0] * 34
        self.answered.append(answered)
        r = self.results.pop(0)
        return r(answered) if callable(r) else r


HAND = [ti(t) for t in "1m 2m 3m 4p 5p 6p 7s 8s 9s E E S 1f 8f C C".split()]
GOOD = {k: t for k, t in enumerate(HAND, 1)}


def run(*results, replies=()):
    asked, log, replies = [], [], list(replies)
    fake = Fake(*results)

    def ask(q):
        asked.append(q)
        return replies.pop(0) if replies else ""
    row = fs.read_hand(fake, ask, log.append, say=lambda s: None)
    return row, asked, log, fake


def test_a_clear_hand_needs_no_question():
    row, asked, log, _ = run(Confirmed(obs(GOOD), 2, []))
    assert row == HAND + [None] and asked == []
    assert log[-1]["event"] == "free_hand" and log[-1]["row"][12] == "1f"


def test_a_doubtful_box_is_read_again_and_never_guessed():
    d = dict(kind="margin", pos=3, label=ti("3m"), runner_up=ti("2m"))
    bad = Confirmed(None, 4, ["position 3: ..."], [d])
    row, asked, log, _ = run(bad, bad, Confirmed(obs(GOOD), 2, []))
    assert row == HAND + [None] and len(asked) == 2 and "Box 3" in asked[0]
    assert [e["boxes"] for e in log if e.get("event") == "free_start_check"] == [[3], [3]]


def test_a_typed_answer_is_used_for_its_box_only():
    d = dict(kind="margin", pos=3, label=ti("2m"), runner_up=ti("3m"))

    def second(answered):
        assert answered == {3: ti("3m")}
        return Confirmed(obs({**GOOD, **answered}), 2, [])
    row, asked, log, _ = run(Confirmed(None, 4, ["p"], [d]), second, replies=["3"])
    assert row[2] == ti("3m") and log[-1]["by_hand"] == [3]


@pytest.mark.parametrize("standing,word", [
    ([k for k in range(1, 17) if k != 5], "第 5 格"), (list(range(1, 18)), "第 17 格")])
def test_wrong_number_of_tiles(standing, word):
    reads = {k: t for k, t in GOOD.items() if k in standing}
    row, asked, _, _ = run(Confirmed(obs(reads, standing), 2, []), Confirmed(obs(GOOD), 2, []))
    assert row == HAND + [None] and len(asked) == 1 and word in asked[0]


def test_the_same_flower_twice_is_doubtful():
    twice = dict(GOOD)
    twice[5] = ti("1f")
    row, asked, _, _ = run(Confirmed(obs(twice), 2, []), Confirmed(obs(GOOD), 2, []))
    assert row == HAND + [None] and len(asked) == 1 and "Box 5" in asked[0]


def test_q_stops():
    with pytest.raises(fs.FreeStartQuit):
        run(Confirmed(obs(GOOD, list(range(1, 18))), 2, []), replies=["q"])


def test_free_and_a_scenario_file_exclude_each_other(capsys, tmp_path, monkeypatch):
    monkeypatch.setattr(sl, "DATA_ROOT", str(tmp_path))
    assert app_main.main(["--dry-run", "--free", "--draw-position", "3"], ask=lambda q="": "") == 1
    assert "--free reads the hand itself" in capsys.readouterr().err


# ---- the stricter reader on real images ---------------------------------------------------------
@needs_images
def test_the_9p_of_12_02_is_doubtful_not_6p():
    """The only accepted wrong webcam read in the saved labelled rows."""
    from mahjong.tiles import tile_name
    from vision import face_geometry as fg
    from vision.checked_reader import CheckedReader
    from vision.hand_row import hand_tile_reader
    with open(os.path.join(ROOT, "data", "lab_1202", "session_layout_210807.json")) as fp:
        pts = json.load(fp)["webcam"]["points_px"]
    img = cv2.imread(CAM % ("1202", "labels_B.png"))
    quad = fg.build([img], pts, 24.73, 35.8).quad(0)
    base = hand_tile_reader(Config.load(DEFAULT_PATH))
    old, new = base.read_quad(img, quad), CheckedReader(base, 14).read_quad(img, quad)
    assert (tile_name(old.label), old.accepted) == ("6p", True)      # truth: 9p
    assert not new.accepted


# ---- the real part of app.main with a fake driver -----------------------------------------------
class Frames:
    def __init__(self, image):
        self.image, self.clock = image, time.monotonic

    def frame_after(self, t_request, timeout_s):
        return self.image(), 0.1, None


class Lab:
    def __init__(self, cfg, image):
        from vision.tm_discard import DiscardDetector
        lab = tm_table.lab_config(cfg)
        self.table = tm_table.TmTable(lab, DiscardDetector(lab))
        self.row = image
        self.webcam, self.tm = Frames(lambda: self.row), Frames(self.table.image)

    def image_source(self, topic):
        return self.webcam

    def watch_feedback(self, topic):
        return None

    def spin(self, s):
        pass

    def close(self):
        pass


@needs_images
@pytest.mark.parametrize("k", range(len(ROWS)))
def test_the_real_run_reads_a_shuffled_hand(k, tmp_path, monkeypatch, capsys):
    """YES, then nothing typed. The whole row stands 40 px (half a tile) beside the boxes of the
    session file: the faces are found again."""
    day, name, session, truth = ROWS[k]
    setups = []                     # edge1-free: Edge1's AutoSetup needs the robot; checked apart
    monkeypatch.setattr(app_main, "setup_before_game",
                        lambda args, start, log, free=False: setups.append(free) or True)
    img, pts, data = lab_row(day, name, session)
    base = copy.deepcopy(Config.load(DEFAULT_PATH)._data)
    base["layout"]["source"] = "coordinates"
    base["vision"]["hand_camera"]["source"] = "ros"
    base["vision"]["top"]["free"].update(relook_after_s=1.0, still_s=0.3)
    d = tm_table.lab_config(Config(base, "x"))._data
    path, sess = tmp_path / "config.json", tmp_path / "session.json"
    path.write_text(json.dumps(d), encoding="utf-8")
    data["date"] = data["webcam"]["date"] = time.strftime("%Y-%m-%d")
    sess.write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setattr(sl, "DATA_ROOT", str(tmp_path / "data"))
    lab = Lab(Config(d, "x"), cloth(img, pts, 17, shift=40))
    monkeypatch.setattr(tm5, "TmDriver", lambda **k: lab)
    monkeypatch.setattr(tm5, "TM5Arm", lambda cfg, drv: FakeArm(cfg, echo=False))
    monkeypatch.setattr("robot.feedback.start_check", lambda *a, **k: None)
    monkeypatch.setattr(app_main, "make_center_source", lambda cfg, drv: lab.tm)
    asked = []
    code = app_main.main(["--config", str(path), "--session", str(sess), "--lab-values",
                          str(tmp_path / "none.json"), "--free", "--steps", "1"],
                         ask=lambda q="": asked.append(q) or "YES", poll=lambda: None)
    out = capsys.readouterr()
    assert code == 0, out.err + out.out[-2000:]
    assert setups == [True]                                         # edge1-free
    assert asked == ["Type YES to start: "]
    assert "free start   : on" in out.out and "flowers      : on" in out.out
    log = glob.glob(str(tmp_path / "data" / "**" / "game_*.jsonl"), recursive=True)[0]
    ev = [json.loads(x) for x in open(log, encoding="utf-8")]
    hand = [e for e in ev if e.get("event") == "free_hand"]
    assert [" ".join(e["row"][:16]) for e in hand] == [truth] and hand[0]["by_hand"] == []
    assert [e["ok"] for e in ev if e.get("event") == "free_refind"][-1]
    assert [e["row"] for e in ev if e.get("event") == "row"] == [truth + " -"]
    kinds = [e["kind"] for e in ev if e.get("event") == "action"]
    assert kinds == (["flower"] if "1f" in truth else [])


def test_edge1_autosetup_asks_for_16_tiles_with_free(monkeypatch, capsys, tmp_path):
    """edge1-free: AutoSetup before the game with --free = 16 tiles, slot 17 empty (--count 16)."""
    import subprocess, types
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda cmd: calls.append(cmd) or types.SimpleNamespace(returncode=1))
    args = types.SimpleNamespace(row=None, session=str(tmp_path / "session_layout.json"),
                                 config="c.json", lab_values="l.json")
    log = types.SimpleNamespace(write=lambda d: None)
    assert app_main.setup_before_game(args, None, log, free=True) is False
    assert calls[0][-2:] == ["--count", "16"] and "第 17 格留空" in capsys.readouterr().out
    assert app_main.setup_before_game(args, None, log) is False         # Edge1 as is: no --count
    assert calls[1][-1] == "setup"
