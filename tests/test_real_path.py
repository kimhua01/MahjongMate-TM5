"""12/16: the part of app.main that runs only with the real robot (YES, the driver, the
hands-free questions, the keyboard count), driven with a fake driver. Webcam: a real image of
12/15 21:21. TM camera: the real 12/15 table with pasted tiles. Nothing here needs ROS."""
import copy
import glob
import json
import os
import time

import cv2
import numpy as np
import pytest

from app import main as app_main
from common import session_layout as sl
from common.config import DEFAULT_PATH, Config
from robot import tm5
from robot.arm import FakeArm
from tools import tm_table

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LAB = os.path.join(ROOT, "data", "lab_1215")
WEBCAM = os.path.join(LAB, "webcam", "webcam_setup_raw_212111.jpg")
pytestmark = pytest.mark.skipif(not (tm_table.available() and os.path.exists(WEBCAM)),
                                reason="12/15 images not here")
ROW = "1m 1m 5m 6m 2p 3p 4p 3s 3s 4s 5s 5s S N C C -"


class Frames:
    """Both cameras of the fake lab: image(t) decides what is in view."""
    def __init__(self, image):
        self.image, self.clock = image, time.monotonic

    def frame_after(self, t_request, timeout_s):
        return self.image(), 0.1, None


class Lab:
    def __init__(self, cfg, session):
        from vision.face_geometry import FaceGeometry
        from vision.tm_discard import DiscardDetector
        lab = tm_table.lab_config(cfg)
        self.table = tm_table.TmTable(lab, DiscardDetector(lab))
        w = session["webcam"]
        geo = FaceGeometry.from_dict(w["face_geometry"])
        self.img = cv2.imread(WEBCAM)
        self.full = self.without(geo, 17)
        self.hole = self.without(geo, 5, self.full)
        self.row, self.closed = self.full, False
        self.webcam, self.tm = Frames(lambda: self.row), Frames(self.table.image)

    def without(self, geo, pos, img=None):
        """The row with the tile at `pos` covered by the dark cloth in front of it."""
        out = (self.img if img is None else img).copy()
        q = np.asarray(geo.quad(pos - 1), float)
        x0, y0 = (q.min(axis=0) - (4, 45)).astype(int)
        x1, y1 = (q.max(axis=0) + (4, 12)).astype(int)
        h = y1 - y0
        out[y0:y1, x0:x1] = out[y1 + 20:y1 + 20 + h, x0:x1]
        return out

    # the driver
    def image_source(self, topic):
        return self.webcam

    def watch_feedback(self, topic):
        return None

    def spin(self, s):
        pass

    def close(self):
        self.closed = True


@pytest.mark.xfail(run=False, reason="since the Edge 1 version a real run starts with AUTO SETUP, "
                                     "which asks for YES on stdin; this test was written before it")
def test_a_real_run_without_the_keyboard(tmp_path, monkeypatch, capsys):
    base = copy.deepcopy(Config.load(DEFAULT_PATH)._data)
    base["layout"]["source"] = "coordinates"                # the TM row look is not the point
    base["vision"]["hand_camera"]["source"] = "ros"
    base["vision"]["top"]["free"]["relook_after_s"] = 1.0
    base["vision"]["top"]["free"]["still_s"] = 0.3
    d = tm_table.lab_config(Config(base, "x"))._data
    path = tmp_path / "config.json"
    path.write_text(json.dumps(d), encoding="utf-8")
    with open(os.path.join(LAB, "session_layout_212113.json"), encoding="utf-8") as fp:
        session = json.load(fp)
    session["date"] = session["webcam"]["date"] = time.strftime("%Y-%m-%d")
    sess = tmp_path / "session.json"
    sess.write_text(json.dumps(session), encoding="utf-8")
    scen = tmp_path / "scen.json"
    scen.write_text(json.dumps(dict(
        name="real_path", start=dict(row=ROW, draw_position=17),
        needs=dict(center="auto", claims=True, flowers=False, reveal_level="tested"))),
        encoding="utf-8")
    monkeypatch.setattr(sl, "DATA_ROOT", str(tmp_path / "data"))
    lab = Lab(Config(d, "x"), session)
    monkeypatch.setattr(tm5, "TmDriver", lambda **k: lab)
    monkeypatch.setattr(tm5, "TM5Arm", lambda cfg, drv: FakeArm(cfg, echo=False))
    monkeypatch.setattr("robot.feedback.start_check", lambda *a, **k: None)
    monkeypatch.setattr(app_main, "make_center_source", lambda cfg, drv: lab.tm)
    asked, polls = [], [0]

    def poll():
        """Nobody types; the teammates act between the looks."""
        polls[0] += 1
        if polls[0] == 4:
            lab.table.put("9p", "A")                        # 對家 discards: the robot nods
        if polls[0] == 25:
            lab.row = lab.hole                              # a tile fell: CHECK, a question
        if polls[0] == 80:
            lab.row = lab.full
        return None

    code = app_main.main(["--config", str(path), "--session", str(sess), "--lab-values",
                          str(tmp_path / "none.json"), "--start", str(scen), "--steps", "45"],
                         ask=lambda q="": asked.append(q) or "YES", poll=poll)
    out = capsys.readouterr()
    assert code == 0, out.err + out.out[-3000:]
    assert asked == ["Type YES to start: "], asked
    assert out.out.index("center input : auto") < out.out.index("before you type YES".replace(
        "before", "Before"))
    assert "YES 以後的鍵盤輸入：0 次" in out.out and lab.closed
    log = glob.glob(str(tmp_path / "data" / "**" / "game_*.jsonl"), recursive=True)
    ev = [json.loads(x) for x in open(log[0], encoding="utf-8")]
    assert [e["line"] for e in ev if e.get("event") == "discard_seen" and "line" in e] == ["9p A"]
    assert [e["kind"] for e in ev if e.get("event") == "action"] == ["nod"]
    assert [e for e in ev if e.get("event") == "question_closed"]   # it ended by itself
    assert ev[-1]["event"] == "keyboard" and ev[-1]["count"] == 0
