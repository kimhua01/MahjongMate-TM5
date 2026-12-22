"""12/17 00:50: tools/meld_check.py on the 10 layouts. The photos are
the real table of 12/15 with pasted tiles (7 real faces, the rest webcam templates); real melds
come on 12/17."""
import glob
import json
import os
import sys
import types
from types import SimpleNamespace as NS

import cv2
import numpy as np
import pytest

from common import session_layout as sl
from common.config import DEFAULT_PATH, Config
from tests.test_meld_zone import W, lay
from tools import meld_check as mc
from tools import pick_test, t1_8_queuetag, tm_table
from vision.tm_discard import DiscardDetector

pytestmark = pytest.mark.skipif(not tm_table.available(), reason="12/15 images not here")
FLOWERS = os.path.join(mc.HERE, "vision", "templates", "webcam_flowers_1214", "*.png")
SIDEWAYS = object()


@pytest.fixture(scope="module")
def world():
    cfg = tm_table.lab_config(Config.load(DEFAULT_PATH))
    det = DiscardDetector(cfg)
    return cfg, det, tm_table.TmTable(cfg, det)


def flower(table):
    out = table.face("C").copy()
    t = cv2.imread(sorted(glob.glob(FLOWERS))[0])
    out[19:118, 14:89] = cv2.resize(t, (75, 99), interpolation=cv2.INTER_AREA)
    return out


def photos(table, change=None):
    """Layout -> image. `change`: {name: tiles} to lay something else."""
    c = dict(dict(m1=["C"] * 3, m2=["4m", "5m", "6m"], m3=["5s"] * 3, m4=["1p", "2p", "3p"],
                  d="E"), **(change or {}))
    f = lambda ts: [table.face(t) for t in ts]                                # noqa: E731
    table.tiles = []
    out = {0: table.image()}

    def build(n):
        img = table.base.copy()
        table.tiles = []
        if n in (6, 7, 8, 9):
            table.put(c["d"], "A")
            img = table.image()
        if n == 9:
            return img
        img = lay(img, f(c["m1"]), "A", 1000, gap=41 if n >= 7 else 0)        # 41 px = 1 cm
        if n >= 2:
            img = lay(img, f(c["m2"]), "L", 1300)
        if n >= 3 and n < 8:
            img = lay(img, f(c["m3"]), "R", 1400)
        if n == 8:                                        # the middle tile turned by 90 degrees
            a, b, d = f(c["m3"])
            img = lay(img, [a], "R", 1400)
            img = lay(img, [cv2.rotate(b, cv2.ROTATE_90_CLOCKWISE)], "R", 1400 + W)
            img = lay(img, [d], "R", 1400 + W + 137)
        if n >= 4:
            img = lay(img, f(c["m4"]), "A", 1000 + 3 * W)
        if n >= 5:
            img = lay(img, [flower(table)], "L", 1300 - W)
        return img
    out.update({n: build(n) for n in range(1, 10)})
    table.tiles = []
    return out


@pytest.fixture
def lab(world, tmp_path, monkeypatch):
    cfg, det, table = world
    monkeypatch.setattr(sl, "DATA_ROOT", str(tmp_path / "data"))
    conf = tmp_path / "config.json"
    conf.write_text(json.dumps(cfg._data), encoding="utf-8")
    common = ["--config", str(conf), "--lab-values", str(tmp_path / "none.json")]
    count = [0]

    def run(what, img=None, *flags):
        files = []
        if img is not None:
            count[0] += 1
            files = ["--files"]
            for c in "ab":
                noise = np.random.default_rng(count[0] * 2 + ord(c)).normal(0, 2, img.shape)
                files.append(str(tmp_path / ("p%d%s.png" % (count[0], c))))
                cv2.imwrite(files[-1], np.clip(img + noise, 0, 255).astype(np.uint8))
        return mc.main([what] + list(flags) + files + common, det=det)
    return run, table


def test_ten_layouts_pass(lab, capsys):
    run, table = lab
    codes = [run("%02d" % n, img) for n, img in sorted(photos(table).items())]
    out = capsys.readouterr().out
    assert codes == [0] * 10
    assert "MELD ZONES PASS: 讀錯 0，牌組當成丟牌 0，丟牌當成牌組 0；牌組讀對 4 / 4" in out
    assert "丟牌讀對 2 / 2" in out and out.count("MELD ZONES") == 1
    assert all("擺法 %02d 結果：OK" % n in out for n in range(8))
    assert "擺法 08 結果：沒讀到（這個擺法沒讀到沒關係）" in out
    assert run("result") == 0


@pytest.mark.parametrize("change,bad", [
    (dict(m1=["F"] * 3), 1),                              # 發發發 instead of 中中中
    (dict(m3=["5s", "5s", "C"]), 3), (dict(m2=["7m"] * 3), 2), (dict(d="9m"), 6)])
def test_one_wrong_read_fails(lab, capsys, change, bad):
    run, table = lab
    for n, img in sorted(photos(table, change).items()):
        run("%02d" % n, img)
    out = capsys.readouterr().out
    assert "擺法 %02d 結果：讀錯" % bad in out and "MELD ZONES FAIL: 讀錯" in out
    assert "讀錯 0" not in out


def test_misplaced_tiles_can_be_laid_again(lab, capsys):
    run, table = lab
    good, wrong = photos(table), photos(table, dict(m3=["C"] * 3))
    for n in range(3):
        assert run("%02d" % n, good[n]) == 0
    assert run("03", wrong[3]) == 0
    for n in range(3, 10):
        code = run("%02d" % n, good[n], *(["--misplaced"] if n == 3 else []))
    assert code == 0 and "MELD ZONES PASS" in capsys.readouterr().out


def test_a_wrong_read_stays_when_the_layout_is_only_repeated(lab, capsys):
    run, table = lab
    good, wrong = photos(table), photos(table, dict(m3=["C"] * 3))
    for n in range(3):
        run("%02d" % n, good[n])
    run("03", wrong[3])
    for n in range(3, 10):
        code = run("%02d" % n, good[n])
    assert code == 3 and "MELD ZONES FAIL: 讀錯 2" in capsys.readouterr().out


def test_the_order_and_the_walls_are_checked(lab, capsys):
    run, table = lab
    img = photos(table)
    assert run("01", img[1]) == 1 and "擺法 00" in capsys.readouterr().err
    assert run("00", np.zeros_like(img[0])) == 1 and "牌牆" in capsys.readouterr().err
    assert run("00", img[0]) == 0 and run("02", img[2]) == 1
    assert "接下來是 01" in capsys.readouterr().err
    assert run("result") == 3
    assert "還沒做：01 02 03 04 05 06 07 08 09" in capsys.readouterr().out


def test_verdict_criteria():
    ok = lambda n, **k: dict(dict(layout=n, errors=[], right=True), **k)       # noqa: E731
    rows = [ok(n) for n in range(10)]
    assert mc.verdict(rows)[0]
    miss = lambda *ns: [dict(r, right=r["layout"] not in ns) for r in rows]    # noqa: E731
    assert mc.verdict(miss(7, 8))[0] and mc.verdict(miss(4))[0]
    assert not mc.verdict(miss(1))[0] and not mc.verdict(miss(3, 4))[0]
    assert not mc.verdict(miss(6))[0] and not mc.verdict(rows[:9])[0]
    for kind in mc.KINDS:
        bad = rows[:5] + [ok(5, errors=[dict(kind=kind)], right=False)] + rows[6:]
        assert not mc.verdict(bad)[0]
    assert all(len(r) == 2 for r in (v.meld or v.discard or (0, 0) for v in mc.LAYOUTS))


def test_meld_and_discard_mixups_are_named():
    v = dict(meld=None, meld_why="", discard=None, discard_why="", scores=[])
    flower_as_discard = mc.judge(5, [v, dict(v, discard=("left", ["C"]))])
    assert [e["kind"] for e in flower_as_discard["errors"]] == ["meld_as_discard"]
    d = dict(v, discard=("across", ["E"]))
    assert mc.judge(6, [d, d]) == dict(errors=[], right=True)
    as_meld = mc.judge(6, [d, dict(d, meld=("across", ["E"] * 3))])
    assert [e["kind"] for e in as_meld["errors"]] == ["discard_as_meld"] and not as_meld["right"]
    seat = dict(v, meld=("left", ["C"] * 3))
    assert [e["kind"] for e in mc.judge(1, [seat, seat])["errors"]] == ["wrong"] * 2


# ---- at the robot: only photos ---------------------------------------------------------------
class FakeRos:
    sent, pose, image, src = [], None, None, None

    def __init__(self, rec, wait_s):
        self.node, self.topics, self.closed = None, {}, False
        FakeRos.last = self

    def send(self, script):
        self.sent.append(script)
        cv2.imwrite(self.src, self.image)
        os.utime(self.src, (2e9, 2e9))                    # newer than the request

    def spin(self, s):
        pass

    def close(self):
        self.closed = True


@pytest.mark.parametrize("off_mm", [0.0, 3.0])
def test_the_robot_path_sends_only_photo_commands(lab, world, tmp_path, monkeypatch, capsys,
                                                  off_mm):
    cfg, det, table = world
    monkeypatch.setattr(t1_8_queuetag, "Ros", FakeRos)
    photo = cfg.get_vector("robot.photo_pose", 6)
    pose = [photo[0] + off_mm] + list(photo[1:])
    state = dict(tool_pose=[v / 1000.0 for v in pose[:3]] + [np.radians(v) for v in pose[3:]])
    monkeypatch.setattr("robot.feedback.make_watch", lambda *a: NS(msg=1, latest=lambda: state))
    monkeypatch.setitem(sys.modules, "rclpy", types.ModuleType("rclpy"))
    FakeRos.sent, FakeRos.image = [], photos(table)[0]
    FakeRos.src = str(tmp_path / "latest.png")
    run, _ = lab
    code = run("00", None, "--image-dir", str(tmp_path))
    assert FakeRos.last.closed
    if off_mm:
        assert code == 1 and FakeRos.sent == [] and (
            "pick_test.py move %.2f" % photo[0]) in capsys.readouterr().err
        return
    assert code == 0 and FakeRos.sent == ["Vision_DoJob(job1)"] * 2
    cam = os.path.join(sl.data_dir(), "camera")
    assert sorted(os.listdir(cam)) == ["meld_00a.png", "meld_00b.png"]
    assert run("00", None, "--image-dir", str(tmp_path)) == 0              # never overwritten
    assert "meld_00a2.png" in os.listdir(cam)


def test_the_tool_has_no_motion_call():
    with open(mc.__file__, encoding="utf-8") as fp:
        code = fp.read().split('"""', 2)[2]
    for word in (".ptp(", ".line(", "PTP(", "Line(", "set_io(", "LabArm", "TM5Arm"):
        assert word not in code, word
    assert pick_test.IMAGE_DIR
