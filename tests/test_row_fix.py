"""12/16: slightly moved or tilted tiles must not stop the game. Real 12/15 TM looks;
a moved tile is made by shifting the pixels of one tile of such an image."""
import copy
import glob
import math
import os

import cv2
import numpy as np
import pytest

from app import row_camera as rcm
from common import session_layout as sl
from common.config import DEFAULT_PATH, Config
from robot.actions import Actions
from robot.arm import FakeArm
from robot.positions import SessionLayoutPositions
from vision import row_locate as rl
from vision import stillness
from vision.center_camera import FileFrames

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAM = os.path.join(ROOT, "data", "lab_1215", "camera")
WEB = os.path.join(ROOT, "data", "lab_1215", "webcam")
CFG = Config.load(DEFAULT_PATH)
STOPPED = os.path.join(CAM, "game_top_161716.jpg")           # game_161540: ConfigError 23.66
need = pytest.mark.skipif(not os.path.exists(STOPPED), reason="12/15 lab images not here")
CAL, LIM = rcm.load_calib(CFG), rcm.free_cfg(CFG)
TOL = rl.pair_tolerance(24.7, 18.0, 0.58)


def locate(img):
    return rl.locate_with_scale(img, CAL, 24.7, 19.3, 32.8, LIM, fixed=True)[0]


def moved(img, slot, along=0.0, across=0.0):
    """The image with the tile of `slot` (an empty slot beyond it) moved [mm]."""
    res = locate(img)
    d = np.asarray(res.info["dir_st"])
    n = np.array([-d[1], d[0]])
    c = np.asarray(res.centres_st[slot - 1])
    px = lambda p: CAL.top_to_image([CAL.nadir_st + (np.asarray(p) - CAL.nadir_st       # noqa: E731
                                     - np.asarray(CAL.post_d)) / CAL.post_f], 32.8)[0]
    step = px(c + along * d + across * n) - px(c)
    box = np.array([px(c + a * 12.5 * d + b * n) for a, b in ((-1, -13), (1, -13), (1, 22), (-1, 22))])
    mask = np.zeros(img.shape[:2], np.uint8)
    cv2.fillConvexPoly(mask, np.round(box).astype(np.int32), 255)
    M = np.float32([[1, 0, step[0]], [0, 1, step[1]]])
    size = (img.shape[1], img.shape[0])
    out = img.copy()
    out[mask > 0] = np.median(img[-200:].reshape(-1, 3), axis=0)
    sh, ms = cv2.warpAffine(img, M, size), cv2.warpAffine(mask, M, size)
    out[ms > 0] = sh[ms > 0]
    return out


def test_tolerance_comes_from_the_gripper():
    assert TOL == pytest.approx((24.7 - 18.0) / 2 - 0.58 - 0.5)                 # 2.27 mm
    assert rl.pair_tolerance(24.7, 24.0, 0.58) == 0.5


@need
def test_the_look_that_stopped_game_161540_now_passes():
    res = locate(cv2.imread(STOPPED))
    assert res.standing() == [1, 2, 3, 4, 5, 6, 7, 9, 10, 12, 15, 16, 17]
    assert rl.check_quality(res, LIM, 24.7) == [] and rl.pair_problems(res, 24.7, TOL) == []
    res.info["pair_tol"] = TOL
    act = Actions(FakeArm(CFG, echo=False), CFG,
                  positions=rcm.CameraPositions(res, None, "test"))
    assert act.standing == res.standing()
    xy = [list(q) for q in res.centres_xy]                   # the estimated centres of 11, 13, 14
    xy[10] = [xy[9][0] + 1.0, xy[9][1]]                      # say nothing: only standing pairs
    act.set_positions(rcm.CameraPositions(copy.copy(res), None, "same"))


@need
def test_all_1215_looks_pass_the_pair_rule():
    files = sorted(glob.glob(os.path.join(CAM, "game_top_*.jpg")))
    assert len(files) == 51
    asks = []
    for f in files:
        res = locate(cv2.imread(f))
        assert rl.pair_problems(res, 24.7, TOL) == [], f
        if rl.check_quality(res, LIM, 24.7):
            asks.append(os.path.basename(f)[9:15])
    # game_171922 (its 3 looks were refused that day too: row too far): tile 9 stands 3 mm out
    assert set(asks) <= {"171936", "171941", "171946"}


@need
@pytest.mark.parametrize("along, across, asks", [(1.5, 0, False), (3.0, 0, True), (0, 1.5, False),
                                                 (0, 4.5, True), (0, -4.5, True)])
def test_a_moved_end_tile(along, across, asks):
    """Slot 17 beside 15-16 (game_161540), moved along the row (gap) or off the line."""
    res = locate(moved(cv2.imread(STOPPED), 17, along, across))
    probs = rl.check_quality(res, LIM, 24.7) + [t for _, t in rl.pair_problems(res, 24.7, TOL)]
    assert bool(probs) == asks, probs
    if asks:
        assert rcm.fixable(probs)


@need
@pytest.mark.parametrize("mm", [-4.0, 4.0])
def test_an_isolated_drawn_tile_is_gripped_at_its_own_centre(mm):
    """A drawn tile in a slot with empty slots beside it, 4 mm off: no seam, so its centre comes
    from its own edges (the comb would stay at the old place)."""
    img = cv2.imread(os.path.join(CAM, "game_top_163238.jpg"))       # 17 alone
    a, b = locate(img), locate(moved(img, 17, along=mm))
    d = np.asarray(a.info["dir_st"])
    shift = float((np.asarray(b.centres_st[16]) - np.asarray(a.centres_st[16])) @ d)
    assert shift == pytest.approx(mm, abs=0.5)
    assert b.standing() == a.standing()


def test_message_names_the_slots_that_should_stand():
    class R:
        info = dict(pair_problems=[(9, "")])
    msg, slots = rcm.fix_message(R, ["slots 8 and 9 are 28.0 mm apart (tile 24.7 +- 2.3)",
                                     "TM camera sees tiles at 1-9, expected 1-10"])
    assert slots == [9] and "第 9 格" in msg and "第 1-10 格" in msg


# ---- stillness -------------------------------------------------------------------------------
def points():
    import json
    return json.load(open(os.path.join(ROOT, "data", "lab_1215", "session_layout_102432.json"),
                          encoding="utf-8"))["webcam"]["points_px"]


@need
def test_hands_at_the_row_and_people_behind_it():
    im = lambda n: cv2.imread(os.path.join(WEB, "check_game_%s.jpg" % n))       # noqa: E731
    st = [1, 2, 5, 6, 7, 8, 9, 10, 11, 12, 15, 16, 17]
    hands = stillness.face_change(im("105028_65_3"), im("105028_65_4"), points(), st)[0]
    quiet = stillness.face_change(im("105028_66_3"), im("105028_66_4"), points(), st)[0]
    assert hands > 0.5 and quiet < LIM["still_max_frac"]


class Table:
    """Webcam + clock for RowCamera: `hands` = [(from, to), ...] seconds with motion."""

    def __init__(self, hands=()):
        self.t, self.hands, self.n = 0.0, list(hands), 0
        self.lines = []

    def clock(self):
        return self.t

    def sleep(self, s):
        self.t += s

    def webcam(self):
        self.t += 0.1
        self.n += 1
        img = np.full((1080, 1920, 3), 120, np.uint8)
        if any(a <= self.t <= b for a, b in self.hands):
            img[:] = 40 if self.n % 2 else 200
        return img

    def poll(self):
        return self.lines.pop(0) if self.lines else None


class Frames(FileFrames):
    """Images, each needs 4 s on the table's clock (as the TM camera)."""

    def __init__(self, images, table):
        self.images, self.table, self.k = list(images), table, 0

    def clock(self):
        return self.table.t

    def frame_after(self, t, timeout):
        self.table.t += 4.0
        img = self.images[min(self.k, len(self.images) - 1)]
        self.k += 1
        return img, 4.0, None


def camera(images, table, tmp_path):
    said = []
    rc = rcm.RowCamera(CFG, FakeArm(CFG, echo=False), Frames(images, table), say=said.append,
                       folder=str(tmp_path), session=dict(webcam=dict(points_px=points())),
                       webcam=table.webcam, poll=table.poll, sleep=table.sleep,
                       clock=table.clock)
    log = []
    rc.log = rc.watch.log = log.append
    return rc, said, log


@need
def test_crooked_tile_waits_for_the_hands_then_looks_again_without_enter(tmp_path):
    good = cv2.imread(STOPPED)
    bad = moved(good, 17, across=4.5)
    tab = Table(hands=[(10.0, 14.0)])
    rc, said, log = camera([bad, good], tab, tmp_path)
    res = rc.look(expected=locate(good).standing())
    assert res.count() == 13
    assert any("第 17 格的牌歪了或沒貼緊，請扶正、推緊" in s for s in said)
    re = [e for e in log if e.get("event") == "row_relook"]
    assert [e["why"] for e in re] == ["still after motion"]
    assert 14.0 + 2.0 + 4.0 <= tab.t <= 14.0 + 2.0 + 4.0 + 1.5     # hands gone + still_s + look


@need
def test_no_stop_after_three_looks_only_q(tmp_path):
    bad = moved(cv2.imread(STOPPED), 17, across=4.5)
    tab = Table()
    rc, said, log = camera([bad], tab, tmp_path)
    real = rc.poll
    rc.poll = lambda: "q" if rc.source.k >= 6 else real()
    with pytest.raises(rcm.CameraStop, match="stopped with q"):
        rc.look()
    assert rc.source.k == 6 and all(e["why"] == "nobody came" for e in log
                                    if e.get("event") == "row_relook")


@need
def test_enter_looks_at_once_and_other_lines_are_refused(tmp_path):
    good = cv2.imread(STOPPED)
    tab = Table()
    rc, said, log = camera([moved(good, 17, across=4.5), good], tab, tmp_path)
    tab.lines = ["4m a\n", "\n"]
    rc.look()
    assert tab.t < 10 and any("4m a" in s for s in said)


@need
def test_a_look_with_hands_in_view_does_not_count(tmp_path):
    good = cv2.imread(STOPPED)
    tab = Table(hands=[(0.0, 6.0)])
    rc, said, log = camera([good], tab, tmp_path)
    rc.look()
    assert rc.source.k == 2 and [e for e in log if e.get("event") == "look_not_counted"]


@need
def test_wrong_slots_still_stop_after_three_looks(tmp_path):
    tab = Table()
    rc, said, log = camera([cv2.imread(STOPPED)], tab, tmp_path)
    with pytest.raises(rcm.CameraStop, match="expected 1-17"):
        rc.look(expected=list(range(1, 18)))
    assert rc.source.k == 3


@need
def test_push_together_also_waits_without_enter(tmp_path):
    """請把牌推緊 (pitch > 1 % too long): hands, still, look again; still too long after somebody
    pushed -> the scale is corrected as a camera change, no stop."""
    good = cv2.imread(os.path.join(CAM, "game_top_104239.jpg"))
    tab = Table(hands=[(8.0, 9.0)])
    rc, said, log = camera([good], tab, tmp_path)
    rc.cal0 = rc.cal0.rescaled(1.02)                              # 2 % too long in every look
    rc.look()
    assert rc.source.k == 2 and any("推緊" in s for s in said)
    assert any(e.get("event") == "camera_scale_change" for e in log)


def test_the_webcam_offset_stops_only_without_a_camera_row():
    """12/16: the TM camera locates the row again before every action."""
    from robot.actions import CheckNeeded
    act = Actions(FakeArm(CFG, echo=False), CFG,
                  positions=SessionLayoutPositions(data=sl.method_b_layout(CFG)))
    with pytest.raises(CheckNeeded):
        act.check_offset(6.0)
    act.measured = True
    act.check_offset(6.0)
    with pytest.raises(CheckNeeded):
        act.check_offset(math.nan)


def test_attention_watch_claps_without_a_thread():
    from app.attention import Attention, Watch
    d = copy.deepcopy(CFG._data)
    cfg = Config(d, "t")
    arm = FakeArm(cfg, echo=False)
    arm.ptp(cfg.get_vector("vision.top.pose", 6))
    now, out = [0.0], []
    a = Attention(cfg, "t", real=False, out=out.append, ansi=False, clock=lambda: now[0])
    a.set_arm(arm)
    w = Watch(a, "第 5 格的牌歪了", [5])
    n = sum("set_io" in s for s in arm.log)
    assert n > 0 and "不用按 Enter" in out[0]
    w.tick()
    assert sum("set_io" in s for s in arm.log) == n
    now[0] = cfg.get("ui.clap_every_s", float) + 0.1
    w.tick()
    assert sum("set_io" in s for s in arm.log) == 2 * n
    w.close()
