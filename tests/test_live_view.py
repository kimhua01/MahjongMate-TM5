"""tools/live_view.py: read-only viewer; red frame, banner and zoomed box while waiting."""
import json
import os

import numpy as np
import pytest

from app import attention
from common import session_layout as sl
from tools import live_view as lv

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG = os.path.join(ROOT, "data", "lab_1207", "webcam", "touch_1.png")


def points():
    with open(os.path.join(ROOT, "data/results/lab_1207/touch_webcam_1207.json")) as fp:
        return json.load(fp)["points_touch"]


def test_not_waiting_shows_the_image_with_green_boxes_only():
    img = np.full((1080, 1920, 3), 128, np.uint8)
    out = lv.render(img, points(), dict(waiting=False), 0.0, 4, [1280, 720])
    assert out.shape == (720, 1280, 3)
    assert (out[5, 5] == 128).all()                   # no red frame
    assert not ((out[..., 2] > 200) & (out[..., 1] < 50)).any()


def test_waiting_draws_frame_banner_and_zoomed_box():
    img = np.full((1080, 1920, 3), 128, np.uint8)
    st = dict(waiting=True, kind="tile", boxes=[15], question="Box 15: 3m or 2m?")
    on = lv.render(img, points(), st, 0.0, 4, [1280, 720])
    off = lv.render(img, points(), st, 0.6, 4, [1280, 720])
    assert tuple(on[715, 640]) == (0, 0, 255)        # flashing frame, on
    assert tuple(off[715, 640]) != (0, 0, 255)       # and off half a second later
    assert tuple(off[60, 640]) == (0, 0, 170) or tuple(off[60, 1200]) == (0, 0, 170)
    # box 15 is on the right: the crop goes to the bottom-left corner
    red = (off[..., 2] == 255) & (off[..., 1] == 0) & (off[..., 0] == 0)
    assert red[300:700, 15:400].any()                 # crop outline, bottom-left
    assert not red[300:700, 1000:1265].any()          # nothing in the far right corner


def test_banner_keeps_the_english_part_and_a_label():
    lines = lv.banner_lines(dict(kind="box_empty", boxes=[4], question="第 4 格空了嗎？ y / n"))
    assert lines[0] == "IS BOX 4 EMPTY?" and lines[-1] == "ANSWER IN TERMINAL 3"
    assert all(ord(c) < 128 for ln in lines for c in ln)


def test_missing_state_or_image_is_shown_not_fatal(tmp_path):
    assert lv.read_state(str(tmp_path / "none.json")) is None
    (tmp_path / "bad.json").write_text("{half", encoding="utf-8")
    assert lv.read_state(str(tmp_path / "bad.json")) is None
    out = lv.render(None, None, None, 0.0, 4, [1280, 720], ["no webcam image yet"])
    assert out.shape[0] > 0


def test_reads_the_state_file_of_the_main_program(tmp_path):
    path = str(tmp_path / "ui_state.json")
    attention.write_state(path, dict(waiting=True, boxes=[3], kind="tile", question="q"))
    assert lv.read_state(path)["boxes"] == [3]


@pytest.mark.skipif(not os.path.exists(IMG), reason="lab image not in this checkout (gitignored)")
def test_dry_run_saves_one_frame_without_a_window(tmp_path):
    sess = str(tmp_path / "s.json")
    d = sl.new_layout([394.18, 616.37], [111.49, 340.20], 24.7)
    d["webcam"] = dict(points_px=[[round(u, 1), round(v, 1)] for u, v in points()],
                       size_px=[1920, 1080])
    sl.save(d, sess, keep_copy=False)
    out = str(tmp_path / "f.png")
    assert lv.main(["--session", sess, "--state", str(tmp_path / "none.json"), "--dry-run",
                    "--image", IMG, "--box", "15", "--frames", "1", "--no-window",
                    "--save", out]) == 0
    assert os.path.getsize(out) > 0


# ---- 12/09 18:46: the red box and the crop show the tile really asked about --------------
def _reader(img):
    from common.config import DEFAULT_PATH, Config
    from vision import face_geometry as fg
    from vision.hand_row import HandRowReader, hand_tile_reader
    cfg = Config.load(DEFAULT_PATH)
    pts = points()
    geo = fg.build([img], pts, 24.7, 24.7)
    return HandRowReader(cfg, pts, [img.shape[1], img.shape[0]], [24.7] * 16,
                         hand_tile_reader(cfg), geo)


def _attention(state_path):
    from common.config import Config
    from robot import dryrun
    return attention.Attention(Config.load(dryrun.DEFAULT_CONFIG), "test", out=lambda s: None,
                               ansi=False, state_path=state_path)


@pytest.mark.skipif(not os.path.exists(IMG), reason="lab image not in this checkout (gitignored)")
def test_red_box_and_crop_follow_the_reader_not_shifted_session_points(tmp_path):
    import cv2
    from vision.tile_reader import face_query
    img = cv2.imread(IMG)
    hand = _reader(img)
    pts = points()
    step = (pts[-1][0] - pts[0][0]) / 16.0
    sess = str(tmp_path / "s.json")                  # stale session file: half a tile off
    d = sl.new_layout([394.18, 616.37], [111.49, 340.20], 24.7)
    d["webcam"] = dict(points_px=[[round(u + step / 2, 1), round(v, 1)] for u, v in pts],
                       size_px=[1920, 1080])
    sl.save(d, sess, keep_copy=False)
    state_path = str(tmp_path / "ui_state.json")
    attention.install(_attention(state_path))
    seen = {}

    def answer(prompt):
        seen["state"] = lv.read_state(state_path)
        out = str(tmp_path / "frame.png")
        assert lv.main(["--session", sess, "--state", state_path, "--dry-run", "--image", IMG,
                        "--frames", "1", "--no-window", "--save", out]) == 0
        seen["frame"] = cv2.imread(out)
        return "1"
    with attention.about([15], "tile", hand.asked_view(img, [15])):
        attention.ask("Box 15: 3m or 2m? ", answer)

    st = seen["state"]
    q = hand.geo.quad(14)
    assert st["waiting"] and st["asked"]["15"]["quad"] == hand.face_quads()[14]
    assert st["faces"] == hand.face_quads()
    crop = cv2.imread(st["asked"]["15"]["crop"])     # the exact crop the reader matched
    r = hand.reader
    assert np.array_equal(crop, face_query(img, q, r.face_size, r.margin, r.border))
    assert r.clf.predict(crop).label == r.read_quad(img, q).label == 2     # 3m, box 15
    # red outline of box 15 in the saved frame: on the reader's quad, not on the session box
    fr = seen["frame"]
    s = lv.fit_scale(1920, 1080, [1280, 720])
    qa = np.asarray(q) * s
    y0, y1 = int(qa[:, 1].min()) + 6, int(qa[:, 1].max()) - 6
    band = fr[y0:y1, fr.shape[1] // 2:fr.shape[1] - 30]     # not the flashing frame
    red = (band[..., 2] == 255) & (band[..., 1] == 0) & (band[..., 0] == 0)
    xs = np.nonzero(red)[1] + fr.shape[1] // 2
    true_x, stale_x = qa[:, 0].mean(), (pts[14][0] + step / 2) * s
    assert abs(xs.mean() - true_x) < 3 and abs(xs.mean() - stale_x) > 15
    # the 4x crop in the corner is the saved crop (box 15 is right: bottom-left corner)
    cw = int(crop.shape[1] * 4 * min(1.0, 0.55 * 720 / (crop.shape[0] * 4),
                                     0.45 * 1280 / (crop.shape[1] * 4)))
    assert cw > crop.shape[1]


def test_without_program_quads_the_session_points_are_used_and_noted():
    pts = points()
    st = dict(waiting=True, boxes=[15], kind="tile")
    quads, src = lv.box_quads(st, pts)
    assert src == "session file" and len(quads) == 17
    quads, src = lv.box_quads(dict(st, asked={"15": dict(quad=[[0, 0], [1, 0], [1, 1], [0, 1]])}),
                              None)
    assert src == "program" and list(quads) == [15]
    assert lv.box_quads(None, None) == ({}, None)


def test_loop_question_puts_the_current_faces_and_crop_in_the_state(tmp_path):
    from tests.test_check_questions import answers, jitter
    from tests.test_main_loop import DEALER, make
    state_path = str(tmp_path / "ui_state.json")
    attention.install(_attention(state_path))
    loop, scene, arm = make(tmp_path, DEALER)
    seen = []
    ask, _ = answers("")
    loop.ask = attention.asker(lambda p: (seen.append(lv.read_state(state_path)), ask(p))[1])
    jitter(loop, scene, pos=5)
    for _ in range(3):
        loop.step()
    st = seen[0]
    assert st["kind"] == "moving" and st["boxes"] == [5]
    assert st["faces"] == loop.perception.hand.face_quads()
    assert st["asked"]["5"]["quad"] == loop.perception.hand.face_quads()[4]
    assert os.path.exists(st["asked"]["5"]["crop"])


def test_the_robots_tai_is_drawn_large():
    import numpy as np
    from tools import live_view as lv
    img = np.zeros((1080, 1920, 3), np.uint8)
    state = dict(waiting=False, win=dict(total=5, items=[["SELF-DRAWN", 1], ["DRAGON", 4]]))
    out = lv.render(img, None, state, 0.0, 3.0, (1280, 720))
    plain = lv.render(img, None, dict(waiting=False), 0.0, 3.0, (1280, 720))
    assert (out != plain).any(axis=2).mean() > 0.2
