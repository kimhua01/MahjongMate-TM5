"""One-key answer for a doubtful webcam read (app/questions.py):
the question alone, the main loop with FakeArm + synthetic images, and app.main with the
saved 12/03 lab webcam images."""
import copy
import glob
import json
import os

import cv2
import numpy as np
import pytest

from app import main as app_main
from app.loop import GameLog, MainLoop
from app.questions import ask_tile, parse_code, question_text
from common import session_layout as sl
from common.config import Config
from mahjong.game import N_POSITIONS, GameState, Phase
from mahjong.tiles import parse_tiles, tile_index as ti
from robot import dryrun
from robot.arm import FakeArm
from robot.positions import SessionLayoutPositions
from tests import synth
from vision.center_camera import CenterCamera
from vision.hand_camera import HandCamera
from tests.helpers import make_spaced

M2, M3 = ti("2m"), ti("3m")


def scripted(*replies):
    """ask() that returns the replies in order and records the prompts."""
    it = iter(replies)
    prompts = []

    def ask(q):
        prompts.append(q)
        return next(it)
    return ask, prompts


def none_known():
    return [0] * 34


# ---- the question alone ---------------------------------------------------------------
def test_the_question_text_names_box_choices_and_keys():
    q = question_text(17, [M2, M3], M2, "margin")
    assert q.startswith("Box 17: 2m or 3m? Press 2 or 3, then Enter. If it is neither, type the tile "
                        "(e.g. 5p) and press Enter. Press Enter alone to look again.")
    assert "q = quit" in q
    assert "Type 2m or 2p and press Enter." in question_text(5, [M2, ti("2p")], M2, "margin")
    assert "Press E or S, then Enter." in question_text(3, [ti("E"), ti("S")], ti("E"), "margin")


@pytest.mark.parametrize("reply, tile", [("2", "2m"), ("3", "3m")])
def test_answer_2_or_3_is_one_key_without_confirm(reply, tile):
    ask, prompts = scripted(reply)
    a = ask_tile(ask, print, 17, M2, M3, none_known())
    assert a.kind == "tile" and a.tile == ti(tile) and not a.typed and len(prompts) == 1
    assert a.exchanges == [dict(prompt=prompts[0].strip(), reply=reply)]


def test_typed_tile_is_shown_in_chinese_and_needs_y():
    ask, prompts = scripted("5p", "y")
    a = ask_tile(ask, print, 17, M2, M3, none_known())
    assert prompts[1] == "5p = 五筒. Correct? y/n "
    assert a.kind == "tile" and a.tile == ti("5p") and a.typed


def test_n_at_the_confirm_asks_the_question_again_then_enter_alone_looks_again():
    said = []
    ask, prompts = scripted("5p", "n", "", )
    a = ask_tile(ask, said.append, 17, M2, M3, none_known())
    assert a.kind == "look_again" and a.tile is None
    assert prompts[2] == prompts[0] and len(prompts) == 3
    ask, prompts = scripted("E", "x", "Y")              # not y / n -> asked again
    said = []
    a = ask_tile(ask, said.append, 17, M2, M3, none_known())
    assert a.tile == ti("E") and said == ["Press y or n."] and "E = 東" in prompts[1]


@pytest.mark.parametrize("bad", ["5", "0m", "10p", "x", "5z", "1f", "2m3m", "東"])
def test_invalid_code_is_refused_and_asked_again(bad):
    said = []
    ask, prompts = scripted(bad, "3")
    a = ask_tile(ask, said.append, 17, M2, M3, none_known())
    assert a.tile == M3 and len(prompts) == 2
    assert "is not a tile code" in said[0] and "1m-9m, 1p-9p, 1s-9s, E S W N C F P" in said[0]


def test_codes_are_case_tolerant():
    assert parse_code("5P") == ti("5p") and parse_code("e") == ti("E")
    assert parse_code(" 9s ") == ti("9s") and parse_code("P") == ti("P")


def test_typed_fifth_copy_is_refused_and_a_choice_that_is_a_fifth_copy_is_not_offered():
    known = none_known()
    known[ti("7s")] = 4
    said = []
    ask, prompts = scripted("7s", "8s", "y")
    a = ask_tile(ask, said.append, 17, M2, M3, known)
    assert "all four 7s are already known" in said[0] and a.tile == ti("8s")
    known[M2] = 4                                       # a 5th copy: the read 2m is impossible
    ask, prompts = scripted("2", "3")
    a = ask_tile(ask, said.append, 17, M2, M3, known, kind="copy")
    assert prompts[0].startswith("Box 17 was read as 2m, but all four 2m are already known: "
                                 "3m? Press 3, then Enter. If it is not 3m")
    assert a.tile == M3 and "is not a tile code" in said[-1]


def test_q_quits():
    ask, _ = scripted("q")
    assert ask_tile(ask, print, 17, M2, M3, none_known()).kind == "quit"


# ---- main loop: FakeArm + synthetic images ----------------------------------------------
EXAMPLE = dryrun.DEFAULT_CONFIG
with open(EXAMPLE, encoding="utf-8") as fp:
    BASE = json.load(fp)
READY16 = "123m 456m 789m 123p 456p E"            # 16 tiles, waits on E


def make(tmp_path, hand, replies=(), min_margin=0.99, ask_after=3):
    """min_margin 0.99: every webcam read is doubtful (low margin), so the loop must ask."""
    d = copy.deepcopy(BASE)
    d["vision"]["hand_camera"]["min_margin"] = min_margin
    d["ui"]["ask_after_checks"] = ask_after
    cfg = Config(d, "example")
    row = parse_tiles(hand) + [None] * (N_POSITIONS - len(parse_tiles(hand)))
    scene = synth.Scene({p: t for p, t in enumerate(row, 1) if t is not None})
    arm = FakeArm(cfg, echo=False)
    hand_cam = HandCamera(cfg, ros_source=synth.SceneFrames(scene, "hand"))
    center_cam = CenterCamera(cfg, synth.SceneFrames(scene, "center"),
                              cfg.get_vector("robot.photo_pose", 6))
    perception, actions, claims = app_main.build(
        cfg, SessionLayoutPositions(data=synth.session()), arm, hand_cam, center_cam)
    game = GameState(row, cfg.get("game.claim_window_s", float), claims=claims)
    ask, prompts = scripted(*replies)
    said = []
    loop = MainLoop(game, perception, actions, GameLog(folder=str(tmp_path)), ask=ask,
                    say=said.append, ask_after=cfg.get("ui.ask_after_checks", int))
    return loop, scene, prompts, said


def answers(loop):
    return [json.loads(l) for l in open(loop.log.path, encoding="utf-8")
            if '"override_read"' in l]


def test_after_3_doubtful_steps_one_question_then_the_answer_is_used(tmp_path):
    loop, scene, prompts, _ = make(tmp_path, READY16, replies=["E", "y"])
    loop.step()                                         # 16 tiles: wait for the draw at 17
    scene.row[17] = ti("E")
    s1, s2 = loop.step(), loop.step()
    assert "look 1 of 3" in s1 and "look 2 of 3" in s2 and not prompts
    s3 = loop.step()
    assert prompts and prompts[0].startswith("Box 17: ")
    assert "Box 17 = E (東), given by the teammate" in s3
    a = answers(loop)[0]
    assert a["answer"] == "tile" and a["tile"] == "E" and a["typed"] in (True, False)
    assert a["check"] == "margin" and a["exchanges"][0]["reply"] == "E"
    status = loop.step()                                # the answer is the read at box 17
    assert loop.game.phase == Phase.GAME_OVER and "WINS" in status
    assert loop.answered == {}                          # used once


def test_enter_alone_looks_again_and_counts_again(tmp_path):
    loop, scene, prompts, _ = make(tmp_path, READY16, replies=["", "q"])
    loop.step()
    scene.row[17] = ti("E")
    for _ in range(3):
        loop.step()
    assert len(prompts) == 1 and loop.status == "Looking again at box 17."
    assert answers(loop)[0]["answer"] == "look_again" and loop.answered == {}
    loop.step()
    loop.step()
    assert len(prompts) == 1                            # counted again from 1
    loop.step()
    assert len(prompts) == 2 and loop.quit
    assert loop.status.startswith("Stopped with q") and answers(loop)[1]["answer"] == "quit"
    assert loop.game.phase == Phase.WAITING             # nothing decided


def test_fifth_copy_read_asks_too(tmp_path):
    """A 5th copy: the hand holds four 1m; the draw is read as 1m (min_margin as configured)."""
    loop, scene, prompts, said = make(tmp_path, "1111m 234m 567m 123p 45p E",
                                      replies=["1m", "6p", "y"], min_margin=0.02)
    loop.step()
    scene.row[17] = ti("1m")
    for _ in range(3):
        loop.step()
    assert prompts[0].startswith("Box 17 was read as 1m, but all four 1m are already known")
    assert "all four 1m are already known" in said[0]          # typed 1m refused
    assert prompts[2] == "6p = 六筒. Correct? y/n "
    a = answers(loop)[0]
    assert a["check"] == "copy" and a["tile"] == "6p" and a["typed"]
    loop.step()
    assert loop.game.phase == Phase.DISCARDED                  # own turn with 6p, discards


def test_without_ask_nothing_is_asked(tmp_path):
    loop, scene, _, _ = make(tmp_path, READY16)
    loop.ask = None
    loop.step()
    scene.row[17] = ti("E")
    for _ in range(4):
        status = loop.step()
    assert status.startswith("CHECK") and "margin" in status and not answers(loop)


# ---- app.main with the saved 12/03 webcam images ---------------------------------------
SESSION = "data/results/lab_1203/session_layout_163753_geo.json"
LAB = "data/lab_1203/lab_values_170320.json"
IMG = "data/lab_1203/webcam/row_17_retake.png"


def hole(img, session, k):
    """Box k+1 emptied: its face replaced by the scene one face height above (EDITED)."""
    from vision.face_geometry import FaceGeometry
    geo = FaceGeometry.from_dict(session["webcam"]["face_geometry"])
    q = np.float32(geo.quad(k))
    H = cv2.getPerspectiveTransform(q - np.float32([0, geo.height(k)]), q)
    warped = cv2.warpPerspective(img, H, (img.shape[1], img.shape[0]))
    m = np.zeros(img.shape[:2], np.uint8)
    cv2.fillConvexPoly(m, np.round(q).astype(np.int32), 1)
    out = img.copy()
    out[m > 0] = warped[m > 0]
    return out


@pytest.mark.skipif(not os.path.exists(IMG), reason="12/03 lab images not present")
def test_app_main_asks_on_the_lab_images_and_wins_with_the_answer(tmp_path, monkeypatch,
                                                                  capsys):
    """Real config, 12/03 images: box 17 empty (edited), then the real 1m at box 17.
    min_margin 0.99 forces the question; the typed answer 1m (y) wins."""
    monkeypatch.setattr(sl, "DATA_ROOT", str(tmp_path / "data"))
    with open("config/mahjongmate.json", encoding="utf-8") as fp:
        d = json.load(fp)
    d["vision"]["hand_camera"]["min_margin"] = 0.99
    make_spaced(d)                                  # the 12/03 session is the spaced row
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps(d), encoding="utf-8")
    with open(SESSION, encoding="utf-8") as fp:
        session = json.load(fp)
    img = cv2.imread(IMG)
    h17 = hole(img, session, 16)
    folder = tmp_path / "img"
    folder.mkdir()
    frames = [h17, h17] + [img] * 16    # wait; 3 doubtful steps x 4 images; answer step
    for k, im in enumerate(frames):
        cv2.imwrite(str(folder / ("%02d.png" % k)), im)
    replies = iter(["9", "1m", "y"])                # invalid key first, then typed 1m
    prompts = []

    def ask(q):
        prompts.append(q)
        return next(replies)
    code = app_main.main(["--dry-run", "--config", str(cfg), "--session", SESSION,
                          "--lab-values", LAB, "--webcam-files", str(folder / "*.png"),
                          "--row", "2m 3m 4m 5m 6m 7m 8m 9m 9m 9m 1p 2p 3p 4p 5p 6p -",
                          "--draw-position", "17"], ask=ask)
    out = capsys.readouterr().out
    assert code == 0 and "robot WINS" in out
    assert prompts[0].startswith("Box 17: 1m or ") and prompts[1] == prompts[0]   # "9" refused
    assert prompts[2] == "1m = 一萬. Correct? y/n "
    log = glob.glob(str(tmp_path / "data" / "*" / "game_*.jsonl"))[0]
    rows = [json.loads(l) for l in open(log, encoding="utf-8")]
    ov = [r for r in rows if r.get("event") == "override_read"]
    assert len(ov) == 1 and ov[0]["tile"] == "1m" and ov[0]["read"] == "1m"
