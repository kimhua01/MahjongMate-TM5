"""Typed center discard (Target without a center camera, 12/05):
parsing, the y/n confirm, refusals, and the loop with FakeArm + synthetic webcam images
(win / pong / chow only from 上家 / pass / x cancels / g / q / queued during the robot's
turn / the webcam keeps working while nothing is typed). Plus app.main in a dry run."""
import copy
import json
import os

import cv2
import pytest

from app import main as app_main
from app.center_input import (HINT, PROMPT, TypedCenter, handle_line, parse_entry, seat_text)
from app.loop import GameLog, MainLoop
from common import session_layout as sl
from common.config import Config, ConfigError
from mahjong.game import N_POSITIONS, GameState, Phase
from mahjong.tiles import N_TYPES, parse_tiles, tile_index as ti
from robot import dryrun
from robot.arm import FakeArm
from robot.positions import SessionLayoutPositions
from tests import synth
from vision.center_camera import CenterCamera
from vision.hand_camera import HandCamera

with open(dryrun.DEFAULT_CONFIG, encoding="utf-8") as fp:
    BASE = json.load(fp)
WIN_E = "123m 456m 789m 123p 456p E"          # 16 tiles, wins on E
CLAIM = "123m 456m 789m 11p 99p 3s 5s E"      # policy: pong 1p / 9p, chow 4s from left only


def scripted(replies):
    replies = list(replies)
    prompts = []

    def ask(q):
        prompts.append(q)
        return replies.pop(0)
    ask.prompts = prompts
    return ask


def none_known():
    return [0] * N_TYPES


# ---- parsing and the confirm --------------------------------------------------------
@pytest.mark.parametrize("text, tile, seat", [
    ("5p L", "5p", "left"), ("5p 1", "5p", "left"), ("5pl", "5p", "left"),
    ("E A", "E", "across"), ("e 2", "E", "across"), ("S R", "S", "right"),
    ("C 3", "C", "right"), ("  9s   r ", "9s", "right")])
def test_tile_and_seat_letters_or_numbers(text, tile, seat):
    assert parse_entry(text)[:2] == (ti(tile), seat)


@pytest.mark.parametrize("text, why", [
    ("5p", "tile and the seat"), ("5p X", "not a seat"), ("5p 4", "not a seat"),
    ("0m L", "not a tile code"), ("5x L", "not a tile code"), ("5p L A", "tile and the seat"),
    ("F1 L", "not a tile code")])
def test_invalid_entries_are_refused_with_the_reason(text, why):
    tile, seat, msg = parse_entry(text)
    assert tile is None and seat is None and why in msg


def test_y_queues_the_discard_after_the_confirm_with_seat_and_chinese_name():
    c, said = TypedCenter(3), []
    ask = scripted(["y"])
    res = handle_line("5p L\n", c, ask, said.append, none_known())
    assert res.kind == "queued" and c.queue == [("add", "left", ti("5p"))]
    assert ask.prompts == ["5p from L 上家 = 五筒. Correct? y/n "]
    assert c.counts["left"] == 0                       # applied later by the loop


def test_n_is_not_used_and_other_replies_ask_y_or_n_again():
    c, said = TypedCenter(3), []
    assert handle_line("E 2", c, scripted(["maybe", "n"]), said.append,
                       none_known()).kind == "not_used"
    assert c.queue == [] and "Press y or n." in said and any("again" in s for s in said)


def test_fifth_copy_counts_the_queued_entries_and_is_refused_without_a_question():
    c, said = TypedCenter(3), []
    known = none_known()
    known[ti("1p")] = 3                                # e.g. two in the hand, one seen
    assert handle_line("1p L", c, scripted(["y"]), said.append, known).kind == "queued"
    ask = scripted([])
    res = handle_line("1p A", c, ask, said.append, known)
    assert res.kind == "refused" and ask.prompts == [] and "all four 1p" in said[-1]


def test_x_g_q_and_empty_lines():
    c, said = TypedCenter(3), []
    assert handle_line("x", c, scripted([]), said.append, None).kind == "refused"
    handle_line("9s R", c, scripted(["y"]), said.append, None)
    assert handle_line("X", c, scripted([]), said.append, None).kind == "taken"
    assert c.queue[-1] == ("take", "right")
    assert handle_line("g", c, scripted([]), said.append, None).kind == "game_over"
    assert handle_line("q", c, scripted([]), said.append, None).kind == "quit"
    assert handle_line("  \n", c, scripted([]), said.append, None).kind == "empty"


def test_typed_center_reports_zones_like_the_camera_and_only_spot_1():
    c = TypedCenter(3)
    c.apply(("add", "across", ti("E")))
    r = c.read()
    assert r.counts["across"] == 1 and r.counts["robot"] == 0
    assert [(t.seat, t.read.label, t.read.accepted) for t in r.new_tiles] == [
        ("across", ti("E"), True)]
    assert r.free_spots == [True, False, False]
    assert not c.settled({"across": (0, None)}) and c.settled({"across": (1, ti("E"))})
    c.apply(("take", "across"))
    assert c.read().counts["across"] == 0 and seat_text("across") == "A 對家"


# ---- the loop with FakeArm and synthetic webcam images ------------------------------------
class Typist:
    def __init__(self):
        self.inbox, self.replies, self.prompts, self.said = [], [], [], []

    def type(self, *lines, replies=()):
        self.inbox.extend(lines)
        self.replies.extend(replies)

    def poll(self):
        return self.inbox.pop(0) if self.inbox else None

    def ask(self, q):
        self.prompts.append(q)
        return self.replies.pop(0)


def make(tmp_path, hand, **changes):
    d = copy.deepcopy(BASE)
    d["game"]["claims_enabled"] = True
    for key, value in changes.items():
        sec, name = key.split("__")
        d[sec][name] = value
    cfg = Config(d, "example + claims, typed center")
    t = parse_tiles(hand)
    row = t + [None] * (N_POSITIONS - len(t))
    scene = synth.Scene({p: x for p, x in enumerate(row, 1) if x is not None}, [])
    arm = FakeArm(cfg, echo=False)
    hand_cam = HandCamera(cfg, ros_source=synth.SceneFrames(scene, "hand"))
    center_cam = CenterCamera(cfg, synth.SceneFrames(scene, "center"),
                              cfg.get_vector("robot.photo_pose", 6))
    perception, actions, claims = app_main.build(
        cfg, SessionLayoutPositions(data=synth.session()), arm, hand_cam, center_cam)
    assert isinstance(perception.center, TypedCenter) and claims
    clock = [0.0]
    typist = Typist()
    game = GameState(row, cfg.get("game.claim_window_s", float), claims=True)
    loop = MainLoop(game, perception, actions, GameLog(folder=str(tmp_path)),
                    clock=lambda: clock[0], ask=typist.ask, say=typist.said.append,
                    typed=perception.center, poll=typist.poll)
    return loop, scene, arm, typist, clock


def events(loop, source=None):
    with open(loop.log.path, encoding="utf-8") as fp:
        ev = [json.loads(x) for x in fp]
    return [e for e in ev if source is None or e.get("source") == source]


def test_typed_winning_discard_wins_and_reveals(tmp_path):
    loop, scene, arm, typist, _ = make(tmp_path, WIN_E)
    typist.type("E L", replies=["y"])
    status = loop.step()
    assert typist.prompts == ["E from L 上家 = 東. Correct? y/n "]
    assert loop.game.phase == Phase.GAME_OVER and "WINS (win on E from left)" in status
    assert loop.actions_done[-1]["kind"] == "reveal" and loop.actions_done[-1]["done"]
    typed = [e for e in events(loop, "teammate") if e["event"] == "typed_discard"]
    assert typed[0]["result"] == "queued" and typed[0]["tile"] == "E"
    assert typed[0]["exchanges"][-1]["reply"] == "y"


def test_pass_nods(tmp_path):
    loop, _, arm, typist, _ = make(tmp_path, CLAIM)
    typist.type("5p A", replies=["y"])
    status = loop.step()
    assert "SEEN 5p from 對家: robot passes" in status
    assert loop.actions_done[-1]["kind"] == "nod" and loop.actions_done[-1]["done"]


def test_pong_after_the_window(tmp_path):
    loop, _, arm, typist, clock = make(tmp_path, CLAIM)
    typist.type("1p A", replies=["y"])
    status = loop.step()
    assert loop.game.phase == Phase.CLAIM_WINDOW and "window" in status
    clock[0] = 10.0
    status = loop.step()
    assert loop.actions_done[-1]["kind"] == "pong" and "PONG 1p from 對家" in status


@pytest.mark.parametrize("seat, claims", [("L", True), ("A", False), ("R", False)])
def test_chow_only_from_shang_jia(tmp_path, seat, claims):
    loop, _, _, typist, clock = make(tmp_path, CLAIM)
    typist.type("4s " + seat, replies=["y"])
    loop.step()
    clock[0] = 10.0
    loop.step()
    kinds = [a["kind"] for a in loop.actions_done]
    assert ("chow" in kinds) == claims and (("nod" in kinds) == (not claims))


def test_x_cancels_the_claim_when_a_person_takes_the_tile(tmp_path):
    loop, _, _, typist, clock = make(tmp_path, CLAIM)
    typist.type("1p L", replies=["y"])
    loop.step()
    assert loop.game.phase == Phase.CLAIM_WINDOW
    typist.type("x")
    status = loop.step()
    assert loop.game.phase == Phase.WAITING and "robot does not claim" in status
    clock[0] = 10.0
    loop.step()
    assert not any(a["kind"] == "pong" for a in loop.actions_done)
    assert any(e["event"] == "claim_cancelled" for e in events(loop, "game"))
    # the next discard from the same seat is seen again (count went 1 -> 0 -> 1)
    typist.type("5p L", replies=["y"])
    assert "SEEN 5p from 上家" in loop.step()


def test_invalid_and_n_entries_reach_nothing_and_are_logged(tmp_path):
    loop, _, _, typist, _ = make(tmp_path, CLAIM)
    typist.type("0m L", "5p X", "5p L", replies=["n"])
    status = loop.step()
    assert loop.perception.center.counts["left"] == 0 and loop.game.phase == Phase.WAITING
    assert "SEEN" not in status
    results = [e["result"] for e in events(loop, "teammate")]
    assert results == ["refused", "refused", "not_used"]


def test_g_ends_and_q_quits_without_moving(tmp_path):
    for key, word in (("g", "Game over"), ("q", "Stopped with q")):
        loop, _, arm, typist, _ = make(tmp_path, CLAIM)
        typist.type(key)
        status = loop.step()
        assert loop.quit and word in status and arm.log == []
        assert loop.prompt_lines() == []


def test_discard_typed_during_the_robots_turn_waits_until_it_waits(tmp_path):
    loop, scene, arm, typist, _ = make(tmp_path, "123m 456m 789m 123p 456p 9s E")
    typist.type("5p R", replies=["y"])
    loop.step()                                        # own turn: discard, entry queued
    assert loop.game.phase == Phase.DISCARDED and loop.perception.center.counts["right"] == 0
    p = loop.game.last_discard
    scene.row.pop(p)
    loop.step()                                        # gap confirmed (still not applied)
    assert loop.game.phase == Phase.WAITING and loop.perception.center.counts["right"] == 0
    status = loop.step()
    assert "SEEN 5p from 下家" in status


def test_webcam_keeps_working_while_nothing_is_typed(tmp_path):
    loop, scene, _, typist, _ = make(tmp_path, WIN_E)
    assert loop.prompt_lines() == [HINT, PROMPT] and HINT == "L=上家 A=對家 R=下家"
    loop.step()
    assert loop.game.phase == Phase.WAITING and typist.prompts == []
    scene.row[17] = ti("E")                            # the robot draws its winning tile
    assert "self-drawn" in loop.step()


def test_config_center_input_is_checked(tmp_path):
    with pytest.raises(ConfigError, match="center_input"):
        make(tmp_path, CLAIM, game__center_input="webcam")
    d = copy.deepcopy(BASE)
    d["game"].update(claims_enabled=True, center_input="camera")
    d["vision"]["center_camera"]["enabled"] = False
    with pytest.raises(ConfigError, match="needs vision.center_camera.enabled"):
        app_main.center_mode(Config(d, "x"))
    d["game"]["claims_enabled"] = False                # Minimum: key not read
    del d["game"]["center_input"]
    assert app_main.center_mode(Config(d, "x")) == "none"


def test_app_main_dry_run_prints_the_hint_and_wins_on_a_typed_discard(tmp_path, monkeypatch,
                                                                        capsys):
    monkeypatch.setattr(sl, "DATA_ROOT", str(tmp_path / "data"))
    sess = str(tmp_path / "session_layout.json")
    sl.save(synth.session(date="2026-11-26"), sess, keep_copy=False)
    d = copy.deepcopy(BASE)
    d["game"]["claims_enabled"] = True
    cfg_path = tmp_path / "claims.json"
    cfg_path.write_text(json.dumps(d), encoding="utf-8")
    t = parse_tiles(WIN_E)
    row = t + [None] * (N_POSITIONS - len(t))
    img = tmp_path / "img"
    os.makedirs(img)
    for k in range(4):
        cv2.imwrite(str(img / ("webcam_%02d.png" % k)),
                    synth.hand_image({p: x for p, x in enumerate(row, 1) if x is not None}))
    lines = [None, "E L", None]
    code = app_main.main(["--dry-run", "--config", str(cfg_path), "--session", sess,
                          "--lab-values", str(tmp_path / "none.json"),
                          "--row", app_main.row_text(row),
                          "--webcam-files", str(img / "webcam_*.png")],
                         ask=lambda q="": "y", poll=lambda: lines.pop(0) if lines else None)
    out = capsys.readouterr().out
    assert code == 0
    assert "[step 1] waiting" in out and "L=上家 A=對家 R=下家\nDiscard: tile + seat" in out
    assert "robot WINS (win on E from left)" in out
