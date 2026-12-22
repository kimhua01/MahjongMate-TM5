"""12/08: CHECK steps save their webcam images, do not count
toward app.main --steps, and after ui.ask_after_checks of one kind in a row ask the teammate
("images moving" / "box should be empty"). FakeArm and synthetic images."""
import json
import os

import cv2

from app import main as app_main
from app.questions import ask_empty, ask_moving, boxes_text
from common import session_layout as sl
from mahjong.game import Phase
from tests import synth
from tests.test_main_loop import DEALER, EXAMPLE, make, tiles_at


def jitter(loop, scene, pos=5):
    """Webcam frames whose offset at `pos` jumps by 3 mm every image (something moving)."""
    class Jitter(synth.SceneFrames):
        on = True

        def frame_after(self, t, timeout):
            if self.on:
                scene.offsets = {pos: 0.0 if self.count % 2 else 3.0}
            return super().frame_after(t, timeout)
    src = Jitter(scene, "hand")
    loop.perception.cameras.hand.ros_source = src
    return src


def log_events(loop):
    return [json.loads(l) for l in open(loop.log.path, encoding="utf-8")]


def answers(*replies):
    asked = []
    it = iter(replies)

    def ask(prompt=""):
        asked.append(prompt)
        return next(it)
    return ask, asked


def test_check_step_saves_its_webcam_images_up_to_the_limit(tmp_path):
    loop, scene, arm = make(tmp_path, DEALER)
    loop.check_images_max = 2
    jitter(loop, scene)
    for _ in range(3):
        assert loop.step().startswith("CHECK") and not loop.completed
    saved = sorted(os.listdir(tmp_path / "webcam"))
    assert len(saved) == 2 * loop.perception.max_images              # 2 steps x 4 images
    assert all(f.startswith("check_game_") and f.endswith(".jpg") for f in saved)
    img = cv2.imread(str(tmp_path / "webcam" / saved[0]))
    assert img is not None and img.shape[:2] == synth.hand_image(scene.row).shape[:2]
    ev = [e for e in log_events(loop) if e["event"] == "no_snapshot"]
    assert len(ev[0]["saved"]) == 4 and ev[2]["saved"] == []


def test_no_images_saved_by_default_and_a_good_step_is_completed(tmp_path):
    loop, scene, arm = make(tmp_path, DEALER)
    loop.step()
    assert loop.completed and loop.game.phase == Phase.DISCARDED
    assert not (tmp_path / "webcam").exists()


def test_moving_images_ask_once_after_three_checks_then_look_again(tmp_path):
    loop, scene, arm = make(tmp_path, DEALER)
    loop.ask, asked = answers("")
    src = jitter(loop, scene, pos=5)
    s1, s2 = loop.step(), loop.step()
    assert "look 1 of 3" in s1 and "look 2 of 3" in s2 and not asked
    s3 = loop.step()
    assert len(asked) == 1 and asked[0].startswith("Webcam sees movement at box 5.")
    assert "front and back" in asked[0] and "Looking again" in s3
    q = [e for e in log_events(loop) if e["event"] == "question_moving"]
    assert q[0]["source"] == "teammate" and q[0]["positions"] == [5]
    assert q[0]["answer"] == "look_again"
    src.on, scene.offsets = False, {}                                 # hands taken away
    loop.step()
    assert loop.completed and loop.game.phase == Phase.DISCARDED


def test_moving_question_q_quits():
    ask, asked = answers("q")
    assert ask_moving(ask, print, [3, 7, 5]).kind == "quit"
    assert "at boxes 3-7" in asked[0] and boxes_text([]) == "in the webcam images"


def discard_then_still_standing(tmp_path, *replies):
    loop, scene, arm = make(tmp_path, DEALER)
    loop.step()                                     # discard; the tile stays (scene unchanged)
    p = loop.game.last_discard
    loop.ask, asked = answers(*replies)
    for _ in range(3):
        status = loop.step()
        assert not loop.completed
    return loop, scene, p, asked, status


def test_box_should_be_empty_y_counts_the_discard_as_confirmed(tmp_path):
    loop, scene, p, asked, status = discard_then_still_standing(tmp_path, "maybe", "y")
    assert asked[0] == "Box %d should be empty now. Is it empty? y / n (q = quit) " % p
    assert len(asked) == 2                          # "maybe" was refused and asked again
    assert loop.game.phase == Phase.WAITING and "counts as empty" in status
    ev = log_events(loop)
    q = [e for e in ev if e["event"] == "question_box_empty"]
    assert q[0]["source"] == "teammate" and q[0]["answer"] == "empty" and q[0]["pos"] == p
    assert any(e["event"] == "discard_confirmed" and e.get("by") == "teammate" for e in ev)
    assert len([e for e in ev if e["event"] == "game_check"]) == 3


def test_box_should_be_empty_n_keeps_the_check(tmp_path):
    loop, scene, p, asked, status = discard_then_still_standing(tmp_path, "n")
    assert loop.game.phase == Phase.DISCARDED and "still there" in status
    # counting starts again: no new question on the next two CHECKs
    loop.ask, asked2 = answers()
    loop.step()
    loop.step()
    assert not asked2
    # the teammate takes the tile away: the discard is confirmed by the webcam
    scene.center.append((390.0, 300.0, scene.row.pop(p), 0))
    loop.step()
    assert loop.game.phase == Phase.WAITING and loop.completed


def test_ask_empty_answers():
    for reply, kind in (("y", "empty"), ("N", "not_empty"), ("q", "quit")):
        ask, _ = answers(reply)
        assert ask_empty(ask, print, 8).kind == kind


def test_main_steps_counts_only_completed_steps(tmp_path, monkeypatch, capsys):
    """12/07 run 1: --steps 2 ended at a CHECK. Now the CHECK step looks again."""
    monkeypatch.setattr(sl, "DATA_ROOT", str(tmp_path / "data"))
    sess = str(tmp_path / "session_layout.json")
    sl.save(synth.session(date="2026-11-26"), sess, keep_copy=False)
    row = tiles_at(DEALER)
    img = tmp_path / "img"
    os.makedirs(img)
    frames = [{5: 0.0}, {5: 3.0}, {5: 0.0}, {5: 3.0}, {}, {}]      # step 1: CHECK (moving)
    for k, offs in enumerate(frames):
        cv2.imwrite(str(img / ("webcam_%02d.png" % k)),
                    synth.hand_image({p: t for p, t in enumerate(row, 1)}, offs))
        cv2.imwrite(str(img / ("center_%02d.png" % k)), synth.center_image([]))
    code = app_main.main(["--dry-run", "--config", EXAMPLE, "--session", sess,
                          "--lab-values", str(tmp_path / "none.json"),
                          "--row", " ".join(app_main.row_text(row).split()),
                          "--webcam-files", str(img / "webcam_*.png"),
                          "--center-files", str(img / "center_*.png"), "--steps", "1"])
    out = capsys.readouterr().out
    assert code == 0
    assert "[step 1] CHECK" in out and "[step 2]" in out and "robot discards" in out
    assert "[step 3]" not in out                     # 1 completed step, then the run ends
    saved = list((tmp_path / "data").rglob("check_game_*.jpg"))
    assert len(saved) == 4
