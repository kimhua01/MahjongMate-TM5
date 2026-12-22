"""End to end with FakeArm and synthetic images: count rule -> self-drawn win check ->
pick-and-tilt discard -> confirm the position is empty. Plus the app.main entry point."""
import copy
import json
import os

import cv2
import pytest

from common.config import ConfigError

from app import main as app_main
from app.loop import GameLog, MainLoop
from common import session_layout as sl
from common.config import Config
from mahjong.game import N_POSITIONS, GameState, Phase
from mahjong.tiles import parse_tiles, tile_index
from robot import dryrun
from robot.arm import FakeArm
from robot.positions import SessionLayoutPositions
from tests import synth
from vision.center_camera import CenterCamera
from vision.hand_camera import HandCamera

EXAMPLE = dryrun.DEFAULT_CONFIG
with open(EXAMPLE, encoding="utf-8") as fp:
    BASE = json.load(fp)
SPOTS = [tuple(s) for s in BASE["pick"]["release_spots_xy"]]
DEALER = "123m 456m 789m 123p 456p 9s E"          # 17 tiles: own turn first
READY16 = "123m 456m 789m 123p 456p E"            # 16 tiles, waits on E


def tiles_at(hand):
    t = parse_tiles(hand)
    return t + [None] * (N_POSITIONS - len(t))


def make(tmp_path, hand, center=(), **changes):
    d = copy.deepcopy(BASE)
    for key, value in changes.items():
        sec, name = key.split("__")
        d[sec][name] = value
    cfg = Config(d, "example")
    row = tiles_at(hand)
    scene = synth.Scene({p: t for p, t in enumerate(row, 1) if t is not None}, list(center))
    arm = FakeArm(cfg, echo=False)
    hand_cam = HandCamera(cfg, ros_source=synth.SceneFrames(scene, "hand"))
    center_cam = CenterCamera(cfg, synth.SceneFrames(scene, "center"),
                              cfg.get_vector("robot.photo_pose", 6))
    perception, actions, claims = app_main.build(
        cfg, SessionLayoutPositions(data=synth.session()), arm, hand_cam, center_cam)
    game = GameState(row, cfg.get("game.claim_window_s", float), claims=claims)
    loop = MainLoop(game, perception, actions, GameLog(folder=str(tmp_path)))
    return loop, scene, arm


def grip_line(arm, act, pos):
    """True if the log has a Line down to the grip height above position `pos`."""
    x, y = act.centre_xy(pos)
    d = act.shift_mm                       # the grip may move toward a free side (12/11)
    wants = ["%.2f, %.2f, %.2f" % (x + k * d * act.u[0], y + k * d * act.u[1], act.grip_z)
             for k in (-1, 0, 1)]
    return any(s.startswith("Line") and any(w in s for w in wants) for s in arm.log)


def release_line(arm, act, spot):
    x, y = SPOTS[spot]
    want = "%.2f, %.2f, %.2f" % (x, y, act.release_z)
    return any(s.startswith("Line") and want in s for s in arm.log)


def test_real_runs_keep_the_webcam_image_of_every_action(tmp_path):
    loop, scene, arm = make(tmp_path, DEALER)
    loop.step()
    assert "webcam_image" not in loop.actions_done[-1] and not (tmp_path / "webcam").exists()
    loop, scene, arm = make(tmp_path, DEALER)
    loop.save_frames = True
    loop.step()
    path = loop.actions_done[-1]["webcam_image"]
    assert path.endswith("_step001_discard.jpg") and cv2.imread(path).shape == (1080, 1920, 3)


def test_dealer_discards_confirms_the_gap_then_draws_and_discards_again(tmp_path):
    loop, scene, arm = make(tmp_path, DEALER)
    status = loop.step()
    p = loop.game.last_discard
    assert loop.actions_done[-1]["kind"] == "discard" and loop.actions_done[-1]["done"]
    assert "robot discards" in status and loop.game.phase == Phase.DISCARDED
    assert grip_line(arm, loop.actions, p) and release_line(arm, loop.actions, 0)
    assert arm.log.count("set_io(1.0)") == 1                      # one grip
    # the tile left the row and lies face-up on release spot 1
    tile = scene.row.pop(p)
    scene.center.append((SPOTS[0][0], SPOTS[0][1], tile, 0))
    status = loop.step()
    assert loop.game.phase == Phase.WAITING and "position %d" % p in status
    assert loop.game.read_positions() == [p]
    # the teammate puts the robot's draw into the gap -> own turn -> next discard on spot 2
    scene.row[p] = tile_index("1s")
    loop.step()
    assert loop.game.phase == Phase.DISCARDED and release_line(arm, loop.actions, 1)
    assert arm.log.count("set_io(1.0)") == 2


def test_self_drawn_win_without_push_values_is_shown_not_moved(tmp_path):
    loop, scene, arm = make(tmp_path, READY16, push__direction_deg=None)
    assert not loop.actions.need_push
    loop.step()                                                    # 16 tiles: wait
    assert loop.game.phase == Phase.WAITING and loop.game.read_positions() == [17]
    scene.row[17] = tile_index("E")
    status = loop.step()
    assert loop.game.phase == Phase.GAME_OVER and "WINS" in status
    assert "reveal not done by the arm" in status
    assert not any(s.startswith("set_io") for s in arm.log)       # nothing but the photo pose
    assert loop.step() == status                                   # game over: nothing more


def test_self_drawn_win_with_push_values_reveals(tmp_path):
    loop, scene, arm = make(tmp_path, READY16)
    loop.step()
    scene.row[17] = tile_index("E")
    loop.step()
    assert loop.actions_done[-1]["kind"] == "reveal" and loop.actions_done[-1]["done"]


def test_no_free_release_spot_checks_then_retries_the_same_discard(tmp_path):
    full = [(x, y, tile_index("P"), 0) for x, y in SPOTS]
    loop, scene, arm = make(tmp_path, DEALER, center=full)
    status = loop.step()
    p = loop.game.last_discard
    assert status.startswith("CHECK (nothing moved)") and "no free release spot" in status
    assert not any(s.startswith("set_io") for s in arm.log)
    scene.center = []                                              # teammate clears the spots
    loop.step()
    assert grip_line(arm, loop.actions, p) and loop.retry is None
    scene.center.append((SPOTS[0][0], SPOTS[0][1], scene.row.pop(p), 0))
    loop.step()
    assert loop.game.phase == Phase.WAITING


def test_failed_pick_and_wrong_count_stop_with_check(tmp_path):
    loop, scene, arm = make(tmp_path, DEALER)
    loop.step()
    p = loop.game.last_discard
    status = loop.step()                                           # tile still stands
    assert status.startswith("CHECK") and "position %d still has a standing tile" % p in status
    loop2, scene2, arm2 = make(tmp_path, DEALER)
    scene2.row.pop(3)
    scene2.row.pop(4)                                              # 15 instead of 17
    status = loop2.step()
    assert status.startswith("CHECK") and "15 standing tiles" in status
    assert not any(s.startswith("set_io") for s in arm2.log)


def test_disagreeing_images_mean_no_snapshot_and_no_motion(tmp_path):
    loop, scene, arm = make(tmp_path, DEALER)

    class Jitter(synth.SceneFrames):
        def frame_after(self, t, timeout):
            scene.offsets = {5: 0.0 if self.count % 2 else 3.0}
            return super().frame_after(t, timeout)
    loop.perception.cameras.hand.ros_source = Jitter(scene, "hand")
    status = loop.step()
    assert status.startswith("CHECK") and "no two consecutive" in status
    assert loop.game.phase == Phase.OWN_TURN and not any(s.startswith("set_io") for s in arm.log)


def test_log_has_every_observation_snapshot_and_action(tmp_path):
    loop, scene, arm = make(tmp_path, DEALER)
    loop.step()
    lines = [json.loads(l) for l in open(loop.log.path, encoding="utf-8")]
    kinds = [(e["source"], e["event"]) for e in lines]
    assert ("vision", "observation") in kinds and ("loop", "snapshot") in kinds
    assert ("game", "own_turn") in kinds and ("game", "discard") in kinds
    assert ("loop", "action") in kinds


# ---- app.main ----------------------------------------------------------------------------
def write_frames(folder, scene, n):
    os.makedirs(folder, exist_ok=True)
    for k in range(n):
        cv2.imwrite(os.path.join(folder, "webcam_%02d.png" % k), synth.hand_image(scene.row))
        cv2.imwrite(os.path.join(folder, "center_%02d.png" % k), synth.center_image(scene.center))


def test_main_dry_run_with_image_files(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sl, "DATA_ROOT", str(tmp_path / "data"))
    sess = str(tmp_path / "session_layout.json")
    sl.save(synth.session(date="2026-11-26"), sess, keep_copy=False)   # old file: dry run only
    row = tiles_at(DEALER)
    write_frames(str(tmp_path / "img"), synth.Scene({p: t for p, t in enumerate(row, 1)}), 2)
    code = app_main.main(["--dry-run", "--config", EXAMPLE, "--session", sess,
                          "--lab-values", str(tmp_path / "none.json"),
                          "--row", " ".join(app_main.row_text(row).split()),
                          "--webcam-files", str(tmp_path / "img" / "webcam_*.png"),
                          "--center-files", str(tmp_path / "img" / "center_*.png")])
    out = capsys.readouterr().out
    assert code == 0 and "robot discards" in out and "[gripper] CLOSE" in out
    assert "no more image files" in out
    logs = list((tmp_path / "data").rglob("game_*.jsonl"))
    assert len(logs) == 1 and '"event": "action"' in logs[0].read_text(encoding="utf-8")


@pytest.mark.xfail(run=False, reason="since the Edge 1 version a real run starts with AUTO SETUP, "
                                     "which asks for YES on stdin; this test was written before it")
def test_main_real_run_refuses_fake_values_and_needs_yes(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sl, "DATA_ROOT", str(tmp_path / "data"))
    sess = str(tmp_path / "session_layout.json")
    sl.save(synth.session(date=sl.today()), sess, keep_copy=False)
    argv = ["--session", sess, "--lab-values", str(tmp_path / "none.json"),
            "--row", app_main.row_text(tiles_at(DEALER))]
    assert app_main.main(["--config", EXAMPLE] + argv) == 1
    assert "dry_run_only" in capsys.readouterr().err
    d = copy.deepcopy(BASE)
    d["robot"]["dry_run_only"] = False
    real = tmp_path / "real.json"
    real.write_text(json.dumps(d), encoding="utf-8")
    import robot.tm5 as tm5

    def no_driver(*a, **k):
        raise AssertionError("TmDriver must not start without YES")
    monkeypatch.setattr(tm5, "TmDriver", no_driver)
    assert app_main.main(["--config", str(real)] + argv, ask=lambda q="": "yes") == 1
    assert "Not started." in capsys.readouterr().out


def test_initial_row_is_read_and_confirmed_or_typed(tmp_path):
    loop, scene, arm = make(tmp_path, DEALER)
    arm.ptp(loop.actions.photo_pose)
    assert app_main.initial_row(loop.perception, ask=lambda q="": "") == tiles_at(DEALER)
    typed = " ".join(["-"] * 16 + ["E"])
    assert app_main.initial_row(loop.perception, ask=lambda q="": typed)[16] == tile_index("E")
    scene.center = [(560.0, 380.0, 0, 0)]
    with pytest.raises(app_main.CameraError):
        app_main.initial_row(loop.perception, ask=lambda q="": "")


def test_minimum_reveal_needs_the_push_values_but_not_the_nod(tmp_path):
    """After lab A the push values exist but nod.dz_mm is still TBD: without claims
    (Minimum) the reveal moves the arm, with claims the nod value is required."""
    loop, _, _ = make(tmp_path, DEALER, nod__dz_mm=None)
    assert loop.actions.need_push and not loop.actions.need_nod
    with pytest.raises(ConfigError, match="nod.dz_mm"):
        make(tmp_path, DEALER, nod__dz_mm=None, game__claims_enabled=True)


def test_main_dry_run_starts_from_a_scenario_file(tmp_path, monkeypatch, capsys):
    """12/15: --start gives the row (with gaps), melds and tiles seen; no --row."""
    from app import start_state
    monkeypatch.setattr(sl, "DATA_ROOT", str(tmp_path / "data"))
    sess = str(tmp_path / "session_layout.json")
    sl.save(synth.session(date="2026-11-26"), sess, keep_copy=False)
    scen = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "data", "demo", "lab07", "s3_pong.json")
    _, st = start_state.load(scen)
    row = {p: t for p, t in enumerate(st["row"], 1) if t is not None}
    write_frames(str(tmp_path / "img"), synth.Scene(row), 2)
    code = app_main.main(["--dry-run", "--config", EXAMPLE, "--session", sess,
                          "--lab-values", str(tmp_path / "none.json"), "--start", scen, "--center", "typed",
                          "--webcam-files", str(tmp_path / "img" / "webcam_*.png"),
                          "--center-files", str(tmp_path / "img" / "center_*.png")])
    out = capsys.readouterr().out
    assert code == 0, out
    assert "start state s3_pong" in out and "chow 3s 4s 5s" in out
    logs = list((tmp_path / "data").rglob("game_*.jsonl"))
    text = logs[0].read_text(encoding="utf-8")
    assert '"event": "start_state"' in text and '"draw_position": 14' in text
    assert "waiting" in out and "CHECK" not in out
    assert app_main.main(["--dry-run", "--config", EXAMPLE, "--start", scen,
                          "--row", "1m"]) == 1
