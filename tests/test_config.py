import json

import pytest

from common.config import DEFAULT_PATH, Config, ConfigError


def make(tmp_path, data):
    p = tmp_path / "c.json"
    p.write_text(json.dumps(data), encoding="utf-8")
    return Config.load(str(p))


def test_get_nested(tmp_path):
    cfg = make(tmp_path, {"robot": {"safe_z": 271, "pose": [1, 2, 3, 4, 5, 6]}})
    assert cfg.get("robot.safe_z", float) == 271.0
    assert cfg.get_vector("robot.pose", 6) == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    assert cfg.section("robot").get("safe_z") == 271


def test_missing_key_stops(tmp_path):
    cfg = make(tmp_path, {"robot": {}})
    with pytest.raises(ConfigError, match="robot.safe_z.*missing"):
        cfg.get("robot.safe_z")


def test_null_is_tbd_and_stops(tmp_path):
    cfg = make(tmp_path, {"robot": {"safe_z": None}})
    with pytest.raises(ConfigError, match="TBD"):
        cfg.get("robot.safe_z")
    assert not cfg.has("robot.safe_z")


def test_wrong_type(tmp_path):
    cfg = make(tmp_path, {"a": "12", "b": True, "c": [1, 2]})
    with pytest.raises(ConfigError, match="must be float"):
        cfg.get("a", float)
    with pytest.raises(ConfigError, match="bool"):
        cfg.get("b", float)
    with pytest.raises(ConfigError, match="list of 3"):
        cfg.get_vector("c", 3)


def test_require_lists_all_problems(tmp_path):
    cfg = make(tmp_path, {"x": None, "y": 1})
    with pytest.raises(ConfigError) as exc:
        cfg.require(["x", "y", "z"])
    msg = str(exc.value)
    assert "TBD (null): x" in msg and "missing: z" in msg and ": y" not in msg


def test_unknown_key_is_error(tmp_path):
    cfg = make(tmp_path, {"_comment": "ok", "robot": {"safe_z": 1, "safe_z ": 2}})
    with pytest.raises(ConfigError, match="unknown"):
        cfg.check_known(["robot.safe_z"])
    cfg2 = make(tmp_path, {"_comment": "ok", "robot": {"safe_z": 1}})
    cfg2.check_known(["robot.safe_z"])


def test_missing_file_and_bad_json(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        Config.load(str(tmp_path / "nope.json"))
    p = tmp_path / "bad.json"
    p.write_text("{ not json", encoding="utf-8")
    with pytest.raises(ConfigError, match="invalid JSON"):
        Config.load(str(p))


def test_shipped_config_loads():
    cfg = Config.load(DEFAULT_PATH)
    assert cfg.get("robot.speed_pct", int) == 30                # speed step S1 (12/11)
    # unmeasured geometry must not be usable yet
    with pytest.raises(ConfigError, match="TBD"):
        cfg.get("vision.hand_camera.device_index")


def test_shipped_config_has_the_measured_values_only():
    """Lab 11/23 + 11/26 values and the values set 11/30; the rest stays null."""
    cfg = Config.load(DEFAULT_PATH)
    assert cfg.get("robot.table_z", float) == 107.2
    assert cfg.get("robot.table_z", float) + cfg.get("push.height_mm", float) == 135.0   # set 12/11
    assert len(cfg.get("robot.workspace_xy", list)) == 4
    assert cfg.get("layout.n_positions", int) == 17
    assert cfg.get("pick.release_orientation", list)[1] == 35.97       # 36 deg, set 12/11
    assert cfg.get("robot.discard_mode", str) == "pick"
    assert cfg.get("pick.grip_axis", str) == "faces"
    assert cfg.get("pick.grip_height_mm", float) == 18.0                # 18 since 12/08
    assert cfg.get("pick.release_spots_xy", list)[1] == [413.6, 326.7]
    # the hand row is taught every session, never in the fixed config
    assert not cfg.has("layout.tile1_xy") and not cfg.has("layout.tile17_xy")
    # push direction (12/07 lab A, 314.33) and the turned push RZ are set since 12/08
    assert cfg.get("push.direction_deg", float) == 314.33
    assert cfg.get("robot.push_rz", float) == 43.53
    assert not cfg.has("vision.hand_camera.device_index")
    assert cfg.get("robot.wait_mode", str) == "arrive" and cfg.get("pick.release_z", float) == 130.0   # lab 12/14
    # measured at the robot on 12/02 (pick_test.py set), moved into the config 12/03
    assert cfg.get("pick.grip_rz", float) == 133.53
    assert cfg.get("robot.finger_length_mm", float) == 32.0
    assert cfg.get("robot.finger_thickness_mm", float) == 9.0


def test_game_and_config_agree_on_17_positions():
    from mahjong.game import N_POSITIONS
    assert Config.load(DEFAULT_PATH).get("layout.n_positions", int) == N_POSITIONS
