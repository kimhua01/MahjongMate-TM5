"""12/16 23:35: the scenario file says what a run needs; what cannot be turned on stops
the program before the YES prompt."""
import copy
import glob
import json
import os

import pytest

from app import features, start_state
from app import main as app_main
from common import session_layout as sl
from common.config import DEFAULT_PATH, Config
from common.version import VERSION

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCENARIOS = sorted(glob.glob(os.path.join(ROOT, "data", "demo", "lab07", "s*.json"))) + [
    os.path.join(ROOT, "data", "demo", "script_1221", "script.json")]   # edge1-free: no script_1221b
NEEDS = {"center": "auto", "claims": True, "flowers": False, "reveal_level": "tested"}


def config(**changes):
    d = copy.deepcopy(Config.load(DEFAULT_PATH)._data)
    for k, v in changes.items():
        sl._set(d, k.replace("__", "."), v)
    return Config(d, "test")


@pytest.mark.parametrize("path", SCENARIOS)
def test_every_scenario_file_gives_the_full_auto_setup(path):
    script, start = start_state.load(path)
    needs = features.from_script(script)
    demo = script["name"] in ("script_1221", "script_1221b")
    melds = script["name"] in ("s6_meld_test", "script_1221b")    # 6b and the 12/17 demo file
    free = script["name"] == "script_1221b"
    assert needs == dict(NEEDS, flowers=demo, meld_zones=melds, free=free)
    cfg = features.apply(config(), needs, features.center_of(needs, None))
    assert cfg.get("game.flowers_enabled", bool) is demo
    assert cfg.get("vision.auto_center.meld_zones", bool) is melds
    text = "\n".join(features.banner(cfg, script["name"], True, "TM camera"))
    for part in (VERSION, "auto (TM camera", "chow window 8 s", "window 3 s", "meld zones   : %s" % ("on" if melds else "off"),
                 "flowers      : %s" % ("on" if demo else "off"), "tai          : on"):
        assert part in text
    if os.path.exists(os.path.join(ROOT, "config", "top_calib.json")):
        assert features.preflight(cfg, True, start) is not None


@pytest.mark.parametrize("needs,why", [
    (dict(NEEDS, centre="auto"), "unknown"), (dict(NEEDS, center="camera"), "center"),
    (dict(NEEDS, flowers="on"), "flowers"), (dict(NEEDS, reveal_level=True), "reveal_level"),
    ({"center": "auto"}, "missing"), (dict(NEEDS, meld_zones="on"), "meld_zones"),
    (dict(NEEDS, center="typed", meld_zones=True), "meld_zones")])
def test_a_wrong_needs_block_is_refused(needs, why):
    with pytest.raises(features.FeatureError, match=why):
        features.from_script({"needs": needs})


def test_s6_meld_test_is_s6_with_meld_zones_on():
    s6, test = (json.load(open(os.path.join(ROOT, "data", "demo", "lab07", n + ".json"),
                               encoding="utf-8")) for n in ("s6_full_game", "s6_meld_test"))
    assert test["needs"].pop("meld_zones") is True and "meld_zones" not in s6["needs"]
    for d in (s6, test):                                  # the labels of the file
        d.pop("name"), d.pop("_comment")
    assert test == s6
    on = config(vision__auto_center__meld_zones=True)     # the file decides, not the config
    assert features.apply(on, features.from_script({"needs": NEEDS})).get(
        "vision.auto_center.meld_zones", bool) is False


def test_reveal_level_only_when_tested():
    cfg = config(push__reveal_level=1)
    level = lambda want: features.apply(cfg, dict(NEEDS, reveal_level=want)).get(  # noqa: E731
        "push.reveal_level", int)
    assert level("tested") == 1 and level(1) == 1 and level(0) == 0
    with pytest.raises(features.FeatureError, match="tested level is 1"):
        level(2)


def test_old_files_without_needs_follow_the_config():
    cfg = config()
    assert features.from_script({"name": "x"}) == {}
    assert features.apply(cfg, {})._data == cfg._data


@pytest.mark.parametrize("change", [
    dict(vision__hand_camera__flower_templates_dir=None),
    dict(vision__hand_camera__flower_templates_dir="vision/templates/webcam_1203"),
    dict(vision__top__calib_file="config/none.json"), dict(push__height_mm=None)])
def test_a_feature_that_cannot_be_turned_on_stops_before_yes(change, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sl, "DATA_ROOT", str(tmp_path / "data"))
    d = copy.deepcopy(config(**change)._data)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(d), encoding="utf-8")
    asked = []
    code = app_main.main(["--config", str(path), "--lab-values", str(tmp_path / "none.json"),
                          "--start", SCENARIOS[-1]], ask=lambda q="": asked.append(q) or "")
    out = capsys.readouterr()
    assert code == 1 and "STOP before the game started" in out.err, out
    assert "nothing moved" in out.err and not [q for q in asked if "YES" in q]
    text = next((tmp_path / "data").rglob("game_*.jsonl")).read_text(encoding="utf-8")
    assert '"event": "stop_before_game"' in text


def test_the_free_switch_changes_only_free():                         # edge1-free
    script, start = start_state.load(SCENARIOS[-1])                 # script_1221
    needs = features.from_script(script)
    assert needs["free"] is False and features.override(needs) == (needs, {})
    n, notes = features.override(needs, free=True)
    assert n == dict(needs, free=True) and notes == {"free": "--free"}
    cfg = features.apply(config(), n, "auto")
    text = "\n".join(features.banner(cfg, "x", True, "TM camera", free=True, notes=notes))
    assert "free start   : on (the webcam reads the 16 start tiles) (--free)" in text
    with pytest.raises(features.FeatureError, match="together"):
        features.override(needs, free=True, no_free=True)


def test_free_start_only_at_the_normal_game_start():
    s6 = start_state.load(os.path.join(ROOT, "data", "demo", "lab07", "s6_full_game.json"))[1]
    assert start_state.game_start_problem(s6) is None
    mid = start_state.load(os.path.join(ROOT, "data", "demo", "lab07", "s3_pong.json"))[1]
    assert "middle" in start_state.game_start_problem(mid) or "16 tiles" in \
        start_state.game_start_problem(mid)
