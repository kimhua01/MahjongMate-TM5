"""app/attention.py: gripper clap only in a safe program state, screen block, state file,
sound choice, STOP waits only in real runs after YES (12/09 17:40)."""
import copy
import json
import subprocess
import time

import pytest

from app import attention
from common.config import Config, ConfigError
from robot import dryrun
from robot.arm import FakeArm, SafetyError


def cfg(**ui):
    c = Config.load(dryrun.DEFAULT_CONFIG)
    d = copy.deepcopy(c._data)
    d["ui"].update(ui)
    return Config(d, c.source)


def at_photo(c):
    arm = FakeArm(c, echo=True)
    arm.ptp(c.get_vector("robot.photo_pose", 6))
    return arm


def make(c, **kw):
    log = []
    a = attention.Attention(c, "test", log=log.append, out=lambda s: None, ansi=False, **kw)
    return a, log


def test_clap_at_photo_pose_prints_set_io_and_keeps_the_gripper_state(capsys):
    c = cfg()
    arm = at_photo(c)
    a, log = make(c)
    a.set_arm(arm)
    assert a.clap_problem() is None
    capsys.readouterr()
    a._signal(True)
    out = capsys.readouterr().out
    assert out.count("[gripper] CLOSE") == 2 and out.count("[gripper] OPEN") == 2
    assert arm.log[-4:] == ["set_io(1.0)", "set_io(0.0)", "set_io(1.0)", "set_io(0.0)"]
    assert arm.grip_closed is False
    assert [e["result"] for e in log if e["event"] == "attention_clap"] == ["clap"]
    arm.gripper(True)                                 # push: fingertip closed
    a._signal(False)
    assert arm.log[-4:] == ["set_io(0.0)", "set_io(1.0)", "set_io(0.0)", "set_io(1.0)"]
    assert arm.grip_closed is True


@pytest.mark.parametrize("state, reason", [
    ("none", "no arm yet"),
    ("holding", "the gripper holds a tile"),
    ("unsettled", "not confirmed finished"),
    ("elsewhere", "not at the photo pose or the top pose"),
    ("sequence", "being collected"),
])
def test_no_clap_in_any_other_state(state, reason):
    c = cfg()
    arm = at_photo(c)
    a, log = make(c)
    if state != "none":
        a.set_arm(arm)
    if state == "holding":
        arm.holding = True
    if state == "unsettled":
        arm.settled = False
    if state == "elsewhere":
        p = list(c.get_vector("robot.photo_pose", 6))
        p[0] += 5.0
        arm.ptp(p)
    n = len(arm.log)
    if state == "sequence":
        with arm.sequence():
            assert reason in a.clap_problem()[0]
        return
    a._signal(True)
    assert len(arm.log) == n                          # no set_io sent
    assert reason in log[-1]["reason"]


def test_a_failed_motion_leaves_the_arm_unsettled():
    c = cfg()
    arm = at_photo(c)
    arm._wait_tag = lambda *a: False
    arm.wait_mode = "tag"
    with pytest.raises(Exception):
        arm.ptp(c.get_vector("robot.photo_pose", 6))
    assert arm.settled is False


def test_real_arm_waits_for_the_project_speed_lag():
    c = cfg(clap_still_margin_s=1.0)
    arm = at_photo(c)
    arm.MOVES_HARDWARE = True                         # as TM5Arm: time matters
    a, _ = make(c)
    a.set_arm(arm)
    prob = a.clap_problem()
    pct = c.get("robot.project_speed_pct", int)
    lag = arm.last_motion["motion_s"] * (100.0 / pct - 1.0) + 1.0
    assert prob is not None and "may still be moving" in prob[0]
    assert 0 < prob[1] <= lag + 0.01
    arm.last_motion["end"] -= lag + 0.1               # long enough ago
    assert a.clap_problem() is None


def test_clap_refuses_while_holding():
    c = cfg()
    arm = at_photo(c)
    arm.holding = True
    with pytest.raises(SafetyError):
        arm.clap(2, 0.1)


def test_pick_sets_holding_only_between_grip_and_release(monkeypatch):
    from robot.actions import Actions
    c = Config.load(dryrun.DEFAULT_CONFIG)
    arm = FakeArm(c, echo=False)
    seen = []
    orig = arm.gripper

    def grip(close):
        seen.append((close, arm.holding))
        orig(close)
    monkeypatch.setattr(arm, "gripper", grip)
    act = Actions(arm, c, need_push=False)
    act.go_photo()
    act.pick_discard(9, 0)
    assert seen == [(False, False), (True, False), (False, True)]
    assert arm.holding is False and arm.settled is True


def test_wait_writes_the_state_file_and_logs(tmp_path):
    c = cfg()
    path = str(tmp_path / "ui_state.json")
    printed = []
    a = attention.Attention(c, "test", log=[].append, out=printed.append, ansi=False,
                            state_path=path)
    a.set_arm(at_photo(c))
    seen = {}

    def answer(prompt):
        seen.update(json.load(open(path, encoding="utf-8")))
        return "y"
    attention.install(a)
    with attention.about([5], "box_empty"):
        assert attention.ask("Is box 5 empty? (y / n / q) ", answer) == "y"
    assert seen["waiting"] is True and seen["boxes"] == [5] and seen["kind"] == "box_empty"
    assert "Is box 5 empty?" in seen["question"]
    assert json.load(open(path, encoding="utf-8"))["waiting"] is False
    assert "格子：5" in printed[0] and attention.LIVE_VIEW_HINT in printed[0]
    assert a.kind == "question" and a.boxes == []


def test_ansi_block_and_plain_fallback():
    plain = attention.banner("Box 3?", [3], ansi=False)
    colour = attention.banner("Box 3?", [3], ansi=True)
    assert "\033[" not in plain and "\033[1;97;41m" in colour
    assert "Box 3?" in plain and "格子：3" in plain


def test_signal_repeats_until_the_answer():
    c = cfg(clap_every_s=0.05, clap_pause_s=0.001)
    a, log = make(c)
    a.set_arm(at_photo(c))

    def slow(prompt):
        time.sleep(0.4)
        return ""
    a.wait("q?", slow)
    claps = [e for e in log if e["event"] == "attention_clap" and e["result"] == "clap"]
    assert len(claps) >= 3
    assert log[-1]["event"] == "attention_answered"


def test_without_an_attention_ask_is_plain_input(monkeypatch):
    attention.install(None)
    monkeypatch.setattr("builtins.input", lambda p="": "typed")
    assert attention.ask("x ") == "typed"
    assert attention.asker(None) is None


def test_stop_waits_only_in_a_real_run_after_yes(monkeypatch):
    c = cfg()
    asked = []
    fn = lambda p: asked.append(p) or ""
    dry, _ = make(c)
    attention.install(dry)
    dry.yes = True
    attention.stop("STOP: x", fn)
    assert asked == []
    real, log = make(c, real=True, sound=attention.Sound("off", lambda e: None))
    attention.install(real)
    attention.stop("STOP: x", fn)                       # before YES: nobody waits
    assert asked == []
    attention.started()
    attention.stop("STOP: camera", fn)
    assert len(asked) == 1 and any(e.get("stop") for e in log)


def test_missing_or_bad_config_stops():
    c = Config.load(dryrun.DEFAULT_CONFIG)
    d = copy.deepcopy(c._data)
    del d["ui"]["clap_every_s"]
    with pytest.raises(ConfigError):
        attention.Attention(Config(d, "x"), "t")
    with pytest.raises(ConfigError):
        attention.Attention(cfg(sound="loud"), "t")


# ---- sound -----------------------------------------------------------------------------
def test_sound_candidates_follow_the_chosen_order():
    which = {"paplay": "/usr/bin/paplay", "spd-say": "/usr/bin/spd-say"}.get
    names = [n for n, _ in attention.sound_candidates(which, lambda f: f.endswith("complete.oga"))]
    assert names == ["paplay complete.oga", "spd-say", "terminal bell"]
    assert [n for n, _ in attention.sound_candidates(lambda x: None, lambda f: True)] == \
        ["terminal bell"]


class Res:
    def __init__(self, code):
        self.returncode = code


def test_sound_test_takes_the_first_way_that_works(monkeypatch):
    monkeypatch.setattr(attention, "sound_candidates", lambda *a: [
        ("paplay bell.oga", ["paplay", "x"]), ("spd-say", ["spd-say", "check screen"]),
        ("terminal bell", None)])
    log, played = [], []
    s = attention.Sound("auto", log.append,
                        run=lambda cmd, **k: Res(1 if cmd[0] == "paplay" else 0),
                        popen=lambda cmd, **k: played.append(cmd))
    assert s.test() == "spd-say"
    s.play()
    assert played == [["spd-say", "check screen"]]
    assert log[0]["result"] == "exit code 1"


def test_sound_failure_is_logged_and_silent(monkeypatch):
    monkeypatch.setattr(attention, "sound_candidates", lambda *a: [("spd-say", ["spd-say"])])
    log = []

    def boom(cmd, **k):
        raise OSError("no audio")
    s = attention.Sound("auto", log.append, run=boom)
    assert s.test() is None
    assert "silent" in log[-1]["result"]
    s.play()                                          # nothing, no error


# ---- test tools (12/11): no clap, no repeat, early keys thrown away --------------------------
def test_test_tools_never_clap_and_print_the_block_once():
    c = cfg(clap_every_s=0.05, clap_pause_s=0.001)
    printed, log = [], []
    a = attention.Attention(c, "pick_test pick", log=log.append, real=True, out=printed.append,
                            ansi=False, signal=False)
    arm = at_photo(c)
    a.set_arm(arm)
    a.start()
    attention.install(a)
    n = len(arm.log)

    def slow(prompt):
        time.sleep(0.3)
        return "YES"
    assert attention.ask("Type YES to start: ", slow) == "YES"
    assert len(arm.log) == n and len(printed) == 1 and a.sound is None
    assert not [e for e in log if e["event"] in ("attention_clap", "attention_sound")]
    attention.started()
    attention.stop("STOP: x", lambda p: pytest.fail("a test tool does not wait at a STOP"))


PTY_CHILD = """
import sys, time
sys.path.insert(0, %r)
from app import attention
from common.config import Config
from robot import dryrun
a = attention.Attention(Config.load(dryrun.DEFAULT_CONFIG), "t", ansi=False, signal=False)
attention.install(a)
print("READY", flush=True)
time.sleep(1.0)
print("GOT=" + attention.ask("Type YES to start: "), flush=True)
"""


def test_keys_typed_before_the_yes_prompt_are_ignored():
    """A real terminal (pty): "n", "YES" and Enter typed early do not answer the prompt."""
    import os
    import sys
    pty = pytest.importorskip("pty")
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        master, slave = pty.openpty()
    except OSError:
        pytest.skip("no pseudo-terminal here")
    p = subprocess.Popen([sys.executable, "-c", PTY_CHILD % root], stdin=slave, stdout=slave,
                         stderr=slave, close_fds=True)
    os.close(slave)
    got = b""

    def until(mark):
        nonlocal got
        while mark not in got:
            got += os.read(master, 4096)
    until(b"READY")
    os.write(master, b"n\nYES\n\n")                    # early keys
    until(b"#  Type YES")                                # the block, then the prompt
    time.sleep(0.5)
    os.write(master, b"late\n")
    until(b"GOT=")
    time.sleep(0.2)
    got += os.read(master, 4096)
    p.wait(timeout=20)
    os.close(master)
    assert b"GOT=late" in got, got.decode(errors="replace")
