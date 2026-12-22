"""robot/tm5.py: TM5Arm delivers exactly the scripts of robot/arm.py through the driver."""
import copy
import json
import subprocess
import sys

import pytest

from common.config import Config
from robot import dryrun
from robot.actions import Actions
from robot.arm import ArmTimeout, FakeArm, SafetyError
from robot.tm5 import TM5Arm, tag_done

with open(dryrun.DEFAULT_CONFIG, encoding="utf-8") as fp:
    BASE = json.load(fp)


def real_cfg(**robot):
    d = copy.deepcopy(BASE)
    d["robot"]["dry_run_only"] = False
    d["robot"].update(robot)
    return Config(d, "real-looking")


class FakeDriver:
    def __init__(self, tag_ok=True):
        self.calls, self.tag_ok, self.spun = [], tag_ok, 0.0

    def send(self, script):
        self.calls.append(("send", script))

    def set_io(self, state):
        self.calls.append(("set_io", state))

    def spin(self, seconds):
        self.spun += seconds

    def wait_tag(self, tag, timeout_s, ask_period_s):
        self.calls.append(("wait_tag", tag, round(timeout_s, 2)))
        return self.tag_ok


def test_tm5arm_sends_the_same_scripts_as_the_dry_run():
    cfg = real_cfg()
    fake = FakeArm(Config(BASE, "example"), echo=False)
    Actions(fake, Config(BASE, "example")).pick_discard(9, 2)
    drv = FakeDriver()
    arm = TM5Arm(cfg, drv)
    Actions(arm, cfg).pick_discard(9, 2)
    assert arm.log == fake.log
    assert [c[1] for c in drv.calls if c[0] == "set_io"] == [0.0, 1.0, 0.0]
    assert drv.spun == pytest.approx(fake.sim_time_s)          # fixed waits spin the node


def test_tm5arm_tag_mode_and_timeout():
    drv = FakeDriver()
    arm = TM5Arm(real_cfg(wait_mode="tag"), drv)
    arm.ptp([400, 300, 600, -180, 0, 135])
    sends = [c for c in drv.calls if c[0] == "send"]
    assert sends[0][1].endswith("\r\nQueueTag(1)") or sends[0][1].endswith("QueueTag(1)")
    assert drv.calls[-1][:2] == ("wait_tag", 1)
    arm2 = TM5Arm(real_cfg(wait_mode="tag"), FakeDriver(tag_ok=False))
    with pytest.raises(ArmTimeout):
        arm2.ptp([400, 300, 600, -180, 0, 135])


def test_tm5arm_refuses_fake_values_and_bad_targets():
    with pytest.raises(SafetyError):
        TM5Arm(Config(BASE, "example"), FakeDriver())         # dry_run_only true
    drv = FakeDriver()
    arm = TM5Arm(real_cfg(), drv)
    with pytest.raises(SafetyError):
        arm.ptp([2000, 0, 600, -180, 0, 135])                  # outside the workspace
    assert drv.calls == []                                      # nothing was sent


def test_tag_text_parsing():
    assert tag_done(2, "01,02,true") and not tag_done(2, "01,02,false")
    assert not tag_done(3, "01,02,true")


def test_import_does_not_load_rclpy():
    code = ("import sys; import robot.tm5, app.main; "
            "print('rclpy' in sys.modules, 'tm_msgs' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         cwd=dryrun.HERE, check=True).stdout.split()
    assert out == ["False", "False"]
