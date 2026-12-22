"""TMflow project speed from the TM driver's FeedbackState (12/08).

The teammates set the PROJECT SPEED with + / - on the robot stick (5 % per press; manual
mode starts at 5 %). Our fixed waits are computed from the commanded speeds, so the
project speed must be the one the waits were made for (robot.project_speed_pct).

tm_msgs/msg/FeedbackState (TechmanRobotInc/tmr_ros2, humble, read 12/08) has
`int32 project_speed` ("Project Running Speed"), `int32 ma_mode` ("M/A Mode"),
`float64[] tool_pose`, `bool project_run`, `bool robot_error`; the driver publishes it on
`feedback_states` (tm_ros2_svr.cpp). Not yet seen on our lab PC: the unit of
project_speed (assumed %) and the values of ma_mode are unverified, so the check STOPS only
for a value 1..100 that differs from the config, and only logs anything else.

At every start of a program that moves the arm (app.main, tools/pick_test.py move / pick /
push / reveal): wait up to robot.feedback_wait_s for one message, log it, and stop when the
project speed differs (robot.wait_mode "arrive": only a warning (12/11), but no message
then stops the program, because the arrival wait needs the TCP pose). No message -> logged and printed as a warning (the teammates read
the speed on the TMflow screen). Nothing moves here.
"""
from __future__ import annotations

import math
import time
from typing import Callable, Optional

KEYS = ["robot.project_speed_pct", "robot.feedback_topic", "robot.feedback_wait_s"]


class ProjectSpeedError(RuntimeError):
    """The TMflow project speed differs from robot.project_speed_pct. Nothing was sent."""


class NoFeedback(ProjectSpeedError):
    """robot.wait_mode "arrive" but the driver reports no TCP pose. Nothing was sent."""


# ---- arrival (robot.wait_mode "arrive", 12/11) ------------------------------------------
def rot_zyx(rx: float, ry: float, rz: float):
    """TM pose orientation in degrees: R = Rz(RZ) Ry(RY) Rx(RX) (Expression Editor p.150)."""
    a, b, c = (math.radians(v) for v in (rx, ry, rz))
    ca, sa, cb, sb, cc, sc = (math.cos(a), math.sin(a), math.cos(b), math.sin(b),
                              math.cos(c), math.sin(c))
    return [[cc * cb, cc * sb * sa - sc * ca, cc * sb * ca + sc * sa],
            [sc * cb, sc * sb * sa + cc * ca, sc * sb * ca - cc * sa],
            [-sb, cb * sa, cb * ca]]


def tool_pose_mm_deg(state: Optional[dict]):
    """FeedbackState.tool_pose (m, rad) as [x, y, z, rx, ry, rz] in mm and deg, or None."""
    p = None if state is None else state.get("tool_pose")
    if not p or len(p) != 6 or not all(math.isfinite(v) for v in p):
        return None
    return [1000.0 * v for v in p[:3]] + [math.degrees(v) for v in p[3:]]


def tcp_offset_mm(state: Optional[dict]):
    """The TCP as TMflow has it: [x, y, z] mm in the flange frame, or None. From a logged
    FeedbackState, tool_pose (TCP) against tool0_pose (flange); for the analysis only."""
    tcp = tool_pose_mm_deg(state)
    flange = None if tcp is None else tool_pose_mm_deg(dict(tool_pose=state.get("tool0_pose")))
    if flange is None:
        return None
    r, d = rot_zyx(*flange[3:]), [tcp[k] - flange[k] for k in range(3)]
    return [sum(r[k][i] * d[k] for k in range(3)) for i in range(3)]


def pose_error(target, actual):
    """(distance mm, rotation angle deg) between two poses. The angle is the one rotation
    between the two tool orientations, so RX 180 and RX -180 are the same."""
    d = math.dist(target[:3], actual[:3])
    a, b = rot_zyx(*target[3:]), rot_zyx(*actual[3:])
    trace = sum(a[i][k] * b[i][k] for i in range(3) for k in range(3))
    return d, math.degrees(math.acos(max(-1.0, min(1.0, (trace - 1.0) / 2.0))))


def _find(table, suffix: str) -> Optional[str]:
    hits = [n for n in table if n.rstrip("/").endswith(suffix)]
    return sorted(hits, key=len)[0] if hits else None


def state_of(m) -> dict:
    """The fields we log from one FeedbackState message (missing fields -> None)."""
    def num(name):
        v = getattr(m, name, None)
        return None if v is None else (bool(v) if isinstance(v, bool) else int(v))
    pose = getattr(m, "tool_pose", None)
    flange = getattr(m, "tool0_pose", None)      # flange pose (log only; tool_pose is the TCP)
    return dict(project_speed=num("project_speed"), ma_mode=num("ma_mode"),
                project_run=num("project_run"), robot_error=num("robot_error"),
                tool_pose=None if pose is None else [round(float(v), 5) for v in pose],
                tool0_pose=None if flange is None else [round(float(v), 5) for v in flange])


class FeedbackWatch:
    """Keeps the latest FeedbackState of the driver (subscription on an existing node)."""

    def __init__(self, node, topic_name: str, msg_type):
        self.name = topic_name
        self.msg = None
        self.count = 0
        node.create_subscription(msg_type, topic_name, self._on, 10)

    def _on(self, m) -> None:
        self.msg = m
        self.count += 1

    def latest(self) -> Optional[dict]:
        return None if self.msg is None else state_of(self.msg)


def make_watch(node, topics, topic_suffix: str) -> Optional[FeedbackWatch]:
    """A watch on the driver's feedback topic, or None (topic or message type missing)."""
    try:
        import tm_msgs.msg as msg
    except ImportError:
        return None
    mtype = getattr(msg, "FeedbackState", None)
    name = _find(topics, topic_suffix)
    if mtype is None or name is None:
        return None
    return FeedbackWatch(node, name, mtype)


def speed_problem(state: Optional[dict], expected: int) -> Optional[str]:
    """Why the program must stop, or None. Only a plain 1..100 value can be compared."""
    if state is None or state.get("project_speed") is None:
        return None
    v = state["project_speed"]
    if 1 <= v <= 100 and v != expected:
        return ("TMflow project speed is %d %%, the waits are made for %d %% "
                "(robot.project_speed_pct). Press + / - on the robot stick until TMflow "
                "shows %d %%, then start again." % (v, expected, expected))
    return None


def start_check(cfg, watch: Optional[FeedbackWatch], spin: Callable[[float], None],
                log: Callable[..., None], say: Callable[[str], None] = print) -> Optional[dict]:
    """Wait for one feedback message, log it, raise ProjectSpeedError on a wrong speed."""
    cfg.require(KEYS)
    expected = cfg.get("robot.project_speed_pct", int)
    if not 1 <= expected <= 100 or expected % 5:
        from common.config import ConfigError
        raise ConfigError("robot.project_speed_pct must be 5..100 in steps of 5 (the robot "
                          "stick changes it by 5 %%), got %r" % expected)
    wait = cfg.get("robot.feedback_wait_s", float)
    state = None
    if watch is not None:
        end = time.time() + wait
        while watch.msg is None and time.time() < end:
            spin(0.1)
        state = watch.latest()
    log("project_speed", expected=expected, topic=None if watch is None else watch.name,
        state=state)
    arrive = cfg.get("robot.wait_mode", str) == "arrive"
    if arrive and tool_pose_mm_deg(state) is None:
        raise NoFeedback("the TM driver does not report the arm position (topic %s): the program "
                         "cannot see when the arm has arrived. Restart the TM driver (terminal "
                         "1), then start again."
                         % cfg.get("robot.feedback_topic", str))
    if state is None or state.get("project_speed") is None:
        say("WARNING: the TM driver did not report the project speed within %.0f s. Check on "
            "the TMflow screen that it shows %d %%." % (wait, expected))
        return state
    problem = speed_problem(state, expected)
    if problem and not arrive:
        raise ProjectSpeedError(problem)
    v = state["project_speed"]
    if problem:                     # 12/11: the arrival wait needs no fixed speed
        log("project_speed_warning", expected=expected, got=v)
        say("WARNING: TMflow project speed %d %% (robot.project_speed_pct is %d %%). The program "
            "waits for the arm to arrive, so only the time changes." % (v, expected))
        return state
    if not 1 <= v <= 100:
        say("WARNING: project_speed reported as %r (unknown unit). Check on the TMflow "
            "screen that it shows %d %%." % (v, expected))
    else:
        say("TMflow project speed %d %% (as robot.project_speed_pct)." % v)
    return state
