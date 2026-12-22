"""Arm interface (hardware layer) and the dry-run arm.

`Arm` builds the exact TM script strings (same format as the HW3
send_script.py), checks every target before anything is sent, and knows
when a motion is finished. Subclasses only implement delivery:

  FakeArm  prints and records the scripts; time is simulated, nothing moves.
  TM5Arm   sends them through the ROS2 services of the TM driver.

TM script formats (Expression Editor manual 1.82, sections 9.6, 9.7, 9.1):
  PTP("CPP", x,y,z,rx,ry,rz, speed %, accel ms, blend %, false)
  Line("CAR", x,y,z,rx,ry,rz, speed mm/s, accel ms, blend radius mm, false)
  QueueTag(tag)   reported as TMSTA SubCmd 01 "01,<tag>,true" when every
                  motion queued before it has finished.

Sequences: inside `with arm.sequence():` the motions are only collected and
checked. At the end of the block they are sent, so a failed check sends
nothing at all. How the end of a motion is detected (config robot.wait_mode):
  "fixed"  send line by line, sleep a computed wait after each (HW3 style;
           send_script() does not wait for the motion to finish).
  "arrive" (12/11, default) send all lines of the group at once, then wait until the
           TM driver's FeedbackState.tool_pose is within robot.arrive_pos_mm and
           robot.arrive_deg of the target in robot.arrive_messages new messages in a row.
           Not accepted before the shortest possible time of the group's Lines, nor, when
           the group ends where it starts (nod, push), before the arm was seen to leave.
           Timeout = factor x expected time (at the reported project speed) + margin.
  "tag"    send the whole sequence as ONE script ending with QueueTag(n), then
           wait until the driver reports tag n done (timeout = factor x
           expected motion time + margin; on timeout the program stops).
           Unverified on our driver: test it with tools/t1_8_queuetag.py first.

Stop (12/11): on ArmTimeout or Ctrl+C while motions run, StopAndClearBuffer() is
sent (manual 9.3), the gripper is not touched, and this arm object refuses everything else.

Safety rules:
- every target: XY inside the convex workspace polygon (robot.workspace_xy,
  corners jogged at the robot), min_z <= Z <= max_z;
- PTP only to and from poses at Z >= safe_z (a PTP path is not straight), so
  every move near the table is a Line;
- a Line needs a known start pose (the arm must have done a PTP first);
- the gripper (set_io, a separate service) is never switched inside a sequence.
Nothing moves on import.
"""
from __future__ import annotations

import math
import time
from contextlib import contextmanager
from typing import List, NamedTuple, Optional, Sequence, Tuple

from common.config import Config, ConfigError
from .feedback import pose_error, tool_pose_mm_deg


class SafetyError(Exception):
    """A target failed the workspace check. The command was NOT sent."""


class ArmTimeout(Exception):
    """The arm did not report the end of a sequence in time. Stop and check the arm."""


class RobotFault(ArmTimeout):
    """12/15: the controller or the driver stopped while the program sent or waited for
    motions (FeedbackState robot_error / project_run false, no new FeedbackState for
    robot.feedback_stall_s, send_script refused, or StopAndClearBuffer() refused). The message
    ends with the recovery steps for the teammates (RECOVERY_ZH)."""


# printed whenever the controller or the driver stopped (12/14 20:49: error 00000009,
# STOP Project, Listen1 stopped, StopAndClearBuffer() ok=False)
RECOVERY_ZH = """手臂控制器停了，或程式和手臂的連線斷了。程式沒有動夾爪。請照順序做（12/14 組員的做法）：
  1. 不要碰夾爪（TMflow 和程式都不要開關夾爪）。有疑慮先按緊急停止。TMflow 錯誤畫面拍照。
  2. TMflow 點動手臂，只往 Z+（往上），直到夾爪明顯高過牌頂（Z 210 以上）。
  3. TMflow 按 Play，重新執行 RosNode。
  4. 專案速度設回 100 %：按手臂旁的 + 鍵，直到 TMflow 畫面上的專案速度顯示 100 %。
  5. 終端機 1（TM driver）：確認已重新連上，不再一直印 reconnect；30 秒還沒連上就 Ctrl+C，用步驟 1c 的指令重開。
  6. 看牌排：有牌被移動就把牌排推緊。
  7. 終端機 3 重新開始：桌面恢復成情境流程表的開始狀態，打同一個 python3 -m app.main --start data/demo/lab07/<這個情境檔>.json。
     完整牌局（s6）中途停：停在第 3 輪 → s4_chow_cancel，第 4–5 輪 → s2_chow_811，第 6 輪 → s3_pong，第 7 輪 → s5_win_reveal，第 1–2 輪 → s6 從頭；之後照 s6 流程表繼續打。
  紀錄表寫：時間、錯誤碼、照片檔名、做了哪幾步。"""


ROBOT_KEYS = [
    "robot.dry_run_only", "robot.speed_pct", "robot.line_speed_mm_s", "robot.acc_ms",
    "robot.t_ptp_s", "robot.t_settle_s", "robot.t_grip_s", "robot.t_photo_s",
    "robot.grip_close", "robot.grip_open",
    "robot.workspace_xy", "robot.min_z", "robot.max_z", "robot.safe_z",
    "robot.wait_mode", "robot.tag_timeout_factor", "robot.tag_timeout_margin_s",
]
ARRIVE_KEYS = ["robot.arrive_pos_mm", "robot.arrive_deg", "robot.arrive_messages",
               "robot.project_speed_pct", "robot.feedback_wait_s", "robot.feedback_stall_s"]
WAIT_MODES = ("arrive", "fixed", "tag")
STOP_SCRIPT = "StopAndClearBuffer()"
MIN_TIME_FRAC = 0.8            # of the Line lengths / speeds: blended corners cut a little
SAME_POSE = (2.0, 1.0)         # mm, deg: the group ends where it starts
N_TAGS = 15                    # WaitQueueTag accepts tags 1..15 (manual 9.2)


class Motion(NamedTuple):
    script: str
    motion_s: float                # estimated duration at project speed 100 %
    wait_s: float                  # fixed mode: sleep after sending it
    min_s: float = 0.0             # it cannot take less (Line length / speed)
    target: Tuple[float, ...] = ()


class Arm:
    MOVES_HARDWARE = True          # FakeArm sets False

    def __init__(self, cfg: Config):
        cfg.require(ROBOT_KEYS)
        if cfg.get("robot.dry_run_only", bool) and self.MOVES_HARDWARE:
            raise SafetyError("%s is marked dry_run_only (FAKE values): the real arm refuses it"
                              % cfg.source)
        self.speed_pct = cfg.get("robot.speed_pct", int)
        self.line_speed = cfg.get("robot.line_speed_mm_s", (int, float))
        self.acc_ms = cfg.get("robot.acc_ms", int)
        self.t_ptp = cfg.get("robot.t_ptp_s", float)
        self.t_settle = cfg.get("robot.t_settle_s", float)
        self.t_grip = cfg.get("robot.t_grip_s", float)
        self.t_photo = cfg.get("robot.t_photo_s", float)
        self.grip_close = cfg.get("robot.grip_close", float)
        self.grip_open = cfg.get("robot.grip_open", float)
        self.workspace = convex_polygon(cfg.get("robot.workspace_xy", list))
        self.min_z = cfg.get("robot.min_z", float)
        self.max_z = cfg.get("robot.max_z", float)
        self.safe_z = cfg.get("robot.safe_z", float)
        self.wait_mode = cfg.get("robot.wait_mode", str)
        self.tag_factor = cfg.get("robot.tag_timeout_factor", float)
        self.tag_margin = cfg.get("robot.tag_timeout_margin_s", float)
        if self.wait_mode not in WAIT_MODES:
            raise ConfigError("robot.wait_mode must be one of %s, got %r"
                              % (WAIT_MODES, self.wait_mode))
        if self.tag_factor < 1.0 or self.tag_margin < 0:
            raise ConfigError("robot.tag_timeout_factor must be >= 1 and the margin >= 0")
        if not self.min_z < self.safe_z <= self.max_z:
            raise SafetyError("inconsistent limits: min_z %.1f, safe_z %.1f, max_z %.1f"
                              % (self.min_z, self.safe_z, self.max_z))
        if not 1 <= self.speed_pct <= 100 or self.line_speed <= 0:
            raise SafetyError("bad speeds: speed_pct %r, line_speed %r"
                              % (self.speed_pct, self.line_speed))
        if self.wait_mode == "arrive":
            cfg.require(ARRIVE_KEYS)
            self.arrive_mm = cfg.get("robot.arrive_pos_mm", float)
            self.arrive_deg = cfg.get("robot.arrive_deg", float)
            self.arrive_n = cfg.get("robot.arrive_messages", int)
            self.project_pct = cfg.get("robot.project_speed_pct", int)
            self.feedback_wait = cfg.get("robot.feedback_wait_s", float)
            self.feedback_stall = cfg.get("robot.feedback_stall_s", float)
            if self.feedback_stall <= 0:
                raise ConfigError("robot.feedback_stall_s must be > 0")
            if self.arrive_mm <= 0 or self.arrive_deg <= 0 or self.arrive_n < 1:
                raise ConfigError("robot.arrive_pos_mm and arrive_deg must be > 0, "
                                  "arrive_messages >= 1")
        self.pose: Optional[List[float]] = None    # last commanded pose (unknown at start)
        self._batch: Optional[List[Motion]] = None
        self.stopped: Optional[str] = None         # why stop() was sent; then all is refused
        self._last_tag = 0
        # program state for the attention clap (app/attention.py, 12/09): never guessed
        self.grip_closed: Optional[bool] = None    # last set_io sent (None = none yet)
        self.holding = False                       # a tile is in the gripper (Actions.pick)
        self.settled = False                       # the last motions were sent and waited for
        self.last_motion: Optional[dict] = None    # wait mode, summed motion / wait times, end

    # ---- delivery: implemented by subclasses --------------------------------
    def _send_script(self, script: str) -> None:
        raise NotImplementedError

    def _set_io(self, state: float) -> None:
        raise NotImplementedError

    def _sleep(self, seconds: float) -> None:
        raise NotImplementedError

    def _wait_tag(self, tag: int, timeout_s: float, expected_s: float) -> bool:
        """Block until the driver reports QueueTag `tag` done. False on timeout."""
        raise NotImplementedError

    def _feedback(self) -> Tuple[int, Optional[dict]]:
        """(number of FeedbackState messages so far, the latest one as a dict or None)."""
        return 0, None

    def _now(self) -> float:
        return time.monotonic()

    def _script_error(self) -> Optional[str]:
        """A reply of the robot that refused a script, or None (TM5Arm: sct_response)."""
        return None

    def _note(self, kind: str, **data) -> None:
        """Log hook (TM5Arm / LabArm write it to the run's file)."""

    # ---- stop (12/11) -------------------------------------------------------------
    def stop(self, why: str) -> bool:
        """Stop the arm where it is: clear its motion queue. The gripper is not touched and
        nothing else can be sent through this object (restart the program). False when the
        stop could not be sent (then the recovery steps are printed)."""
        self.stopped = why
        self.settled = False
        self.pose = None
        self._batch = None
        try:
            self._send_script(STOP_SCRIPT)
        except BaseException as exc:
            self._note("stop_failed", why=why, error=repr(exc))
            print("STOP COULD NOT BE SENT (%r): press the emergency stop." % exc)
            print(RECOVERY_ZH)
            return False
        self._note("stop_sent", why=why, script=STOP_SCRIPT)
        print("%s sent to the arm (%s). If the arm still moves, press the emergency stop."
              % (STOP_SCRIPT, why))
        return True

    def _refuse_if_stopped(self) -> None:
        if self.stopped:
            raise SafetyError("the arm was stopped (%s): nothing else is sent. Lift the arm "
                              "above Z %.0f with the robot stick, then start the program again"
                              % (self.stopped, self.safe_z))

    # ---- safety ---------------------------------------------------------------
    def check_target(self, pose: Sequence[float]) -> None:
        if len(pose) != 6 or not all(isinstance(v, (int, float)) and math.isfinite(v)
                                     for v in pose):
            raise SafetyError("pose must be 6 finite numbers, got %r" % (list(pose),))
        x, y, z = pose[0], pose[1], pose[2]
        if not inside_polygon(self.workspace, x, y):
            raise SafetyError("XY (%.1f, %.1f) outside the workspace polygon robot.workspace_xy"
                              % (x, y))
        if z < self.min_z:
            raise SafetyError("Z %.1f below min_z %.1f" % (z, self.min_z))
        if z > self.max_z:
            raise SafetyError("Z %.1f above max_z %.1f" % (z, self.max_z))

    # ---- sequences ------------------------------------------------------------
    @contextmanager
    def sequence(self):
        """Collect motions; check all; send them together at the end of the block."""
        self._refuse_if_stopped()
        if self._batch is not None:
            raise RuntimeError("sequences cannot be nested")
        start_pose = self.pose
        self._batch = []
        try:
            yield
        except BaseException:
            self._batch = None
            self.pose = start_pose             # nothing was sent
            raise
        batch, self._batch = self._batch, None
        self._flush(batch, first=start_pose is None)

    def _flush(self, batch: List[Motion], first: bool = False) -> None:
        if not batch:
            return
        self._refuse_if_stopped()
        self.settled = False                   # stays False if anything below fails
        try:
            if self.wait_mode == "fixed":
                for m in batch:
                    self._send_script(m.script)
                    self._sleep(m.wait_s)
            elif self.wait_mode == "arrive":
                self._run_arrive(batch, first)
            else:
                self._run_tag(batch)
        except KeyboardInterrupt:
            self.stop("Ctrl+C")
            raise
        except RobotFault as exc:
            self.stop(str(exc).split("\n")[0])
            raise
        except ArmTimeout as exc:
            if not self.stop("the arm did not arrive in time"):
                raise RobotFault("%s\nStopAndClearBuffer() was refused: the controller or the "
                                 "driver is not running.\n%s" % (exc, RECOVERY_ZH)) from exc
            raise
        except (SafetyError, ConfigError):
            raise
        except Exception as exc:                # e.g. tm5.DriverError: send_script ok=False
            self.stop("a motion could not be sent")
            raise RobotFault("a motion script was refused by the driver (%s): the controller "
                             "or the driver stopped.\n%s" % (exc, RECOVERY_ZH)) from exc
        self._done(batch)

    # ---- wait mode "arrive" ----------------------------------------------------------
    def _run_arrive(self, batch: List[Motion], first: bool) -> None:
        before = self._start_pose()
        if first and before[2] < self.safe_z - 1.0:
            raise SafetyError("the arm is at Z %.1f, below safe_z %.0f: lift it with the robot "
                              "stick, then start again (nothing was sent)"
                              % (before[2], self.safe_z))
        for m in batch:
            self._send_script(m.script)
        self._wait_arrival(batch, before)

    def _start_pose(self) -> List[float]:
        """The arm's real pose now, from a message at most feedback_wait_s away."""
        t0, n0 = self._now(), self._feedback()[0]
        while True:
            count, state = self._feedback()
            pose = tool_pose_mm_deg(state)
            if pose is not None and count > n0:
                fault = robot_fault(state)
                if fault:
                    raise RobotFault("%s before anything was sent.\n%s" % (fault, RECOVERY_ZH))
                return pose
            if self._now() - t0 > self.feedback_wait:
                raise SafetyError("no new FeedbackState from the TM driver within %.1f s: nothing "
                                  "was sent. Restart the TM driver (terminal 1)"
                                  % self.feedback_wait)
            self._sleep(0.02)

    def _wait_arrival(self, batch: List[Motion], before: Sequence[float]) -> None:
        target = list(batch[-1].target)
        expected = sum(m.motion_s for m in batch)
        d0, a0 = pose_error(target, before)
        must_leave = (d0 <= SAME_POSE[0] and a0 <= SAME_POSE[1]
                      and any(math.dist(m.target[:3], before[:3]) > SAME_POSE[0]
                              for m in batch))
        left, good, seen, err, pct = False, 0, 0, (d0, a0), self.project_pct
        t0 = self._now()
        last = n0 = self._feedback()[0]
        t_msg, max_gap = t0, 0.0
        while True:
            self._sleep(0.02)
            t = self._now() - t0
            count, state = self._feedback()
            if count == last and self._now() - t_msg > self.feedback_stall:
                raise RobotFault("no FeedbackState from the TM driver for %.1f s while the arm "
                                 "moved (driver reconnecting or controller stopped); last seen "
                                 "%.1f mm from the target.\n%s"
                                 % (self._now() - t_msg, err[0], RECOVERY_ZH))
            refused = self._script_error()
            if refused:
                raise RobotFault("the robot refused a script: %s\n%s" % (refused, RECOVERY_ZH))
            if count != last:
                max_gap = max(max_gap, self._now() - t_msg)   # 12/15: real gaps
                last, seen, t_msg = count, seen + 1, self._now()
                fault = robot_fault(state)
                if fault:
                    raise RobotFault("%s after %.1f s of the motion (last seen %.1f mm from the "
                                     "target).\n%s" % (fault, t, err[0], RECOVERY_ZH))
                v = (state or {}).get("project_speed")
                pct = v if isinstance(v, int) and 1 <= v <= 100 else self.project_pct
                pose = tool_pose_mm_deg(state)
                err = pose_error(target, pose) if pose is not None else (math.inf, math.inf)
                if err[0] > SAME_POSE[0] or err[1] > SAME_POSE[1]:
                    left = True
                # at the reported speed: a nod passes its end pose once half-way through
                shortest = MIN_TIME_FRAC * sum(m.min_s for m in batch) * 100.0 / pct
                inside = err[0] <= self.arrive_mm and err[1] <= self.arrive_deg
                good = good + 1 if inside and t >= shortest and (left or not must_leave) else 0
                if good >= self.arrive_n:
                    self._note("arrived", seconds=round(t, 2), expected_s=round(expected, 2),
                               project_speed=pct, messages=count - n0, lines=len(batch),
                               err_mm=round(err[0], 3), err_deg=round(err[1], 3),
                               max_gap_s=round(max_gap, 3))
                    return
            timeout = self.tag_factor * expected * 100.0 / pct + self.tag_margin
            if t > timeout:
                raise ArmTimeout(
                    "the arm did not arrive within %.1f s (expected %.1f s at project speed "
                    "%d %%): last seen %.1f mm and %.1f deg from the target, %d messages. "
                    "The gripper was not moved." % (timeout, expected, pct, err[0], err[1], seen))

    def _run_tag(self, batch: List[Motion]) -> None:
        tag = self._last_tag % N_TAGS + 1
        self._last_tag = tag
        expected = sum(m.motion_s for m in batch)
        timeout = self.tag_factor * expected + self.tag_margin
        self._send_script("\r\n".join([m.script for m in batch] + ["QueueTag(%d)" % tag]))
        if not self._wait_tag(tag, timeout, expected):
            raise ArmTimeout("QueueTag(%d) not reported within %.1f s (expected %.1f s). "
                             "Check the arm; switch robot.wait_mode to \"fixed\" if the tag "
                             "never arrives." % (tag, timeout, expected))

    def _done(self, batch) -> None:
        """All motions of `batch` were sent and waited for."""
        self.settled = True
        self.last_motion = dict(mode=self.wait_mode, motion_s=sum(m.motion_s for m in batch),
                                wait_s=sum(m.wait_s for m in batch), end=time.monotonic())

    def _emit(self, m: Motion, first: bool = False) -> None:
        if self._batch is not None:
            self._batch.append(m)
        else:
            self._flush([m], first)

    # ---- motions --------------------------------------------------------------
    @staticmethod
    def _pose_str(p: Sequence[float]) -> str:
        return "%.2f, %.2f, %.2f, %.2f, %.2f, %.2f" % tuple(p)

    def ptp(self, pose: Sequence[float], blend_pct: int = 0) -> None:
        """`blend_pct` > 0: do not stop at this point, go on into the next motion (only in
        wait mode "arrive", where the next motion is already queued)."""
        self._refuse_if_stopped()
        pose = [float(v) for v in pose]
        self.check_target(pose)
        if pose[2] < self.safe_z:
            raise SafetyError("PTP target Z %.1f below safe_z %.1f: use Line near the table"
                              % (pose[2], self.safe_z))
        if self.pose is not None and self.pose[2] < self.safe_z - 1e-6:
            raise SafetyError("PTP from Z %.1f below safe_z %.1f: rise with Line first"
                              % (self.pose[2], self.safe_z))
        blend, free = self._blend(blend_pct)
        script = 'PTP("CPP",%s,%d,%d,%d,%s)' % (self._pose_str(pose), self.speed_pct,
                                                self.acc_ms, blend, free)
        first, self.pose = self.pose is None, pose
        # PTP time is not computed (joint space); t_ptp_s is both estimate and wait
        self._emit(Motion(script, self.t_ptp, self.t_ptp, 0.0, tuple(pose)), first)

    def _blend(self, value: float) -> Tuple[int, str]:
        """(blend value, last script parameter). Blended points also switch the precise
        positioning off (manual 9.6 / 9.7: true = disable it)."""
        n = int(round(value)) if self.wait_mode == "arrive" and self._batch is not None else 0
        return n, "true" if n else "false"

    def line(self, pose: Sequence[float], speed_mm_s: Optional[float] = None,
             min_time_s: float = 0.0, blend_mm: float = 0.0) -> None:
        """Straight-line move. `min_time_s`: lower bound for the duration estimate (a Line
        that mostly rotates the tool has almost no travel distance). `blend_mm`: corner
        radius at the end point (wait mode "arrive", inside a sequence), 0 = stop there."""
        self._refuse_if_stopped()
        pose = [float(v) for v in pose]
        self.check_target(pose)
        if self.pose is None:
            raise SafetyError("Line with unknown start pose: do a PTP (photo pose) first")
        v = float(speed_mm_s if speed_mm_s is not None else self.line_speed)
        if v <= 0:
            raise SafetyError("Line speed must be > 0, got %r" % v)
        dist = math.dist(self.pose[:3], pose[:3])
        blend, free = self._blend(blend_mm)
        script = 'Line("CAR",%s,%d,%d,%d,%s)' % (self._pose_str(pose), round(v), self.acc_ms,
                                                 blend, free)
        self.pose = pose
        motion = max(self.line_time(dist, v, blend > 0), float(min_time_s))
        self._emit(Motion(script, motion, motion + self.t_settle, dist / v, tuple(pose)))

    def line_time(self, dist_mm: float, speed_mm_s: float, blended: bool = False) -> float:
        """Estimated Line duration: travel time + acceleration time (a blended end point has
        no stop, so its acceleration is not counted)."""
        return dist_mm / speed_mm_s + (0.0 if blended else self.acc_ms / 1000.0)

    def line_wait(self, dist_mm: float, speed_mm_s: float) -> float:
        """Fixed-mode wait after a Line: duration + settle time."""
        return self.line_time(dist_mm, speed_mm_s) + self.t_settle

    def gripper(self, close: bool) -> None:
        if self._batch is not None:
            raise RuntimeError("gripper inside a sequence: set_io is not queued with motions")
        self._refuse_if_stopped()
        self._set_io(self.grip_close if close else self.grip_open)
        self.grip_closed = bool(close)
        self._sleep(self.t_grip)

    def clap(self, times: int, pause_s: float) -> None:
        """Attention signal (app/attention.py, 12/09): open / close the gripper `times`
        times through set_io, no motion, back to the state before (open when none was sent
        yet). The caller checks that the arm is still and holds no tile."""
        if self._batch is not None:
            raise RuntimeError("clap inside a sequence")
        self._refuse_if_stopped()
        if self.holding:
            raise SafetyError("clap refused: the gripper holds a tile")
        was = self.grip_closed
        first = not bool(was)                  # open or unknown: close first
        for _ in range(int(times)):
            self._set_io(self.grip_close if first else self.grip_open)
            self._sleep(pause_s)
            self._set_io(self.grip_open if first else self.grip_close)
            self._sleep(pause_s)
        self.grip_closed = bool(was) if was is not None else False

    def trigger_photo(self) -> None:
        """Take an image at the current pose (as in the HW3 TA template)."""
        if self._batch is not None:
            raise RuntimeError("trigger_photo inside a sequence")
        self._refuse_if_stopped()
        self._send_script("Vision_DoJob(job1)")
        self._sleep(self.t_photo)


def robot_fault(state: Optional[dict]) -> Optional[str]:
    """Why the controller cannot move now, from one FeedbackState (robot/feedback.state_of), or
    None. Seen on 12/14 in every message of normal runs: robot_error false, project_run true."""
    if not state:
        return None
    if state.get("robot_error") is True:
        return "the TM controller reports an error (FeedbackState robot_error)"
    if state.get("project_run") is False:
        return "the TMflow project is not running (FeedbackState project_run false)"
    return None


def convex_polygon(points, what: str = "robot.workspace_xy") -> List[Tuple[float, float]]:
    """Check a polygon (e.g. robot.workspace_xy): >= 3 [x, y] corners in order, convex."""
    if len(points) < 3 or not all(
            isinstance(p, list) and len(p) == 2 and all(
                isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
                for v in p) for p in points):
        raise ConfigError("%s must be a list of >= 3 [x, y] corners, got %r" % (what, points))
    poly = [(float(p[0]), float(p[1])) for p in points]
    n = len(poly)
    crosses = []
    for k in range(n):
        (ax, ay), (bx, by), (cx, cy) = poly[k], poly[(k + 1) % n], poly[(k + 2) % n]
        crosses.append((bx - ax) * (cy - by) - (by - ay) * (cx - bx))
    if not (all(c > 0 for c in crosses) or all(c < 0 for c in crosses)):
        raise ConfigError("%s must be a convex polygon with its corners in order around it, "
                          "got %r" % (what, points))
    return poly


_convex_polygon = convex_polygon          # old name


def inside_polygon(poly: Sequence[Tuple[float, float]], x: float, y: float) -> bool:
    """True if (x, y) is inside or on the edge of the convex polygon `poly`."""
    n = len(poly)
    sign = 0.0
    for k in range(n):
        (ax, ay), (bx, by) = poly[k], poly[(k + 1) % n]
        c = (bx - ax) * (y - ay) - (by - ay) * (x - ax)
        if abs(c) < 1e-9:
            continue
        if sign == 0.0:
            sign = c
        elif (c > 0) != (sign > 0):
            return False
    return True


class FakeArm(Arm):
    """Dry-run arm: records and prints the exact commands; moves nothing.

    `log` has one entry per script line; `packets` has one entry per
    send_script call (a whole sequence in "tag" mode).
    """
    MOVES_HARDWARE = False

    def __init__(self, cfg: Config, echo: bool = True):
        super().__init__(cfg)
        self.echo = echo
        self.log: List[str] = []
        self.packets: List[str] = []
        self.sim_time_s = 0.0

    def _send_script(self, script: str) -> None:
        self.packets.append(script)
        for line in script.split("\r\n"):
            self.log.append(line)
            if self.echo:
                print("[script] " + line)

    def _set_io(self, state: float) -> None:
        self.log.append("set_io(%.1f)" % state)
        if self.echo:
            print("[gripper] %s" % ("CLOSE" if state == self.grip_close else "OPEN"))

    def _sleep(self, seconds: float) -> None:
        self.sim_time_s += seconds

    def _wait_tag(self, tag: int, timeout_s: float, expected_s: float) -> bool:
        if self.echo:
            print("[wait] QueueTag(%d): expected %.1f s, timeout %.1f s"
                  % (tag, expected_s, timeout_s))
        self.sim_time_s += expected_s + self.t_settle    # one settle at the end
        return True

    def _run_arrive(self, batch, first: bool) -> None:
        for m in batch:
            self._send_script(m.script)
        expected = sum(m.motion_s for m in batch)
        if self.echo:
            print("[wait] until the arm has arrived: expected %.1f s" % expected)
        self.sim_time_s += expected + ARRIVE_LATENCY_S


ARRIVE_LATENCY_S = 0.2             # estimate: 3 feedback messages + the send (dry run only)
