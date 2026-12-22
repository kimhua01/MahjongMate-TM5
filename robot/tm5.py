"""TM5Arm: the real arm, on top of robot/arm.py.

robot/arm.py builds and checks every TM script; TM5Arm only delivers them through
the TM driver's ROS2 services, like the HW3 send_script.py:
  send_script  (tm_msgs/SendScript: script)            PTP / Line / Vision_DoJob / QueueTag
  set_io       (tm_msgs/SetIO: module 1, type 1, pin 0, state 1.0 close / 0.0 open)
  wait mode "tag": TMSTA SubCmd 01 on the sta_response topic, or by asking ask_sta
                   (names and fields unverified until the QueueTag test; found by name at run time)
`TmDriver` is the thin rclpy part (one node). rclpy and tm_msgs are imported only
when a TmDriver is made, so this module imports on any laptop and nothing moves
on import. The same node also carries the image subscriptions
(`TmDriver.image_source(topic)`: usb_cam image_raw, TM camera techman_image), so the
whole program has one node and one spin.

Same calls as tools/t1_8_queuetag.Ros and tools/pick_test.LabRos (tested at the lab
on 11/23 and 11/26 for send_script; set_io as in HW3). Those tools are in the lab03
zip and stay unchanged.
"""
from __future__ import annotations

import sys
import time
from typing import Callable, Optional

from common.config import Config
from .arm import Arm

TM_MSGS_PATH = "/home/robot/colcon_ws/install/tm_msgs/lib/python3.6/site-packages"  # as HW3


def _find(table, suffix: str) -> Optional[str]:
    hits = [n for n in table if n.rstrip("/").endswith(suffix)]
    return sorted(hits, key=len)[0] if hits else None


def tag_done(tag: int, text: str) -> bool:
    """True if a TMSTA SubCmd 01 text says tag `tag` is done, e.g. '01,02,true'."""
    import re
    tokens = [t for t in re.split(r"[\s,;:{}()\[\]'\"=]+", text.lower()) if t]
    return any(tok == "true" and i > 0 and tokens[i - 1].isdigit()
               and int(tokens[i - 1]) == tag for i, tok in enumerate(tokens))


def init_ros(rclpy) -> None:
    """rclpy.init() without rclpy's own Ctrl+C handler: that handler shuts the node down at
    once, so StopAndClearBuffer() could not be sent any more (12/11). Python's
    normal KeyboardInterrupt stays."""
    try:
        from rclpy.signals import SignalHandlerOptions
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    except (ImportError, TypeError):           # older rclpy
        rclpy.init()


class DriverError(RuntimeError):
    """A driver service did not answer or said ok = false. Stop and check the arm."""


class TmDriver:
    """rclpy client of the TM driver (lab PC only). `log(kind, **data)` records every call."""

    def __init__(self, log: Callable = None, wait_s: float = 5.0,
                 node_name: str = "mahjongmate"):
        import rclpy
        if TM_MSGS_PATH not in sys.path:
            sys.path.append(TM_MSGS_PATH)
        import tm_msgs.msg as msg
        import tm_msgs.srv as srv
        self.rclpy = rclpy
        self.log = log or (lambda kind, **data: None)
        if not rclpy.ok():
            init_ros(rclpy)
        self.node = rclpy.create_node(node_name)
        self.spin(2.0)                                 # let discovery settle
        services = dict(self.node.get_service_names_and_types())
        topics = dict(self.node.get_topic_names_and_types())
        self.SendScript, self.SetIO = srv.SendScript, srv.SetIO
        self.AskSta = getattr(srv, "AskSta", None)
        StaResponse = getattr(msg, "StaResponse", None)
        self.names = dict(send_script=_find(services, "send_script"),
                          set_io=_find(services, "set_io"),
                          ask_sta=_find(services, "ask_sta"),
                          sta_response=_find(topics, "sta_response"),
                          sct_response=_find(topics, "sct_response"))
        self.log("driver_names", **self.names)
        for need in ("send_script", "set_io"):
            if self.names[need] is None:
                raise DriverError("no %s service found. Is the TM driver running (terminal 1)?"
                                  % need)
        self.send_cli = self.node.create_client(self.SendScript, self.names["send_script"])
        self.io_cli = self.node.create_client(self.SetIO, self.names["set_io"])
        for cli, name in ((self.send_cli, "send_script"), (self.io_cli, "set_io")):
            if not cli.wait_for_service(timeout_sec=wait_s):
                raise DriverError("%s service not available after %.0f s" % (name, wait_s))
        self.ask_cli = None
        if self.names["ask_sta"] and self.AskSta is not None:
            self.ask_cli = self.node.create_client(self.AskSta, self.names["ask_sta"])
        self.sta_msgs = []
        if self.names["sta_response"] and StaResponse is not None:
            self.node.create_subscription(StaResponse, self.names["sta_response"], self._on_sta, 50)
        # 12/15: the robot's reply to every script (TMSCT "OK" / "ERROR;n", CPERR). Field
        # names of tm_msgs/SctResponse (id, script) unverified on our driver: logged; a text
        # with ERROR or CPERR stops the arrival wait (robot/arm.py RobotFault)
        self.sct_errors: list = []
        SctResponse = getattr(msg, "SctResponse", None)
        if self.names["sct_response"] and SctResponse is not None:
            self.node.create_subscription(SctResponse, self.names["sct_response"],
                                          self._on_sct, 50)
        self.topics = topics
        self.feedback = None                 # robot/feedback.FeedbackWatch, see watch_feedback

    def watch_feedback(self, topic_suffix: str):
        """Subscribe to the driver's FeedbackState (project speed, TCP pose)."""
        from .feedback import make_watch
        self.feedback = make_watch(self.node, self.topics, topic_suffix)
        self.log("feedback_topic", name=None if self.feedback is None else self.feedback.name)
        return self.feedback

    # ---- services --------------------------------------------------------------
    def _call(self, cli, req, timeout: float):
        fut = cli.call_async(req)
        self.rclpy.spin_until_future_complete(self.node, fut, timeout_sec=timeout)
        return fut.result()

    def send(self, script: str) -> None:
        req = self.SendScript.Request()
        if hasattr(req, "id"):
            req.id = "mahjongmate"
        req.script = script
        res = self._call(self.send_cli, req, 5.0)
        ok = getattr(res, "ok", None) if res is not None else None
        self.log("send_script", script=script, ok=ok)
        if res is None or ok is False:
            raise DriverError("send_script failed (reply %r)" % (res,))

    def set_io(self, state: float) -> None:
        req = self.SetIO.Request()
        req.module, req.type, req.pin, req.state = 1, 1, 0, float(state)
        res = self._call(self.io_cli, req, 5.0)
        ok = getattr(res, "ok", None) if res is not None else None
        # TCP pose and project speed when the gripper command is sent (did the arm
        # arrive before set_io? The command goes through the listen-node queue as DO)
        self.log("set_io", state=state, ok=ok,
                 feedback=None if self.feedback is None else self.feedback.latest())
        if res is None or ok is False:
            raise DriverError("set_io failed (reply %r)" % (res,))

    def _on_sct(self, m) -> None:
        text = "%s %s" % (getattr(m, "id", ""), getattr(m, "script", ""))
        self.log("sct_response", text=text.strip())
        if "ERROR" in text.upper() or "CPERR" in text.upper():
            self.sct_errors.append(text.strip())

    def script_error(self) -> Optional[str]:
        """The first refused-script reply not yet reported, or None."""
        return self.sct_errors.pop(0) if self.sct_errors else None

    def _on_sta(self, m) -> None:
        self.sta_msgs.append("%s,%s" % (getattr(m, "subcmd", "?"), getattr(m, "subdata", "?")))

    def _ask(self, tag: int) -> Optional[str]:
        req = self.AskSta.Request()
        if hasattr(req, "subcmd"):
            req.subcmd = "01"
        if hasattr(req, "subdata"):
            req.subdata = "%02d" % tag
        if hasattr(req, "wait_time"):
            req.wait_time = 0.5
        res = self._call(self.ask_cli, req, 2.0)
        return None if res is None else "%s,%s" % (getattr(res, "subcmd", "?"),
                                                   getattr(res, "subdata", "?"))

    def wait_tag(self, tag: int, timeout_s: float, ask_period_s: float = 0.5) -> bool:
        """True when the driver reports QueueTag `tag` done (topic or ask_sta)."""
        t0, n0, next_ask = time.time(), len(self.sta_msgs), time.time()
        while time.time() - t0 < timeout_s:
            self.spin(0.05)
            if any(tag_done(tag, t) for t in self.sta_msgs[n0:]):
                self.log("tag", tag=tag, after_s=round(time.time() - t0, 2), via="topic")
                return True
            if self.ask_cli is not None and time.time() >= next_ask:
                next_ask = time.time() + ask_period_s
                text = self._ask(tag)
                if text and tag_done(tag, text):
                    self.log("tag", tag=tag, after_s=round(time.time() - t0, 2), via="ask_sta")
                    return True
        self.log("tag_timeout", tag=tag, timeout_s=timeout_s)
        return False

    # ---- images on the same node -----------------------------------------------
    def image_source(self, topic: str):
        """RosImageSource on this node (vision/hand_camera.py), best-effort sensor QoS."""
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import Image
        from vision.hand_camera import RosImageSource
        return RosImageSource(self.node, topic, self.spin, Image, qos_profile_sensor_data)

    def spin(self, seconds: float) -> None:
        end = time.time() + seconds
        while time.time() < end:
            self.rclpy.spin_once(self.node, timeout_sec=0.02)

    def close(self) -> None:
        self.node.destroy_node()
        if self.rclpy.ok():
            self.rclpy.shutdown()


class TM5Arm(Arm):
    """The real left arm. `driver` = TmDriver (tests pass a fake with the same methods).

    Arm.__init__ refuses a config marked robot.dry_run_only (FAKE values).
    `_sleep` spins the node, so image callbacks keep running during fixed waits.
    """
    MOVES_HARDWARE = True

    def __init__(self, cfg: Config, driver, ask_period_s: float = 0.5):
        super().__init__(cfg)
        self.driver = driver
        self.ask_period = ask_period_s
        self.log = []                       # every script line sent, as FakeArm.log

    def _send_script(self, script: str) -> None:
        self.driver.send(script)
        self.log.extend(script.split("\r\n"))

    def _set_io(self, state: float) -> None:
        self.driver.set_io(state)
        self.log.append("set_io(%.1f)" % state)

    def _sleep(self, seconds: float) -> None:
        self.driver.spin(seconds)

    def _script_error(self):
        f = getattr(self.driver, "script_error", None)
        return f() if f is not None else None

    def _feedback(self):
        w = getattr(self.driver, "feedback", None)
        return (0, None) if w is None else (w.count, w.latest())

    def _note(self, kind: str, **data) -> None:
        log = getattr(self.driver, "log", None)
        if log is not None:
            log(kind, **data)

    def _wait_tag(self, tag: int, timeout_s: float, expected_s: float) -> bool:
        return bool(self.driver.wait_tag(tag, timeout_s, self.ask_period))
