"""QueueTag test: does the TM driver report QueueTag, and how?

Run on the lab PC from the MahjongMate folder, in a terminal where the ROS2
workspace with the TM driver is sourced (as for HW3), and the TM driver is
running and connected to the LEFT arm.

  python3 tools/t1_8_queuetag.py --dry-run run   any computer: print the scripts, no ROS
  python3 tools/t1_8_queuetag.py discover        list the driver's services / topics (no motion)
  python3 tools/t1_8_queuetag.py ask 1           one TMSTA SubCmd 01 query for tag 1 (no motion)
  python3 tools/t1_8_queuetag.py run             MOVES THE ARM (asks you to type YES first)

"run" does three tests at the HW3 photo pose (Z 730, then Line down 30 mm and back):
  A  "PTP(...)" sent alone, then "QueueTag(1)" sent alone      -> is a tag reported at all?
  B  one script "Line down \\r\\n Line up \\r\\n QueueTag(n)"  -> multi-line script + tag
     (this is exactly what robot.wait_mode "tag" sends)
  C  same as B but QueueTag waits on a tag that never comes:   -> timeout handling (no motion)
Every reply is recorded with its time in data/lab_MMDD/t1_8_queuetag_HHMMSS.json.
Bring that file back. The test passes if A and B both report their tag.

Uncertain (that is why we test): the driver's service / topic names and the
fields of tm_msgs AskSta / StaResponse. The script finds them by name and
records raw messages, so the result is useful even if a guess is wrong.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from common.config import Config  # noqa: E402
from robot.arm import Arm, ArmTimeout, FakeArm, SafetyError  # noqa: E402

CONFIG = os.path.join(HERE, "config", "t1_8_queuetag.json")

# Printed before "Type YES" (11/21: required for the real run).
CHECKLIST = (
    "You ran the dry run first: python3 tools/t1_8_queuetag.py --dry-run run",
    "Nothing is under the gripper or in the arm's path (no tiles, hands, cables).",
    "One person has a hand on the emergency stop.",
)


class Recorder:
    def __init__(self, prefix: str = "t1_8_queuetag"):
        self.t0 = time.time()
        self.prefix = prefix
        self.events = []

    def __call__(self, kind, **data):
        e = dict(t=round(time.time() - self.t0, 3), event=kind, **data)
        self.events.append(e)
        print("[%7.3f s] %s %s" % (e["t"], kind, json.dumps(data, ensure_ascii=False)))

    def save(self, extra):
        folder = os.path.join(HERE, "data", "lab_" + time.strftime("%m%d"))
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, "%s_%s.json" % (self.prefix, time.strftime("%H%M%S")))
        k = 1
        while os.path.exists(path):                  # never overwrite a result
            k += 1
            path = os.path.join(folder, "%s_%s_%d.json" % (self.prefix, time.strftime("%H%M%S"), k))
        with open(path, "w", encoding="utf-8") as fp:
            json.dump(dict(extra, events=self.events), fp, indent=1, ensure_ascii=False)
        print("\nSaved: %s  <- bring this file back" % path)
        return path


def tag_done(tag: int, text: str) -> bool:
    """True if a TMSTA SubCmd 01 text says tag `tag` is done, e.g. '01,02,true'."""
    # The tag is the number right before "true" (the leading "01" is the SubCmd).
    tokens = [t for t in re.split(r"[\s,;:{}()\[\]'\"=]+", text.lower()) if t]
    return any(tok == "true" and i > 0 and tokens[i - 1].isdigit()
               and int(tokens[i - 1]) == tag for i, tok in enumerate(tokens))


# ---- ROS2 side (imported only when needed: nothing runs on import) -----------
class Ros:
    def __init__(self, rec: Recorder, wait_s: float):
        import rclpy
        sys.path.append('/home/robot/colcon_ws/install/tm_msgs/lib/python3.6/site-packages')
        import tm_msgs.srv as srv
        import tm_msgs.msg as msg
        self.rclpy, self.rec = rclpy, rec
        from robot.tm5 import init_ros
        init_ros(rclpy)                              # Ctrl+C must still reach the arm
        self.node = rclpy.create_node("t1_8_queuetag")
        end = time.time() + 2.0                      # let discovery settle
        while time.time() < end:
            rclpy.spin_once(self.node, timeout_sec=0.1)
        self.services = dict(self.node.get_service_names_and_types())
        self.topics = dict(self.node.get_topic_names_and_types())
        self.SendScript = getattr(srv, "SendScript")
        self.AskSta = getattr(srv, "AskSta", None)
        self.StaResponse = getattr(msg, "StaResponse", None)
        self.send_name = self._find(self.services, "send_script")
        self.ask_name = self._find(self.services, "ask_sta")
        self.sta_name = self._find(self.topics, "sta_response")
        rec("names", send_script=self.send_name, ask_sta=self.ask_name,
            sta_response=self.sta_name, AskSta_type=self.AskSta is not None,
            StaResponse_type=self.StaResponse is not None)
        if self.send_name is None:
            raise SystemExit("No send_script service found. Is the TM driver running?")
        self.send_cli = self.node.create_client(self.SendScript, self.send_name)
        self.ask_cli = None
        if self.ask_name and self.AskSta is not None:
            self.ask_cli = self.node.create_client(self.AskSta, self.ask_name)
        self.sta_msgs = []
        if self.sta_name and self.StaResponse is not None:
            self.node.create_subscription(self.StaResponse, self.sta_name, self._on_sta, 50)
        if not self.send_cli.wait_for_service(timeout_sec=wait_s):
            raise SystemExit("send_script service not available after %.0f s" % wait_s)

    @staticmethod
    def _find(table, suffix):
        hits = [n for n in table if n.rstrip("/").endswith(suffix)]
        return sorted(hits, key=len)[0] if hits else None

    def _on_sta(self, m):
        text = "%s,%s" % (getattr(m, "subcmd", "?"), getattr(m, "subdata", "?"))
        self.sta_msgs.append((time.time(), text))
        self.rec("sta_response", text=text, raw=str(m))

    def spin(self, seconds):
        end = time.time() + seconds
        while time.time() < end:
            self.rclpy.spin_once(self.node, timeout_sec=0.02)

    def call(self, cli, req, timeout):
        fut = cli.call_async(req)
        self.rclpy.spin_until_future_complete(self.node, fut, timeout_sec=timeout)
        return fut.result()

    def send(self, script):
        req = self.SendScript.Request()
        if hasattr(req, "id"):
            req.id = "t18"
        req.script = script
        res = self.call(self.send_cli, req, 5.0)
        ok = getattr(res, "ok", None) if res is not None else None
        self.rec("send_script", script=script, reply=str(res), ok=ok)
        if res is None or ok is False:
            raise RuntimeError("send_script failed (reply %r)" % (res,))

    def ask(self, tag):
        if self.ask_cli is None:
            return None
        req = self.AskSta.Request()
        if hasattr(req, "subcmd"):
            req.subcmd = "01"
        if hasattr(req, "subdata"):
            req.subdata = "%02d" % tag
        if hasattr(req, "wait_time"):
            req.wait_time = 0.5
        res = self.call(self.ask_cli, req, 2.0)
        text = None if res is None else "%s,%s" % (getattr(res, "subcmd", "?"),
                                                   getattr(res, "subdata", "?"))
        self.rec("ask_sta", tag=tag, text=text, raw=str(res))
        return text

    def wait_tag(self, tag, timeout_s, ask_period):
        """Wait for tag `tag` on the topic or by asking. Returns (seconds, source) or None."""
        t0 = time.time()
        n0 = len(self.sta_msgs)
        next_ask = t0
        while time.time() - t0 < timeout_s:
            self.spin(0.05)
            for _, text in self.sta_msgs[n0:]:
                if tag_done(tag, text):
                    return time.time() - t0, "sta_response topic"
            if self.ask_cli is not None and time.time() >= next_ask:
                next_ask = time.time() + ask_period
                text = self.ask(tag)
                if text and tag_done(tag, text):
                    return time.time() - t0, "ask_sta service"
        return None

    def close(self):
        self.node.destroy_node()
        self.rclpy.shutdown()


class RosArm(Arm):
    """Arm that sends through the TM driver; used only by this test (TM5Arm came later)."""

    def __init__(self, cfg, ros: Ros, ask_period: float):
        super().__init__(cfg)
        self.ros, self.ask_period = ros, ask_period
        self.results = []

    def _send_script(self, script):
        self.ros.send(script)

    def _set_io(self, state):
        raise RuntimeError("the gripper is not used in this test")

    def _sleep(self, seconds):
        self.ros.spin(seconds)

    def _wait_tag(self, tag, timeout_s, expected_s):
        got = self.ros.wait_tag(tag, timeout_s, self.ask_period)
        self.results.append(dict(tag=tag, expected_s=round(expected_s, 2),
                                 timeout_s=round(timeout_s, 2),
                                 reported_after_s=None if got is None else round(got[0], 2),
                                 source=None if got is None else got[1]))
        self.ros.rec("tag_result", **self.results[-1])
        return got is not None


# ---- the test ------------------------------------------------------------------
def plan(cfg):
    pose = cfg.get_vector("t1_8.test_pose", 6)
    low = list(pose)
    low[2] -= cfg.get("t1_8.line_dz_mm", float)
    return pose, low


def dry_run(cfg) -> int:
    arm = FakeArm(cfg)
    pose, low = plan(cfg)
    print("--- Test A: PTP alone, then QueueTag alone (two send_script calls)")
    print('[script] PTP("CPP",%s,...)  then  [script] QueueTag(1)' % Arm._pose_str(pose))
    print("--- Test B: one multi-line script (wait_mode \"tag\")")
    arm.ptp(pose)
    with arm.sequence():
        arm.line(low)
        arm.line(pose)
    print("--- Test C: QueueTag on a tag that never comes -> timeout (no motion)")
    return 0


def run(cfg, rec: Recorder) -> int:
    pose, low = plan(cfg)
    for p in (pose, low):
        Arm.check_target(FakeArm(cfg, echo=False), p)
    print("This test MOVES THE LEFT ARM: PTP to %s (speed %d %%), Line down %.0f mm and back."
          % (pose, cfg.get("robot.speed_pct", int), pose[2] - low[2]))
    print("Before you type YES, all of these must be true:")
    for i, item in enumerate(CHECKLIST, 1):
        print("  %d. %s" % (i, item))
    if input("Type YES to start: ").strip() != "YES":
        print("Not started.")
        return 1
    rec("checklist_confirmed", items=CHECKLIST)
    ros = Ros(rec, cfg.get("t1_8.service_wait_s", float))
    period = cfg.get("t1_8.ask_period_s", float)
    summary = {}
    try:
        # A: separate scripts
        t_send = time.time()
        ros.send('PTP("CPP",%s,%d,%d,0,false)' % (Arm._pose_str(pose),
                                                  cfg.get("robot.speed_pct", int),
                                                  cfg.get("robot.acc_ms", int)))
        ros.send("QueueTag(1)")
        got = ros.wait_tag(1, 30.0, period)
        summary["A"] = dict(tag_reported=got is not None,
                            after_s=None if got is None else round(time.time() - t_send, 2),
                            source=None if got is None else got[1])
        rec("result_A", **summary["A"])
        if got is None:
            print("A: no tag seen in 30 s. Waiting 6 s for the PTP to finish, then test B.")
            ros.spin(6.0)
        # B: our real path (one multi-line script + QueueTag via robot.arm)
        arm = RosArm(cfg, ros, period)
        arm.pose = list(pose)                      # the arm is at the test pose after A
        arm._last_tag = 1                          # next tag = 2
        try:
            with arm.sequence():
                arm.line(low)
                arm.line(pose)
            summary["B"] = dict(arm.results[-1], passed=True)
        except ArmTimeout as exc:
            summary["B"] = dict(arm.results[-1], passed=False, error=str(exc))
        rec("result_B", **summary["B"])
        # C: a tag that is never queued -> must time out (no motion)
        got = ros.wait_tag(15, 3.0, period)
        summary["C"] = dict(timed_out=got is None)
        rec("result_C", **summary["C"])
    finally:
        rec.save(dict(test="QueueTag test", config=cfg.source, summary=summary,
                      names=dict(send_script=ros.send_name, ask_sta=ros.ask_name,
                                 sta_response=ros.sta_name)))
        ros.close()
    passed = summary.get("A", {}).get("tag_reported") and summary.get("B", {}).get("passed")
    print("\nTest %s" % ("PASSED: tags are reported" if passed else "NOT passed (see the file)"))
    return 0 if passed else 2


def discover(rec: Recorder) -> int:
    ros = Ros(rec, 2.0)
    try:
        print("\nServices:")
        for n, t in sorted(ros.services.items()):
            print("  %-40s %s" % (n, ", ".join(t)))
        print("Topics:")
        for n, t in sorted(ros.topics.items()):
            print("  %-40s %s" % (n, ", ".join(t)))
        for name in ("SendScript", "AskSta"):
            cls = getattr(ros, name, None)
            if cls is not None:
                print("%s request fields: %s" % (name, list(cls.Request.get_fields_and_field_types())))
                print("%s response fields: %s" % (name, list(cls.Response.get_fields_and_field_types())))
        if ros.StaResponse is not None:
            print("StaResponse fields: %s" % list(ros.StaResponse.get_fields_and_field_types()))
    finally:
        rec.save(dict(test="QueueTag discover", services=ros.services, topics=ros.topics))
        ros.close()
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["run", "discover", "ask"])
    ap.add_argument("tag", nargs="?", type=int, default=1)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--config", default=CONFIG)
    args = ap.parse_args(argv)
    cfg = Config.load(args.config)
    try:
        if args.dry_run:
            return dry_run(cfg)
        rec = Recorder()
        if args.what == "discover":
            return discover(rec)
        if args.what == "ask":
            ros = Ros(rec, 2.0)
            try:
                ros.ask(args.tag)
            finally:
                rec.save(dict(test="QueueTag ask", tag=args.tag))
                ros.close()
            return 0
        return run(cfg, rec)
    except SafetyError as exc:
        print("SAFETY STOP: %s" % exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
