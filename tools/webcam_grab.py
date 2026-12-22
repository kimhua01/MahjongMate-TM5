"""Save webcam frames for the hand webcam setup. Nothing moves.

Source "ros" (default, config vision.hand_camera.source): frames from the usb_cam
node on topic image_raw (usb_cam must run in its own terminal):
  python3 tools/webcam_grab.py grab --out data/lab_MMDD/webcam --name row_17
        -> row_17.png + size, encoding, seconds from request to each of 5 new frames
Source "opencv" (fallback, only while usb_cam is NOT running):
  python3 tools/webcam_grab.py list                         which device indexes open
  python3 tools/webcam_grab.py grab --source opencv --device 0 --out ... --name row_17
        asks for 1920 x 1080 MJPG unless --width / --height / --fourcc are given

Prints what the camera really delivers. Never overwrites a file: an existing
name stops the program.
"""
from __future__ import annotations

import argparse
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import cv2  # noqa: E402

from common.config import DEFAULT_PATH, Config  # noqa: E402
from vision import hand_camera  # noqa: E402
from vision.hand_camera import CameraError, fourcc_text, open_capture, timed_reads  # noqa: E402


def cmd_list(max_index: int) -> int:
    found = 0
    for k in range(max_index + 1):
        cap = cv2.VideoCapture(k)
        if cap.isOpened():
            ok, frame = cap.read()
            shape = "%d x %d" % (frame.shape[1], frame.shape[0]) if ok else "no image"
            print("device %d: opens, %s" % (k, shape))
            found += 1
        cap.release()
    if not found:
        print("no webcam found on devices 0..%d" % max_index)
    return 0 if found else 1


def cmd_grab(args) -> int:
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, args.name + ".png")
    if os.path.exists(path):
        print("STOP: %s exists; use another --name" % path, file=sys.stderr)
        return 1
    if args.source == "ros":
        return grab_ros(args, path)
    if args.device is None:
        print("STOP: --source opencv needs --device N (python3 tools/webcam_grab.py list)",
              file=sys.stderr)
        return 1
    try:
        cap = open_capture(args.device, args.width, args.height, args.fourcc)
    except CameraError as exc:
        print("STOP: %s" % exc, file=sys.stderr)
        return 1
    try:
        times = timed_reads(cap, 5)            # also flushes old frames
        ok, frame = cap.read()
        if not ok or frame is None:
            print("STOP: no image from device %d" % args.device, file=sys.stderr)
            return 1
        cv2.imwrite(path, frame)
        h, w = frame.shape[:2]
        print("saved %s  size %d x %d  format %s  read times %s s"
              % (path, w, h, fourcc_text(cap), " ".join("%.2f" % t for t in times)))
        if (w, h) != (args.width, args.height):
            print("NOTE: asked for %d x %d, got %d x %d" % (args.width, args.height, w, h))
    finally:
        cap.release()
    return 0


def grab_ros(args, path) -> int:
    """5 frames, each newer than its request; the last one is saved."""
    try:
        node = hand_camera.RosNode()
    except ImportError as exc:
        print("STOP: ROS 2 Python packages not found (%s). Source ROS 2 first, or use "
              "--source opencv with usb_cam stopped" % exc, file=sys.stderr)
        return 1
    try:
        src = node.source(args.topic)
        afters, frame, msg_enc = [], None, None
        for _ in range(5):
            frame, after, _ = src.frame_after(src.clock(), args.timeout)
            afters.append(after)
        msg_enc = getattr(src.last[1], "encoding", "?")
        cv2.imwrite(path, frame)
        h, w = frame.shape[:2]
        print("saved %s  size %d x %d  source ros  topic %s  encoding %s  seconds to a new "
              "frame %s" % (path, w, h, args.topic, msg_enc,
                            " ".join("%.2f" % t for t in afters)))
        if (w, h) != (args.width, args.height):
            print("NOTE: config asks for %d x %d, got %d x %d"
                  % (args.width, args.height, w, h))
    except CameraError as exc:
        print("STOP: %s" % exc, file=sys.stderr)
        return 1
    finally:
        node.close()
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("list")
    p.add_argument("--max-index", type=int, default=5)
    cam = Config.load(DEFAULT_PATH)
    g = sub.add_parser("grab")
    g.add_argument("--source", choices=hand_camera.SOURCES,
                   default=cam.get("vision.hand_camera.source", str))
    g.add_argument("--device", type=int, help="opencv only")
    g.add_argument("--topic", default=cam.get("vision.hand_camera.ros_topic", str),
                   help="ros only")
    g.add_argument("--timeout", type=float,
                   default=cam.get("vision.hand_camera.ros_timeout_s", float), help="ros only")
    g.add_argument("--out", required=True)
    g.add_argument("--name", required=True)
    g.add_argument("--width", type=int, default=cam.get("vision.hand_camera.width", int))
    g.add_argument("--height", type=int, default=cam.get("vision.hand_camera.height", int))
    g.add_argument("--fourcc", default="MJPG", help="opencv only")
    args = ap.parse_args(argv)
    return cmd_list(args.max_index) if args.cmd == "list" else cmd_grab(args)


if __name__ == "__main__":
    sys.exit(main())
