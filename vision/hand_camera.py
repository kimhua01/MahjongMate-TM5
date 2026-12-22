"""Fixed USB webcam that reads ONLY the robot's hand row (11/29).

Two sources (config vision.hand_camera.source, 11/30):
  "ros"    (default) frames from the usb_cam node (ros-drivers/usb_cam, listed for
           the webcam in reference/course/Equipment Information.pdf):
             ros2 run usb_cam usb_cam_node_exe --ros-args --params-file <params.yaml>
           We subscribe to vision.hand_camera.ros_topic (image_raw) and convert the
           sensor_msgs/Image like reference/hw3 image_sub.py imgmsg_to_bgr (no
           cv_bridge, no new packages). Only a frame that arrived after the request
           (and, when its header stamp is wall-clock time, was taken after it) is used.
  "opencv" fallback: cv2.VideoCapture on device_index with width, height, fourcc
           (e.g. 1920 x 1080 MJPG). Must not run while usb_cam has the device open.
The webcam is read only while the arm is at the photo pose; anywhere else the
arm may block the view, so `grab()` refuses. Opening the camera moves nothing.
rclpy / sensor_msgs are imported only when a real ROS node is made.
"""
from __future__ import annotations

import sys
import time
from typing import Callable, Optional, Sequence

import cv2
import numpy as np

from common.config import Config, ConfigError

SOURCES = ("ros", "opencv")
COMMON_KEYS = ["vision.hand_camera.source", "vision.hand_camera.width",
               "vision.hand_camera.height"]
OPENCV_KEYS = ["vision.hand_camera.device_index", "vision.hand_camera.fourcc"]
ROS_KEYS = ["vision.hand_camera.ros_topic", "vision.hand_camera.ros_timeout_s"]
KEYS = COMMON_KEYS + OPENCV_KEYS                    # opencv source (kept for old callers)

class CameraError(Exception):
    """The webcam could not be opened, or did not deliver the requested image."""


def default_backend() -> int:
    return cv2.CAP_V4L2 if sys.platform.startswith("linux") else cv2.CAP_ANY


def open_capture(index: int, width: int, height: int, fourcc: str,
                 factory: Optional[Callable] = None):
    """Open a cv2.VideoCapture with the requested format; check what the camera gives."""
    if len(fourcc) != 4:
        raise ConfigError("fourcc must have 4 characters, got %r" % fourcc)
    cap = (factory or cv2.VideoCapture)(index, default_backend())
    if not cap.isOpened():
        raise CameraError("webcam %d could not be opened (wrong device index? cable?)" % index)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


def fourcc_text(cap) -> str:
    v = int(cap.get(cv2.CAP_PROP_FOURCC))
    return "".join(chr((v >> (8 * k)) & 0xFF) for k in range(4))


# ---- sensor_msgs/Image -> BGR (as reference/hw3 image_sub.py) -----------------------
_CHANNELS = {"mono8": 1, "8uc1": 1, "bgr8": 3, "rgb8": 3, "8uc3": 3, "bgra8": 4, "rgba8": 4,
             "yuv422_yuy2": 2, "yuyv": 2, "yuv422": 2, "uyvy": 2}


def imgmsg_to_bgr(msg) -> np.ndarray:
    """sensor_msgs/Image -> BGR numpy image without cv_bridge.

    Same as HW3 image_sub.imgmsg_to_bgr, plus the two packed YUV 4:2:2 encodings of
    sensor_msgs (yuv422_yuy2 = YUYV, yuv422 = UYVY); any other encoding stops with
    CameraError instead of being read as 3 channels.
    """
    enc = str(msg.encoding).lower()
    if enc not in _CHANNELS:
        raise CameraError("image encoding %r is not supported (supported: %s)"
                          % (msg.encoding, ", ".join(sorted(_CHANNELS))))
    ch = _CHANNELS[enc]
    buf = msg.data
    if not isinstance(buf, (bytes, bytearray)):
        buf = bytes(bytearray(buf))
    arr = np.frombuffer(buf, np.uint8)
    step = msg.step if msg.step else msg.width * ch
    if arr.size < msg.height * step:
        raise CameraError("image message too short: %d bytes for %d x %d (step %d)"
                          % (arr.size, msg.width, msg.height, step))
    img = arr[:msg.height * step].reshape(msg.height, step)[:, :msg.width * ch]
    img = img.reshape(msg.height, msg.width, ch)
    if ch == 1:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if ch == 2:
        code = cv2.COLOR_YUV2BGR_YUYV if enc in ("yuv422_yuy2", "yuyv") else cv2.COLOR_YUV2BGR_UYVY
        return cv2.cvtColor(img, code)
    if enc == "rgb8":
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    if enc == "rgba8":
        return cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
    if ch == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img.copy()


def stamp_s(msg) -> Optional[float]:
    """Header stamp in seconds, or None when the message has none (0)."""
    st = getattr(getattr(msg, "header", None), "stamp", None)
    if st is None:
        return None
    t = float(getattr(st, "sec", 0)) + float(getattr(st, "nanosec", 0)) * 1e-9
    return t if t > 0 else None


class RosImageSource:
    """Keeps the newest sensor_msgs/Image of one topic; `frame_after(t)` waits for a newer one.

    `node` needs create_subscription(type, topic, callback, qos); `spin(seconds)` runs
    the callbacks. Both are injected in tests (no ROS on the laptop). `clock` gives
    wall-clock seconds (time.time).
    """

    def __init__(self, node, topic: str, spin: Callable[[float], None], msg_type=None,
                 qos=None, clock: Callable[[], float] = time.time):
        self.topic, self.spin, self.clock = topic, spin, clock
        self.last = None                              # (receive time, msg)
        self.count = 0
        node.create_subscription(msg_type, topic, self._on_image, qos if qos is not None else 5)

    def _on_image(self, msg) -> None:
        self.last = (self.clock(), msg)
        self.count += 1

    def frame_after(self, t_request: float, timeout_s: float):
        """(BGR image, seconds after the request, header stamp) of the first frame that
        arrived after t_request and, if its stamp is wall-clock time, was taken after it."""
        while True:
            if self.last is not None:
                t_rx, msg = self.last
                st = stamp_s(msg)
                wall = st is not None and abs(st - t_rx) < 3600.0
                if t_rx > t_request and (not wall or st > t_request):
                    return imgmsg_to_bgr(msg), t_rx - t_request, st
            if self.clock() - t_request >= timeout_s:
                raise CameraError("no new image on %s within %.1f s (%d images seen). Is "
                                  "usb_cam running (5th terminal)? ros2 topic list"
                                  % (self.topic, timeout_s, self.count))
            self.spin(0.05)


class RosNode:
    """Real rclpy node for the "ros" source (lab PC only). Best-effort sensor QoS, which
    also receives from a reliable publisher."""

    def __init__(self, name: str = "mahjongmate_webcam"):
        import rclpy
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import Image
        self.rclpy, self.Image, self.qos = rclpy, Image, qos_profile_sensor_data
        if not rclpy.ok():
            rclpy.init()
        self.node = rclpy.create_node(name)

    def source(self, topic: str) -> RosImageSource:
        return RosImageSource(self.node, topic, self.spin, self.Image, self.qos)

    def spin(self, seconds: float) -> None:
        end = time.time() + seconds
        while time.time() < end:
            self.rclpy.spin_once(self.node, timeout_sec=0.02)

    def close(self) -> None:
        self.node.destroy_node()
        if self.rclpy.ok():
            self.rclpy.shutdown()


class HandCamera:
    """`grab()` at the photo pose from the configured source.

    opencv: `factory` replaces cv2.VideoCapture (tests). ros: `ros_source` is a
    RosImageSource (tests inject a fake one; otherwise a RosNode is made on first use).
    """

    def __init__(self, cfg: Config, factory: Optional[Callable] = None,
                 ros_source: Optional[RosImageSource] = None):
        cfg.require(COMMON_KEYS)
        self.source = cfg.get("vision.hand_camera.source", str)
        if self.source not in SOURCES:
            raise ConfigError("vision.hand_camera.source must be one of %s, got %r"
                              % (SOURCES, self.source))
        cfg.require(ROS_KEYS if self.source == "ros" else OPENCV_KEYS)
        self.width = cfg.get("vision.hand_camera.width", int)
        self.height = cfg.get("vision.hand_camera.height", int)
        if self.source == "opencv":
            self.index = cfg.get("vision.hand_camera.device_index", int)
            self.fourcc = cfg.get("vision.hand_camera.fourcc", str)
        else:
            self.topic = cfg.get("vision.hand_camera.ros_topic", str)
            self.timeout = cfg.get("vision.hand_camera.ros_timeout_s", float)
            if self.timeout <= 0:
                raise ConfigError("vision.hand_camera.ros_timeout_s must be > 0")
        self.factory = factory
        self.ros_source = ros_source
        self._ros_node = None
        self.cap = None
        self.last_info = None

    def open(self) -> None:
        if self.source == "opencv":
            self.cap = open_capture(self.index, self.width, self.height, self.fourcc,
                                    self.factory)
        elif self.ros_source is None:
            self._ros_node = RosNode()
            self.ros_source = self._ros_node.source(self.topic)

    def close(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        if self._ros_node is not None:
            self._ros_node.close()
            self._ros_node, self.ros_source = None, None

    def grab(self, arm_pose: Optional[Sequence[float]], photo_pose: Sequence[float],
             tol: float = 0.5, flush: int = 2):
        """One frame (BGR). Refuses unless the arm's last commanded pose is the photo pose.

        opencv: `flush` frames are read and dropped first, so the image is not an old
        buffered one. ros: only a frame newer than this call is returned.
        """
        if arm_pose is None or len(arm_pose) != len(photo_pose) or any(
                abs(a - b) > tol for a, b in zip(arm_pose, photo_pose)):
            raise CameraError("read the webcam only at the photo pose (the arm may block "
                              "the view), arm pose: %r" % (None if arm_pose is None
                                                          else list(arm_pose),))
        return self.peek(flush)

    def peek(self, flush: int = 2):
        """One frame whatever the arm pose: only to see whether something moves at the row
        (vision/stillness.py), never to read tiles."""
        if self.source == "ros":
            if self.ros_source is None:
                self.open()
            t_request = self.ros_source.clock()
            frame, after, st = self.ros_source.frame_after(t_request, self.timeout)
            self.last_info = dict(source="ros", topic=self.topic, after_s=round(after, 3),
                                  stamp=st)
        else:
            if self.cap is None:
                self.open()
            for _ in range(flush):
                self.cap.read()
            ok, frame = self.cap.read()
            if not ok or frame is None:
                raise CameraError("webcam %d returned no image" % self.index)
            self.last_info = dict(source="opencv", device=self.index)
        h, w = frame.shape[:2]
        if (w, h) != (self.width, self.height):
            raise CameraError("webcam gives %d x %d, config asks for %d x %d"
                              % (w, h, self.width, self.height))
        return frame


def timed_reads(cap, n: int) -> list:
    """Seconds per cap.read() for n reads (for the lab record sheet)."""
    out = []
    for _ in range(n):
        t0 = time.perf_counter()
        cap.read()
        out.append(time.perf_counter() - t0)
    return out
