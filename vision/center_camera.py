"""TM eye-in-hand camera at the photo pose (center area only).

`grab(arm)`: the arm must be at the photo pose; it sends Vision_DoJob(job1) through
the arm (Arm.trigger_photo, as in the HW3 TA template) and returns the first image
newer than the request. Two sources (vision.center_camera.source, 12/01):
  "topic" (default) our node subscribes to vision.center_camera.ros_topic (from
          `ros2 run tm_image image_talker`, left arm, problem log 11/26) and takes the
          first frame newer than the request (the webcam's rule,
          vision/hand_camera.RosImageSource);
  "file"  HW3 image_sub (terminal 4) writes vision.center_camera.image_file
          (latest.png); the first version written after the request is used, once its
          size has stopped changing (the same rule as tools/pick_test.py snap).
Uncertain until the lab run: the topic name (HW3 image_sub used techman_image) and
whether Vision_DoJob(job1) moves the arm (the lab procedure checks it with `snap`).

`FileFrames` gives images from files in order with the same calls as
RosImageSource, for dry runs and tests (one file per grab).
"""
from __future__ import annotations

import os
import time
from typing import Callable, List, Optional, Sequence, Union

import cv2
import numpy as np

from common.config import Config, ConfigError
from .hand_camera import CameraError

SOURCES = ("topic", "file")
KEYS = ["vision.center_camera.source", "vision.center_camera.ros_timeout_s"]
SOURCE_KEYS = {"topic": ["vision.center_camera.ros_topic"],
               "file": ["vision.center_camera.image_file"]}


class LatestFile:
    """HW3 image_sub's latest.png with the newer-than-request rule of tools/pick_test.py snap:
    the file's mtime must be after the request and its size equal in two checks in a row.
    `spin(seconds)` keeps the ROS callbacks running while waiting."""

    def __init__(self, path: str, spin: Callable[[float], None],
                 clock: Callable[[], float] = time.time):
        self.path = os.path.expanduser(path)
        self.topic = self.path
        self.spin, self.clock = spin, clock

    def frame_after(self, t_request: float, timeout_s: float):
        last = None
        while self.clock() - t_request < timeout_s:
            self.spin(0.1)
            if os.path.exists(self.path) and os.path.getmtime(self.path) > t_request:
                size = os.path.getsize(self.path)
                if size > 0 and size == last:
                    img = cv2.imread(self.path)
                    if img is not None:
                        return img, os.path.getmtime(self.path) - t_request, None
                last = size
        raise CameraError("no new %s within %.1f s. Are image_talker (terminal 3) and HW3 "
                          "image_sub (terminal 4) running?" % (self.path, timeout_s))


def make_source(cfg: Config, driver):
    """The TM-camera frame source the config asks for, on the TmDriver's node."""
    cfg.require(["vision.center_camera.source"])
    kind = cfg.get("vision.center_camera.source", str)
    if kind not in SOURCES:
        raise ConfigError("vision.center_camera.source must be one of %s, got %r"
                          % (SOURCES, kind))
    cfg.require(SOURCE_KEYS[kind])
    if kind == "topic":
        return driver.image_source(cfg.get("vision.center_camera.ros_topic", str))
    return LatestFile(cfg.get("vision.center_camera.image_file", str), driver.spin)


class FileFrames:
    """Frames from image files (or arrays) in order; `frame_after` returns the next one."""

    def __init__(self, frames: Sequence[Union[str, np.ndarray]], name: str = "files"):
        self.frames = list(frames)
        self.topic = name
        self.used = 0
        self.last_name: Optional[str] = None

    @staticmethod
    def clock() -> float:
        return time.time()

    def frame_after(self, t_request: float, timeout_s: float):
        if self.used >= len(self.frames):
            raise CameraError("%s: no more image files (%d used)" % (self.topic, self.used))
        f = self.frames[self.used]
        self.used += 1
        if isinstance(f, str):
            img = cv2.imread(f)
            if img is None:
                raise CameraError("%s could not be read" % f)
            self.last_name = f
        else:
            img, self.last_name = f, "<array %d>" % self.used
        return img, 0.0, None


class CenterCamera:
    def __init__(self, cfg: Config, source, photo_pose: Sequence[float]):
        """`source`: make_source(cfg, driver) (topic or latest.png), or FileFrames (dry run)."""
        cfg.require(KEYS)
        self.topic = getattr(source, "topic", "?")
        self.timeout = cfg.get("vision.center_camera.ros_timeout_s", float)
        if self.timeout <= 0:
            raise ConfigError("vision.center_camera.ros_timeout_s must be > 0")
        self.source = source
        self.photo_pose = [float(v) for v in photo_pose]
        self.last_info = None

    def grab(self, arm, tol: float = 0.5) -> np.ndarray:
        pose = arm.pose
        if pose is None or any(abs(a - b) > tol for a, b in zip(pose, self.photo_pose)):
            raise CameraError("take TM-camera images only at the photo pose, arm pose: %r"
                              % (None if pose is None else list(pose),))
        t_request = self.source.clock()
        arm.trigger_photo()
        frame, after, st = self.source.frame_after(t_request, self.timeout)
        self.last_info = dict(topic=self.topic, after_s=round(after, 3), stamp=st)
        return frame
