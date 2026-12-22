"""vision/center_camera.py: TM-camera image after Vision_DoJob, source "topic" or "file"."""
import copy
import json
import os
import time

import cv2
import numpy as np
import pytest

from common.config import Config, ConfigError
from robot import dryrun
from tests.test_hand_camera import FakeClock, FakeNode, Msg
from vision.center_camera import CenterCamera, LatestFile, make_source
from vision.hand_camera import CameraError, RosImageSource

with open(dryrun.DEFAULT_CONFIG, encoding="utf-8") as fp:
    BASE = json.load(fp)
PHOTO = BASE["robot"]["photo_pose"]


def cfg(**center):
    d = copy.deepcopy(BASE)
    d["vision"]["center_camera"].update(center)
    return Config(d, "example")


class Arm:
    """What CenterCamera uses: the pose and Vision_DoJob."""

    def __init__(self, on_photo=lambda: None):
        self.pose, self.on_photo, self.photos = list(PHOTO), on_photo, 0

    def trigger_photo(self):
        self.photos += 1
        self.on_photo()


class Driver:
    def __init__(self, node, clock, on_spin):
        self.node, self.clock, self.on_spin = node, clock, on_spin

    def spin(self, s):
        self.on_spin(s)

    def image_source(self, topic):
        return RosImageSource(self.node, topic, self.spin, clock=self.clock)


def test_topic_source_returns_only_a_frame_after_vision_dojob():
    clock, node = FakeClock(), FakeNode()
    old = np.zeros((20, 30, 3), np.uint8)
    new = np.full((20, 30, 3), 200, np.uint8)
    sent = []

    def on_spin(s):
        clock.t += s
        if sent and len(sent) == 1:                   # the image comes one spin later
            node.subs[0][1](Msg(new, "bgr8", stamp=clock.t))
            sent.append("new")
    drv = Driver(node, clock, on_spin)
    cam = CenterCamera(cfg(source="topic"), make_source(cfg(source="topic"), drv), PHOTO)
    assert node.subs[0][0] == "techman_image"
    node.subs[0][1](Msg(old, "bgr8", stamp=clock.t - 1.0))        # buffered, from before
    clock.t += 0.5
    arm = Arm(on_photo=lambda: sent.append("job"))
    img = cam.grab(arm)
    assert arm.photos == 1 and int(img.mean()) == 200
    arm.pose[2] -= 50
    with pytest.raises(CameraError, match="photo pose"):
        cam.grab(arm)


def test_file_source_waits_for_a_latest_png_written_after_the_request(tmp_path):
    path = tmp_path / "latest.png"
    cv2.imwrite(str(path), np.zeros((20, 30, 3), np.uint8))         # old image
    t_old = time.time() - 100
    os.utime(path, (t_old, t_old))
    spins = []

    def spin(s):
        spins.append(s)
        if len(spins) == 2:                            # image_sub writes the new image
            cv2.imwrite(str(path), np.full((20, 30, 3), 90, np.uint8))
        time.sleep(0.01)
    drv = type("D", (), {"spin": staticmethod(spin)})()
    c = cfg(source="file", image_file=str(path))
    cam = CenterCamera(c, make_source(c, drv), PHOTO)
    img = cam.grab(Arm())
    assert int(img.mean()) == 90 and cam.last_info["topic"] == str(path)
    # nothing new -> stops after the timeout
    os.utime(path, (t_old, t_old))
    with pytest.raises(CameraError, match="no new"):
        LatestFile(str(path), lambda s: time.sleep(0.02)).frame_after(time.time(), 0.2)


def test_unknown_source_stops():
    with pytest.raises(ConfigError, match="topic"):
        make_source(cfg(source="usb"), None)
    with pytest.raises(ConfigError):
        make_source(cfg(source="file", image_file=None), None)
