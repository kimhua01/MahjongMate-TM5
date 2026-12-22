"""Hand webcam wrapper and the lab grab tool, with a fake cv2.VideoCapture."""
import copy
import json

import numpy as np
import pytest

from common.config import DEFAULT_PATH, Config, ConfigError
from tools import webcam_grab
from vision import hand_camera
from vision.hand_camera import CameraError, HandCamera

PHOTO = [400.0, 300.0, 600.0, -180.0, 0.0, 135.0]


class FakeCap:
    def __init__(self, index, backend=None, size=(1920, 1080), opened=True):
        self.size, self.opened, self.props, self.reads = size, opened, {}, 0

    def isOpened(self):
        return self.opened

    def set(self, prop, value):
        self.props[prop] = value
        return True

    def get(self, prop):
        return self.props.get(prop, 0)

    def read(self):
        self.reads += 1
        w, h = self.size
        return True, np.zeros((h, w, 3), np.uint8)

    def release(self):
        self.opened = False


def cfg(index=0, source="opencv"):
    with open(DEFAULT_PATH, encoding="utf-8") as fp:
        d = json.load(fp)
    d = copy.deepcopy(d)
    d["vision"]["hand_camera"]["device_index"] = index
    d["vision"]["hand_camera"]["source"] = source
    return Config(d, "test")


def test_shipped_config_uses_ros_and_opencv_still_needs_a_device_index():
    shipped = Config.load(DEFAULT_PATH)
    assert shipped.get("vision.hand_camera.source") == "ros"
    assert shipped.get("vision.hand_camera.ros_topic") == "image_raw"
    HandCamera(shipped)                                 # ros: no device index needed
    d = json.load(open(DEFAULT_PATH, encoding="utf-8"))
    d["vision"]["hand_camera"]["source"] = "opencv"
    with pytest.raises(ConfigError, match="device_index"):
        HandCamera(Config(d, "t"))
    d["vision"]["hand_camera"]["source"] = "gstreamer"
    with pytest.raises(ConfigError, match="source must be one of"):
        HandCamera(Config(d, "t"))


def test_grab_only_at_the_photo_pose():
    cam = HandCamera(cfg(), factory=FakeCap)
    with pytest.raises(CameraError, match="photo pose"):
        cam.grab(None, PHOTO)
    with pytest.raises(CameraError, match="photo pose"):
        cam.grab([400.0, 300.0, 250.0, -180.0, 0.0, 135.0], PHOTO)
    assert cam.cap is None                          # not even opened
    frame = cam.grab(list(PHOTO), PHOTO)
    assert frame.shape == (1080, 1920, 3)
    assert cam.cap.reads == 3                       # 2 flushed + 1 used


def test_wrong_size_or_closed_camera_stops():
    cam = HandCamera(cfg(), factory=lambda i, b: FakeCap(i, b, size=(640, 480)))
    with pytest.raises(CameraError, match="640 x 480"):
        cam.grab(PHOTO, PHOTO)
    cam = HandCamera(cfg(), factory=lambda i, b: FakeCap(i, b, opened=False))
    with pytest.raises(CameraError, match="could not be opened"):
        cam.grab(PHOTO, PHOTO)


def test_grab_tool_saves_once_and_never_overwrites(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(hand_camera.cv2, "VideoCapture", FakeCap)
    out = str(tmp_path / "webcam")
    assert webcam_grab.main(["grab", "--source", "opencv", "--device", "0", "--out", out,
                             "--name", "row"]) == 0
    assert (tmp_path / "webcam" / "row.png").exists()
    assert "1920 x 1080" in capsys.readouterr().out
    assert webcam_grab.main(["grab", "--source", "opencv", "--device", "0", "--out", out,
                             "--name", "row"]) == 1
    assert "exists" in capsys.readouterr().err
    assert webcam_grab.main(["grab", "--source", "opencv", "--out", out, "--name", "r2"]) == 1
    assert "needs --device" in capsys.readouterr().err


# ---- "ros" source (usb_cam image_raw), with a fake node and fake messages ------------
class Stamp:
    def __init__(self, t):
        self.sec, self.nanosec = int(t), int(round((t - int(t)) * 1e9))


class Msg:
    """Looks like sensor_msgs/Image."""

    def __init__(self, img, encoding, stamp=0.0, pad=0):
        h, w = img.shape[:2]
        ch = 1 if img.ndim == 2 else img.shape[2]
        rows = img.reshape(h, w * ch)
        if pad:
            rows = np.hstack([rows, np.zeros((h, pad), np.uint8)])
        self.height, self.width, self.encoding = h, w, encoding
        self.step = w * ch + pad
        self.data = list(rows.tobytes())                 # rclpy gives array('B') / list
        self.header = type("H", (), {"stamp": Stamp(stamp)})()


class FakeClock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


class FakeNode:
    def __init__(self):
        self.subs = []

    def create_subscription(self, typ, topic, cb, qos):
        self.subs.append((topic, cb))


def test_imgmsg_to_bgr_like_hw3_image_sub():
    bgr = np.random.RandomState(0).randint(0, 255, (6, 8, 3)).astype(np.uint8)
    out = hand_camera.imgmsg_to_bgr(Msg(bgr, "bgr8", pad=4))       # step > width * 3
    assert np.array_equal(out, bgr)
    rgb = bgr[:, :, ::-1].copy()
    assert np.array_equal(hand_camera.imgmsg_to_bgr(Msg(rgb, "rgb8")), bgr)
    gray = bgr[:, :, 0].copy()
    assert hand_camera.imgmsg_to_bgr(Msg(gray, "mono8")).shape == (6, 8, 3)
    yuyv = np.full((6, 8, 2), 128, np.uint8)                       # grey YUYV
    out = hand_camera.imgmsg_to_bgr(Msg(yuyv, "yuv422_yuy2"))
    assert out.shape == (6, 8, 3) and abs(int(out.mean()) - 128) <= 2
    with pytest.raises(CameraError, match="not supported"):
        hand_camera.imgmsg_to_bgr(Msg(bgr, "jpeg"))
    short = Msg(bgr, "bgr8")
    short.data = short.data[:-10]
    with pytest.raises(CameraError, match="too short"):
        hand_camera.imgmsg_to_bgr(short)


def ros_camera(on_spin, clock):
    node = FakeNode()
    src = hand_camera.RosImageSource(node, "image_raw", lambda s: on_spin(node, s), clock=clock)
    assert node.subs[0][0] == "image_raw"
    return HandCamera(cfg(source="ros"), ros_source=src), src, node


def test_ros_grab_returns_only_a_frame_newer_than_the_request():
    clock = FakeClock()
    img = np.zeros((1080, 1920, 3), np.uint8)
    img[0, 0] = (1, 2, 3)
    old = np.zeros((1080, 1920, 3), np.uint8)
    state = {"spins": 0}

    def on_spin(node, s):
        clock.t += s
        state["spins"] += 1
        if state["spins"] == 3:                       # a new frame arrives 0.15 s later
            node.subs[0][1](Msg(img[:, :, ::-1].copy(), "rgb8", stamp=clock.t - 0.01))
    cam, src, node = ros_camera(on_spin, clock)
    node.subs[0][1](Msg(old, "rgb8", stamp=clock.t - 0.5))   # buffered frame from before
    clock.t += 0.2
    with pytest.raises(CameraError, match="photo pose"):
        cam.grab([400.0, 300.0, 250.0, -180.0, 0.0, 135.0], PHOTO)
    frame = cam.grab(PHOTO, PHOTO)
    assert tuple(frame[0, 0]) == (1, 2, 3)                   # the new one, as BGR
    assert cam.last_info["source"] == "ros" and cam.last_info["after_s"] == pytest.approx(0.15)


def test_ros_frame_received_late_but_taken_before_the_request_is_not_used():
    clock = FakeClock()
    img = np.zeros((1080, 1920, 3), np.uint8)
    sent = []

    def on_spin(node, s):
        clock.t += s
        if not sent:                                  # arrives after, stamped before
            node.subs[0][1](Msg(img, "bgr8", stamp=clock.t - 0.3))
            sent.append(1)
    cam, _, _ = ros_camera(on_spin, clock)
    with pytest.raises(CameraError, match="no new image on image_raw within 5.0 s"):
        cam.grab(PHOTO, PHOTO)


def test_ros_frame_without_stamp_uses_the_receive_time_and_size_is_checked():
    clock = FakeClock()

    def on_spin(node, s):
        clock.t += s
        node.subs[0][1](Msg(np.zeros((480, 640, 3), np.uint8), "bgr8", stamp=0.0))
    cam, _, _ = ros_camera(on_spin, clock)
    with pytest.raises(CameraError, match="640 x 480"):
        cam.grab(PHOTO, PHOTO)


def test_ros_source_does_not_import_rclpy_until_used():
    import sys
    HandCamera(cfg(source="ros"))
    assert "rclpy" not in sys.modules


def test_grab_tool_ros_source_saves_a_new_frame(tmp_path, monkeypatch, capsys):
    clock = FakeClock()

    class FakeRosNode:
        def __init__(self):
            self.node, self.closed = FakeNode(), False

        def source(self, topic):
            return hand_camera.RosImageSource(self.node, topic, self.spin, clock=clock)

        def spin(self, s):
            clock.t += s
            self.node.subs[0][1](Msg(np.zeros((1080, 1920, 3), np.uint8), "rgb8",
                                     stamp=clock.t))

        def close(self):
            self.closed = True
    monkeypatch.setattr(hand_camera, "RosNode", FakeRosNode)
    out = str(tmp_path / "webcam")
    assert webcam_grab.main(["grab", "--out", out, "--name", "row"]) == 0     # default: ros
    text = capsys.readouterr().out
    assert "source ros  topic image_raw  encoding rgb8" in text and "1920 x 1080" in text
    assert (tmp_path / "webcam" / "row.png").exists()


def test_grab_tool_ros_without_ros_says_so(tmp_path, monkeypatch, capsys):
    def no_ros():
        raise ImportError("No module named 'rclpy'")
    monkeypatch.setattr(hand_camera, "RosNode", no_ros)
    assert webcam_grab.main(["grab", "--out", str(tmp_path), "--name", "x"]) == 1
    assert "--source opencv" in capsys.readouterr().err


def _yaml_params(path):
    """key -> value text under /** ros__parameters (flat file, no YAML package)."""
    out = {}
    lines = open(path, encoding="utf-8").read().splitlines()
    assert "/**:" in lines and any(l.strip() == "ros__parameters:" for l in lines)
    for line in lines:
        body = line.split("#", 1)[0].rstrip() if not line.lstrip().startswith("#") else ""
        if body.startswith("      ") and ":" in body:
            k, v = body.strip().split(":", 1)
            out[k] = v.strip()
    return out


def test_usb_cam_hand_yaml_uses_the_example_names_and_our_values():
    import os
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ours = _yaml_params(os.path.join(root, "config", "usb_cam_hand.yaml"))
    example_path = os.path.join(root, "reference", "usb_cam", "params.yaml")
    if not os.path.exists(example_path):
        pytest.skip("needs the usb_cam example params.yaml in reference/ (course material)")
    example = _yaml_params(example_path)
    assert set(ours) == set(example)                       # no invented parameter names
    want = {"video_device": '"TBD"', "image_width": "1920", "image_height": "1080",
            "pixel_format": '"mjpeg2rgb"', "framerate": "10.0", "camera_info_url": '""',
            "autofocus": "true"}
    for k, v in want.items():
        assert ours[k] == v, k
    for k in set(example) - set(want):
        assert ours[k] == example[k], k                     # the rest as in the example
    shipped = Config.load(DEFAULT_PATH)
    assert (int(ours["image_width"]), int(ours["image_height"])) == (
        shipped.get("vision.hand_camera.width", int), shipped.get("vision.hand_camera.height", int))
