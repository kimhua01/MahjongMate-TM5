"""Vision prototype on data/photos/Mahjong.jpg (segmentation + template matching)."""
import numpy as np
import pytest

from common.config import Config, ConfigError
from mahjong.tiles import tile_index
from vision.augment import DISTORTIONS
from vision.classify import TemplateClassifier
from vision.proto_t010 import PLAYABLE, build, load_labelled
from vision.segment import PHOTO_LAYOUT, SegmentParams, crop_face


@pytest.fixture(scope="module")
def photo():
    cfg = Config.load()
    img, p, labelled = load_labelled(cfg)
    clf, border = build(cfg, img, p, labelled, color=True)
    return img, p, labelled, clf, border


def test_segmentation_finds_all_42_in_layout(photo):
    img, p, labelled, _, _ = photo
    assert len(labelled) == 42
    assert sorted(t for t, _ in labelled) == list(range(42))
    boxes = dict(labelled)
    # spot checks against the photo: 1p top left, 2f (夏) right end of row 4
    assert boxes[tile_index("1p")][0] < boxes[tile_index("2p")][0]
    assert boxes[tile_index("2f")][1] < boxes[tile_index("5f")][1]
    assert [len(r) for r in PHOTO_LAYOUT] == [9, 9, 9, 9, 6]


def classify(photo, name, t):
    img, p, labelled, clf, border = photo
    box = dict(labelled)[t]
    dimg, dbox = DISTORTIONS[name](img, box)
    return clf.predict(crop_face(dimg, dbox, p, extra_px=border), PLAYABLE)


@pytest.mark.parametrize("name", ["none", "rot180", "blur3", "dark0.6", "scale0.9",
                                  "tilt0.85", "shift(-6,-5)"])
def test_all_34_classes_under_moderate_distortions(photo, name):
    wrong = [t for t in PLAYABLE if classify(photo, name, t).label != t]
    assert wrong == []


def test_rotated_flag_on_asymmetric_tiles(photo):
    for code in ("1s", "3m", "E", "C", "3p"):
        t = tile_index(code)
        assert classify(photo, "none", t).rotated is False
        m = classify(photo, "rot180", t)
        assert m.label == t and m.rotated is True


def test_flowers_among_all_42(photo):
    img, p, labelled, clf, border = photo
    for t, box in labelled:
        if t >= 34:
            q = crop_face(*DISTORTIONS["blur1.5"](img, box), p, extra_px=border)
            assert clf.predict(q).label == t


def test_classifier_basics():
    clf = TemplateClassifier(border=2, color=False)
    a = np.zeros((20, 10, 3), np.uint8)
    a[:10] = 255
    b = np.zeros((20, 10, 3), np.uint8)
    b[:, :5] = 255
    clf.add(1, a)
    clf.add(2, b)
    pad = lambda x: np.pad(x, ((2, 2), (2, 2), (0, 0)), mode="edge")
    m = clf.predict(pad(a))
    assert m.label == 1 and m.runner_up == 2 and m.margin > 0.5
    assert clf.predict(pad(b), labels=[2]).label == 2
    with pytest.raises(ValueError):
        clf.predict(a[:5])                     # smaller than the template
    with pytest.raises(ValueError):
        TemplateClassifier(border=-1)


def test_missing_config_stops():
    with pytest.raises(ConfigError):
        SegmentParams(Config({"vision_proto": {"ivory_s_max": 70}}, "test"))
