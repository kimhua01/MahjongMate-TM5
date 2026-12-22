"""tools/flower_templates.py on synthetic webcam images (phone-photo faces): the 8 flowers cut
from the upright image are read right in it and in the image with the flowers turned 180."""
import copy
import json

import cv2
import pytest

from common import session_layout as sl
from common.config import DEFAULT_PATH, Config, ConfigError
from mahjong.tiles import FLOWER_BASE, parse_tiles
from tests import synth
from tools import flower_templates as ft
from vision.hand_row import hand_tile_reader
from vision.tile_reader import load_templates

REST = parse_tiles("123p 789m ESC")


@pytest.fixture
def lab(tmp_path, monkeypatch):
    faces = {**synth.TEMPLATES, **load_templates("vision/templates/proto_phone", 34, 42)}
    monkeypatch.setattr(synth, "TEMPLATES", faces)
    row = {k + 1: FLOWER_BASE + k for k in range(8)}
    row.update({9 + k: t for k, t in enumerate(REST)})
    folder = tmp_path / "lab"
    (folder / "webcam").mkdir(parents=True)
    up = synth.hand_image(row)
    turned = up.copy()
    tw, th = synth.TILE_W / synth.MM_PER_PX, synth.TILE_H / synth.MM_PER_PX
    for k in range(8):
        u, v = synth.ROW_POINTS[k]
        x0, x1, y0, y1 = (int(round(q)) for q in (u - tw / 2, u + tw / 2, v - th / 2,
                                                  v + th / 2))
        turned[y0:y1, x0:x1] = cv2.rotate(up[y0:y1, x0:x1], cv2.ROTATE_180)
    cv2.imwrite(str(folder / "webcam" / "flowers_up.png"), up)
    cv2.imwrite(str(folder / "webcam" / "flowers_180.png"), turned)
    sess = folder / "session_layout_190000.json"
    sl.save(synth.session(), str(sess), keep_copy=False)
    d = copy.deepcopy(Config.load(DEFAULT_PATH)._data)
    d["vision"]["hand_camera"]["templates_dir"] = "vision/templates/proto_phone"
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps(d), encoding="utf-8")
    return folder, cfg, d


def test_eight_templates_and_both_ways_read_right(lab, capsys):
    folder, cfg, d = lab
    assert ft.main(["--lab", str(folder), "--config", str(cfg)]) == 0
    out = capsys.readouterr().out
    assert "FLOWERS OK" in out, out
    t = load_templates(str(folder / "flower_templates"), 34, 42)
    assert sorted(t) == list(range(34, 42))
    # the game reader with the flowers switched on
    d["game"]["flowers_enabled"] = True
    d["vision"]["hand_camera"]["flower_templates_dir"] = None
    with pytest.raises(ConfigError, match="flower_templates_dir"):
        hand_tile_reader(Config(d, "x"))
    d["vision"]["hand_camera"]["flower_templates_dir"] = str(folder / "flower_templates")
    assert len(hand_tile_reader(Config(d, "x")).labels) == 42
    d["game"]["flowers_enabled"] = False
    assert len(hand_tile_reader(Config(d, "x")).labels) == 34


def test_never_overwrites_and_needs_both_images(lab, capsys):
    folder, cfg, _ = lab
    args = ["--lab", str(folder), "--config", str(cfg)]
    assert ft.main(args) == 0
    assert ft.main(args) == 1 and "exists already" in capsys.readouterr().err
    (folder / "webcam" / "flowers_180.png").unlink()
    assert ft.main(args) == 1 and "flowers_180.png not found" in capsys.readouterr().err
