"""tools/make_webcam_templates.py on synthetic labels_A / labels_B images."""
import json
import os

import cv2
import numpy as np
import pytest

from common import session_layout as sl
from common.config import Config
from robot import dryrun
from tests import synth
from tools import make_webcam_templates as mwt
from vision.hand_row import HandRowReader, hand_tile_reader
from vision.tile_reader import TileReader, load_templates

with open(dryrun.DEFAULT_CONFIG, encoding="utf-8") as fp:
    BASE = json.load(fp)


def setup(tmp_path, drop_b=None):
    sess = str(tmp_path / "session.json")
    sl.save(synth.session(date="2026-12-03"), sess, keep_copy=False)
    a, b = str(tmp_path / "labels_A.png"), str(tmp_path / "labels_B.png")
    row_b = {p: t for p, t in enumerate(mwt.ORDER["B"], 1) if p != drop_b}
    cv2.imwrite(a, synth.hand_image({p: t for p, t in enumerate(mwt.ORDER["A"], 1)},
                                    {4: 2.0}))
    cv2.imwrite(b, synth.hand_image(row_b))
    return ["--a", a, "--b", b, "--session", sess, "--config", dryrun.DEFAULT_CONFIG]


def test_34_templates_in_the_label_order_and_they_read_the_row_back(tmp_path, capsys):
    out = tmp_path / "webcam_1203"
    assert mwt.main(setup(tmp_path) + ["--out", str(out)]) == 0
    files = sorted(f for f in os.listdir(out) if f[:2].isdigit())
    assert len(files) == 34 and files[0] == "00_1m.png" and files[33] == "33_P.png"
    assert (out / "contact_sheet.png").exists()
    sheet = cv2.imread(str(out / "contact_sheet.png"))
    assert sheet.shape[1] > 17 * 120
    info = json.loads((out / "templates.json").read_text(encoding="utf-8"))
    assert info["templates"][3]["box"] == 4 and info["templates"][3]["offset_mm"] == \
        pytest.approx(2.0, abs=0.3)
    # the new templates read a row they were not cut from
    cfg = Config(BASE, "example")
    t = load_templates(str(out))
    pts = sl.positions(synth.session())
    spacing = [float(np.hypot(p[0] - q[0], p[1] - q[1])) for p, q in zip(pts, pts[1:])]
    reader = HandRowReader(cfg, synth.ROW_POINTS, synth.WEBCAM_SIZE, spacing,
                           hand_tile_reader(cfg, templates=t), synth.face_geometry())
    row = {p: (7 * p + 3) % 34 for p in range(1, 18)}
    res = reader.read(synth.hand_image(row, {2: -3.0, 9: 4.0}), list(range(1, 18)))
    assert {p: r.label for p, r in res.reads.items()} == row


def test_a_order_option_labels_the_boxes_as_the_image_shows(tmp_path, capsys):
    """12/03: labels_A stood in the row_17 order (8p ... 1p 9m ... 1m)."""
    argv = setup(tmp_path)
    rev = mwt.ORDER["A"][::-1]
    cv2.imwrite(argv[1], synth.hand_image({p: t for p, t in enumerate(rev, 1)}))
    out = tmp_path / "t"
    assert mwt.main(argv + ["--out", str(out), "--a-order", "87654321p 987654321m"]) == 0
    info = json.loads((out / "templates.json").read_text(encoding="utf-8"))
    assert info["order_A"][0] == "8p" and info["crop"] == "face_geometry"
    by_name = {d["file"]: d for d in info["templates"]}
    assert by_name["00_1m.png"]["box"] == 17 and by_name["16_8p.png"]["box"] == 1
    t = load_templates(str(out))
    assert len(t) == 34
    # wrong order string: refused, nothing written
    assert mwt.main(argv + ["--out", str(tmp_path / "u"), "--a-order", "123m"]) == 1
    assert "17 tiles each" in capsys.readouterr().err
    assert not (tmp_path / "u").exists()


def test_refuses_16_tiles_and_an_existing_folder(tmp_path, capsys):
    out = tmp_path / "t"
    assert mwt.main(setup(tmp_path, drop_b=12) + ["--out", str(out)]) == 1
    err = capsys.readouterr().err
    assert "labels_B shows 16 tiles" in err and "[12]" in err
    assert not out.exists()                                     # nothing written
    assert mwt.main(setup(tmp_path) + ["--out", str(out)]) == 0
    assert mwt.main(setup(tmp_path) + ["--out", str(out)]) == 1
    assert "already has PNG files" in capsys.readouterr().err


def test_refuses_a_session_without_webcam_points(tmp_path, capsys):
    argv = setup(tmp_path)
    d = synth.session(date="2026-12-03")
    d["webcam"] = None
    sl.save(d, argv[5], keep_copy=False)
    assert mwt.main(argv + ["--out", str(tmp_path / "t")]) == 1
    assert "no webcam points" in capsys.readouterr().err
