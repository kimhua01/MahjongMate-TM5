#!/usr/bin/env python3
"""Webcam templates of the 8 flowers (extra goal, 12/11). Nothing moves.

  python3 tools/flower_templates.py                  the images of today's lab folder
  python3 tools/flower_templates.py --lab data/lab_1214

Needs two webcam images of a full row of 17 touching tiles (tools/webcam_grab.py grab):
  webcam/flowers_up.png    boxes 1-8 = 春 夏 秋 冬 梅 蘭 菊 竹 upright, boxes 9-17 any other tiles
  webcam/flowers_180.png   the same row with the 8 flowers turned upside down
and today's session file with the webcam points (the row must not have moved since).

Cuts 34_1f.png .. 41_8f.png from flowers_up.png into <lab>/flower_templates/, then reads both
images with the 34 tile templates + the 8 flowers and prints every read: the flowers must be
read right in both images, and boxes 9-17 must read the same tile in both. Then copy
the folder into vision/templates/ and set vision.hand_camera.flower_templates_dir.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import cv2  # noqa: E402

from common import session_layout as sl  # noqa: E402
from common.config import DEFAULT_PATH, Config, ConfigError  # noqa: E402
from mahjong.tiles import FLOWER_BASE, tile_name, tile_name_zh  # noqa: E402
from tools import lab_files as lf  # noqa: E402
from tools.make_webcam_templates import TemplateError, cut, reader_for  # noqa: E402
from vision import face_geometry as fg  # noqa: E402
from vision.hand_row import MARGIN_KEY, hand_tile_reader  # noqa: E402
from vision.tile_reader import load_templates  # noqa: E402

FLOWERS = [FLOWER_BASE + k for k in range(8)]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lab", default=sl.data_dir())
    ap.add_argument("--session", help="default: the newest session copy of the lab folder")
    ap.add_argument("--up", help="default webcam/flowers_up.png of the lab folder")
    ap.add_argument("--turned", help="default webcam/flowers_180.png")
    ap.add_argument("--out", help="default <lab>/flower_templates")
    ap.add_argument("--config", default=DEFAULT_PATH)
    args = ap.parse_args(argv)
    out = args.out or os.path.join(args.lab, "flower_templates")
    try:
        paths = dict(up=args.up or lf.webcam(args.lab, "flowers_up"),
                     turned=args.turned or lf.webcam(args.lab, "flowers_180"))
        if os.path.exists(out):
            raise TemplateError("%s exists already: choose another --out" % out)
        cfg = Config.load(args.config)
        session = sl.load(args.session or lf.newest_session(args.lab, need_webcam=True),
                          require_today=False)
        stored = (session.get("webcam") or {}).get("face_geometry")
        if not stored:
            raise TemplateError("the session file has no webcam points: run "
                                "tools/session_setup.py columns first")
        geo = fg.FaceGeometry.from_dict(stored)
        blank = reader_for(cfg, session, geo)
        imgs = {}
        for k, p in paths.items():
            imgs[k] = cv2.imread(p)
            if imgs[k] is None:
                raise TemplateError("%s could not be read" % p)
        cuts = cut(cfg, blank, imgs["up"], "up", geo, FLOWERS + [None] * 9)
        cut(cfg, blank, imgs["turned"], "turned", geo, FLOWERS + [None] * 9)   # all 17 there?
        crops = {t: c for t, c, _, _ in cuts if t is not None}
        templates = {**load_templates(cfg.get("vision.hand_camera.templates_dir", str)),
                     **crops}
        reader = hand_tile_reader(cfg, templates)
        reads = {k: [reader.read_quad(imgs[k], geo.quad(p)) for p in range(17)] for k in imgs}
    except (TemplateError, lf.LabFileError, ConfigError, sl.SessionError, fg.GeometryError,
            ValueError) as exc:
        print("STOP: %s" % exc, file=sys.stderr)
        return 1
    os.makedirs(out)
    for t, c in crops.items():
        cv2.imwrite(os.path.join(out, "%02d_%s.png" % (t, tile_name(t))), c)
    bad = []
    print("box  upright             turned 180          result")
    for p in range(17):
        a, b = reads["up"][p], reads["turned"][p]
        want = FLOWERS[p] if p < 8 else a.label
        ok = a.label == want and b.label == want and a.accepted and b.accepted
        if not ok:
            bad.append(p + 1)
        print("%3d  %-4s %s margin %.3f   %-4s margin %.3f     %s"
              % (p + 1, tile_name(a.label), tile_name_zh(a.label), a.margin,
                 tile_name(b.label), b.margin, "ok" if ok else "CHECK"))
    with open(os.path.join(out, "templates.json"), "w", encoding="utf-8") as fp:
        json.dump(dict(images={k: os.path.basename(p) for k, p in paths.items()},
                       session=session["date"], face_size_px=cfg.get("vision.match.face_size_px"),
                       face_margin=cfg.get(MARGIN_KEY), crop="face_geometry",
                       reads={k: [r.as_dict() for r in v] for k, v in reads.items()},
                       not_ok=bad), fp, indent=1, ensure_ascii=False)
    print("8 flower templates saved in %s" % out)
    print("FLOWERS OK" if not bad else "FLOWERS: look at box %s" % ", ".join(map(str, bad)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
