"""Cut the webcam templates from the two labelled row images.

  .venv/bin/python tools/make_webcam_templates.py --lab data/lab_MMDD
        = webcam/labels_A.png, webcam/labels_B.png and the newest session_layout_*.json
          WITH webcam points (written by tools/session_setup.py columns that day)
  options: --a / --b / --session (other files), --out DIR, --config PATH,
           --a-order / --b-order "tiles box 1 -> 17" when the row in the image is not
           in the default order (12/03: labels_A stood in the row_17 order,
           --a-order "87654321p 987654321m")

The teammates stand the 34 classes in the hand row, box 1 -> 17:
  labels_A  1m 2m 3m 4m 5m 6m 7m 8m 9m 1p 2p 3p 4p 5p 6p 7p 8p
  labels_B  9p 1s 2s 3s 4s 5s 6s 7s 8s 9s E S W N C F P
The 17 webcam points of that session (session_layout.json "webcam", from
tools/session_setup.py columns) give the front face of every box by geometry
(vision/face_geometry.py, 12/04: the session file's webcam.face_geometry from
tools/session_setup.py columns; if the file has none, built from the two label images;
replaces the ivory-blob box, which took
in the guide paper, things behind the row and the side faces). Each face
is warped with vision/tile_reader.face_query (vision.hand_camera.face_margin,
vision.match.face_size_px, no border) and
saved as NN_<name>.png (NN = tile index, the format tile_reader.load_templates reads).
The ivory-blob reader of vision/hand_row.py is still used to check that 17 tiles stand.
Refuses if an image does not show exactly 17 tiles (one per box), if its size is not
the size of the session's webcam points, or if the output folder already has PNGs.
Also writes contact_sheet.png (every crop with its box and label, to check the order
by eye) and templates.json (sources, boxes, offsets). Nothing moves; laptop only.
Default output: vision/templates/webcam_MMDD/ (date of the session file).
"""
from __future__ import annotations

import argparse
import datetime as _dt
import glob
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from common import session_layout as sl  # noqa: E402
from common.config import DEFAULT_PATH, Config, ConfigError  # noqa: E402
from mahjong.tiles import parse_tiles, tile_name  # noqa: E402
from robot.positions import SessionLayoutPositions  # noqa: E402
from tools import lab_files as lf  # noqa: E402
from vision import face_geometry as fg  # noqa: E402
from vision.hand_row import MARGIN_KEY, HandRowReader  # noqa: E402
from vision.tile_reader import face_query  # noqa: E402

ORDER = {"A": parse_tiles("123456789m 12345678p"),
         "B": parse_tiles("9p 123456789s ESWNCFP")}


class TemplateError(Exception):
    """The label images cannot give templates. Nothing was written."""


def reader_for(cfg: Config, session: dict, geo: "fg.FaceGeometry") -> HandRowReader:
    pos = SessionLayoutPositions(data=session)
    cam = pos.webcam_points()
    if not cam:
        raise TemplateError("the session file has no webcam points (tools/session_setup.py "
                            "columns was not run that session)")
    pts = pos.xy()
    spacing = [float(np.hypot(a[0] - b[0], a[1] - b[1])) for a, b in zip(pts, pts[1:])]
    return HandRowReader(cfg, cam["points_px"], cam["size_px"], spacing, None, geo)


def cut(cfg: Config, reader: HandRowReader, img: np.ndarray, which: str,
        geo: "fg.FaceGeometry", order):
    """[(label, crop, box, offset_mm)] for the 17 boxes of one label image."""
    try:
        res = reader.read(img)
    except ConfigError as exc:
        raise TemplateError("labels_%s: %s" % (which, exc)) from exc
    if res.standing != list(range(1, 18)):
        missing = sorted(set(range(1, 18)) - set(res.standing))
        raise TemplateError("labels_%s shows %d tiles, need all 17 (no tile found at box %s). "
                            "Nothing written" % (which, len(res.standing), missing))
    face = cfg.get_vector("vision.match.face_size_px", 2)
    margin = cfg.get(MARGIN_KEY, float)
    out = []
    for pos, label in enumerate(order, 1):
        crop = face_query(img, geo.quad(pos - 1), face, margin, 0)
        out.append((label, crop, res.boxes[pos], res.offsets[pos]))
    return out


def contact_sheet(items) -> np.ndarray:
    """Rows A and B: each crop x2 with 'A3 3m' under it."""
    fh, fw = items[0][2].shape[:2]
    cw, ch, pad = 2 * fw, 2 * fh, 8
    cols = 17
    sheet = np.full((2 * (ch + 34) + pad, cols * (cw + pad) + pad, 3), 255, np.uint8)
    for k, (which, pos, crop, label) in enumerate(items):
        r, c = k // cols, k % cols
        x, y = pad + c * (cw + pad), pad + r * (ch + 34)
        sheet[y:y + ch, x:x + cw] = cv2.resize(crop, (cw, ch), interpolation=cv2.INTER_NEAREST)
        cv2.putText(sheet, "%s%d %s" % (which, pos, tile_name(label)), (x, y + ch + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    return sheet


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lab", help="data/lab_MMDD folder as the lab procedure saves it")
    ap.add_argument("--a", help="labels_A image (1m..9m, 1p..8p)")
    ap.add_argument("--b", help="labels_B image (9p, 1s..9s, E S W N C F P)")
    ap.add_argument("--session", help="session_layout JSON of that session (with webcam points)")
    ap.add_argument("--config", default=DEFAULT_PATH)
    ap.add_argument("--out", help="output folder (default vision/templates/webcam_MMDD)")
    ap.add_argument("--a-order", help="tiles in labels_A, box 1 -> 17 (default "
                    "order 123456789m 12345678p)")
    ap.add_argument("--b-order", help="tiles in labels_B, box 1 -> 17 (default 9p "
                    "123456789s ESWNCFP)")
    args = ap.parse_args(argv)
    try:
        if args.lab is None and not all((args.a, args.b, args.session)):
            raise TemplateError("give --lab, or all of --a --b --session")
        args.a = args.a or lf.webcam(args.lab, "labels_A")
        args.b = args.b or lf.webcam(args.lab, "labels_B")
        args.session = args.session or lf.newest_session(args.lab, need_webcam=True)
        print("labels_A %s\nlabels_B %s\nsession  %s" % (args.a, args.b, args.session))
        cfg = Config.load(args.config)
        session = sl.load(args.session, require_today=False)
        out = args.out or os.path.join(HERE, "vision", "templates", "webcam_%s" % _dt.date
                                       .fromisoformat(session["date"]).strftime("%m%d"))
        if glob.glob(os.path.join(out, "*.png")):
            raise TemplateError("%s already has PNG files: choose another --out" % out)
        orders = {"A": parse_tiles(args.a_order) if args.a_order else ORDER["A"],
                  "B": parse_tiles(args.b_order) if args.b_order else ORDER["B"]}
        if any(len(o) != 17 for o in orders.values()) or \
                sorted(orders["A"] + orders["B"]) != list(range(34)):
            raise TemplateError("--a-order and --b-order must hold 17 tiles each and all 34 "
                                "classes once")
        imgs = {}
        for which, path in (("A", args.a), ("B", args.b)):
            imgs[which] = cv2.imread(path)
            if imgs[which] is None:
                raise TemplateError("%s could not be read" % path)
        pts = SessionLayoutPositions(data=session).xy()
        pitch_mm = float(np.hypot(pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1])) / 16
        if not session.get("webcam"):
            raise TemplateError("the session file has no webcam points (tools/session_setup.py "
                                "columns was not run that session)")
        try:
            stored = session["webcam"].get("face_geometry")
            geo = fg.FaceGeometry.from_dict(stored) if stored else \
                fg.build([imgs["A"], imgs["B"]], session["webcam"]["points_px"],
                         cfg.get("tiles.width_mm", float), pitch_mm)
        except fg.GeometryError as exc:
            raise TemplateError("face geometry: %s" % exc) from exc
        reader = reader_for(cfg, session, geo)
        cuts = {w: cut(cfg, reader, imgs[w], w, geo, orders[w]) for w in ("A", "B")}
    except (TemplateError, lf.LabFileError, ConfigError, sl.SessionError, ValueError) as exc:
        print("STOP: %s" % exc, file=sys.stderr)
        return 1
    os.makedirs(out, exist_ok=True)
    info, items = [], []
    for which in ("A", "B"):
        for pos, (label, crop, box, off) in enumerate(cuts[which], 1):
            name = "%02d_%s.png" % (label, tile_name(label))
            cv2.imwrite(os.path.join(out, name), crop)
            items.append((which, pos, crop, label))
            info.append(dict(file=name, image=which, box=pos, box_px=list(box),
                             offset_mm=off))
    cv2.imwrite(os.path.join(out, "contact_sheet.png"), contact_sheet(items))
    with open(os.path.join(out, "templates.json"), "w", encoding="utf-8") as fp:
        json.dump(dict(labels_A=os.path.abspath(args.a), labels_B=os.path.abspath(args.b),
                       session=session["date"], face_size_px=cfg.get("vision.match.face_size_px"),
                       face_margin=cfg.get(MARGIN_KEY), crop="face_geometry",
                       geometry_from="session file" if stored else "labels_A + labels_B",
                       order_A=[tile_name(t) for t in orders["A"]],
                       order_B=[tile_name(t) for t in orders["B"]],
                       face_geometry=geo.as_dict(), templates=info),
                  fp, indent=1, ensure_ascii=False)
    print("34 templates in %s; check the order on %s"
          % (out, os.path.join(out, "contact_sheet.png")))
    big = [(d["image"], d["box"], d["offset_mm"]) for d in info if abs(d["offset_mm"]) > 5.0]
    if big:
        print("note: tiles far from their box centre (image, box, mm): %s" % big)
    return 0


if __name__ == "__main__":
    sys.exit(main())
