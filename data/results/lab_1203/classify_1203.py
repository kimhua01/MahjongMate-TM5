"""Lab 12/03 offline (12/04): webcam tile reading with the geometric
front-face crop (vision/face_geometry.py) and the 12/03 ruler-free templates.

Run from the repo root:
  .venv/bin/python data/results/lab_1203/classify_1203.py data/results/lab_1203

Truth orders are what the images show (checked by eye, 12/04), not what the lab procedure
asked for: labels_A / labels_A_flip were taken WITHOUT re-ordering the row_17 tiles
(pixel difference labels_A vs row_17_retake 4-12 grey levels = noise), so their order is
the row_17 order; row_17_armpose shows the labels_B order, some tiles upside down.

Tests
  (a) row_17_retake           12/03 templates, row_17 order (same positions as labels_A)
  (b) labels_A_flip, _B_flip  12/03 templates, all 17 upside down (same positions)
  (c) row_17_armpose          12/03 templates, arm at the photo pose, labels_B order
  (d) cross-session           12/03 templates -> 12/02 images and 12/02 templates ->
                              12/03 images: the only test where a tile stands at
                              another position (and webcam place) than its template.
                              12/02 has the 排尺 in front of positions 2-17, so in (d) the
                              templates hold only the upper `D_KEEP` of the face; the
                              queries keep the whole face, so the template can slide to
                              the top (upright) or, turned 180 deg, to the bottom.
"""
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, ".")
from mahjong.tiles import parse_tiles, tile_name  # noqa: E402
from vision import face_geometry as fg  # noqa: E402
from vision.classify import TemplateClassifier  # noqa: E402
from vision.tile_reader import face_query  # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else "data/results/lab_1203"
TILE_W, PITCH = 24.73, 35.8
FACE = (60, 80)            # vision.match.face_size_px
MARGIN = 0.06              # vision.match.face_margin
BORDER = 10                # shift search +-10 px (config 4 was for the blob box)
SCALES = (0.9, 1.0, 1.1)   # vision.match.scales
D_KEEP = 0.85              # (d): upper 85 % of the face (12/02 排尺 hides <= 13.9 %)

ROW17 = parse_tiles("87654321p") + parse_tiles("987654321m")       # box 1 -> 17
LAB_A_1202 = parse_tiles("123456789m 12345678p")
LAB_B = parse_tiles("9p 123456789s ESWNCFP")
assert len(ROW17) == len(LAB_B) == 17

SETS = {
    "1203": dict(session="data/lab_1203/session_layout_163753.json",
                 geo_images=["row_17_retake", "labels_A", "labels_B"],
                 templates={"labels_A": ROW17, "labels_B": LAB_B},
                 tests={"row_17_retake": ROW17, "labels_A_flip": ROW17,
                        "labels_B_flip": LAB_B, "row_17_armpose": LAB_B}),
    "1202": dict(session="data/lab_1202/session_layout_210807.json",
                 geo_images=["row_17", "labels_A", "labels_B"],
                 templates={"labels_A": LAB_A_1202, "labels_B": LAB_B},
                 tests={"row_17": LAB_A_1202[::-1], "labels_A": LAB_A_1202,
                        "labels_B": LAB_B}),
}


def img(day, name):
    im = cv2.imread("data/lab_%s/webcam/%s.png" % (day, name))
    assert im is not None, (day, name)
    return im


def geometry(day, bottom_from=None):
    s = SETS[day]
    pts = json.load(open(s["session"]))["webcam"]["points_px"]
    return fg.build([img(day, n) for n in s["geo_images"]], pts, TILE_W, PITCH,
                    bottom_from=bottom_from)


def shorten(quad, keep):
    """Upper `keep` of the face quad (top edge kept)."""
    (x0, y0), (x1, y1), (x2, y2), (x3, y3) = quad
    return [[x0, y0], [x1, y1], [x2, y1 + keep * (y2 - y1)], [x3, y0 + keep * (y3 - y0)]]


def face_size(keep):
    return (FACE[0], int(round(FACE[1] * keep)))


def crops(im, geo, border, keep=1.0):
    size = face_size(keep)
    return [face_query(im, shorten(geo.quad(k), keep), size, MARGIN, border) for k in range(17)]


def classifier(day, geo, keep=1.0):
    clf = TemplateClassifier(BORDER, color=True, scales=SCALES)
    faces = {}
    for name, order in SETS[day]["templates"].items():
        for k, face in enumerate(crops(img(day, name), geo, 0, keep)):
            clf.add(order[k], face)
            faces[order[k]] = (face, name, k + 1)
    assert len(clf.templates) == 34
    return clf, faces


def read_image(clf, im, geo, truth):
    t0 = time.perf_counter()
    qs = crops(im, geo, BORDER)
    rows = []
    for k, q in enumerate(qs):
        sc = clf.scores(q)
        ranked = sorted(sc.items(), key=lambda kv: -kv[1][0])
        (b, (s, rot)), (r, (rs, _)) = ranked[0], ranked[1]
        st = sc[truth[k]][0]
        rows.append(dict(pos=k + 1, truth=tile_name(truth[k]), read=tile_name(b),
                         ok=b == truth[k], score=round(s, 3), margin=round(s - rs, 3),
                         runner_up=tile_name(r), rotated=rot,
                         truth_score=round(st, 3),
                         # wrong reads: how far the truth is behind the winner
                         truth_gap=round(s - st, 3)))
    dt = time.perf_counter() - t0
    return rows, dt


def summary(rows):
    ok = sum(r["ok"] for r in rows)
    m_ok = [r["margin"] for r in rows if r["ok"]]
    conf = ["%s->%s" % (r["truth"], r["read"]) for r in rows if not r["ok"]]
    near = ["%s/%s %.3f" % (r["truth"], r["runner_up"], r["margin"])
            for r in sorted(rows, key=lambda r: r["margin"]) if r["ok"]][:3]
    return ok, (min(m_ok) if m_ok else None), conf, near


def table(title, rows, dt):
    ok, mmin, conf, near = summary(rows)
    lines = ["%s: %d/%d correct, %.2f s per image (17 crops + match)" % (title, ok, len(rows), dt),
             "pos truth read  ok  score  margin  runner-up  rot   (wrong: truth score, gap)"]
    for r in rows:
        extra = "" if r["ok"] else "   truth %.3f, gap %.3f" % (r["truth_score"], r["truth_gap"])
        lines.append("%3d %-5s %-5s %-3s %.3f  %.3f   %-5s      %-5s%s" % (
            r["pos"], r["truth"], r["read"], "ok" if r["ok"] else "NO", r["score"], r["margin"],
            r["runner_up"], "180" if r["rotated"] else "0", extra))
    lines.append("  lowest margin of the correct reads: %s; wrong: %s; closest correct: %s"
                 % ("%.3f" % mmin if mmin is not None else "-", ", ".join(conf) or "none",
                    ", ".join(near)))
    return "\n".join(lines)


def contact_sheet(faces, path):
    """34 templates x2 with label, rows of 17 (to check the order by eye)."""
    labels = sorted(faces)
    fh, fw = faces[labels[0]][0].shape[:2]
    cw, ch, pad = 2 * fw, 2 * fh, 8
    sheet = np.full((2 * (ch + 34) + pad, 17 * (cw + pad) + pad, 3), 255, np.uint8)
    for i, lab in enumerate(labels):
        face, name, box = faces[lab]
        r, c = i // 17, i % 17
        x, y = pad + c * (cw + pad), pad + r * (ch + 34)
        sheet[y:y + ch, x:x + cw] = cv2.resize(face, (cw, ch), interpolation=cv2.INTER_NEAREST)
        cv2.putText(sheet, "%s %s%d" % (tile_name(lab), name[-1], box), (x, y + ch + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(path, sheet)


def overlay(im, geo, path):
    out = im.copy()
    for k in range(17):
        q = np.int32(np.round(geo.quad(k)))
        cv2.polylines(out, [q], True, (0, 0, 255), 2)
        cv2.putText(out, str(k + 1), (int(q[0][0]), int(q[0][1]) - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    cv2.imwrite(path, out[700:1000])


def main():
    os.makedirs(OUT, exist_ok=True)
    res, text = {}, []
    g03 = geometry("1203")
    # 12/02: bottoms hidden by the 排尺 -> face height from the 12/03 height / width
    # ratio per position, applied to the 12/02 widths (similar webcam place: both
    # about 475 mm from the row, pos 1 left); used only for the cross-session test.
    # first pass only for the 12/02 centres and widths; the bottoms are hidden (排尺), so a
    # placeholder height line (100 px) is given; since 12/04 build() refuses the ruler edge
    g02_top = geometry("1202", bottom_from=(100.0, 0.0))
    ratio = [g03.height(k) / g03.widths[k] for k in range(17)]
    h02 = [ratio[k] * g02_top.widths[k] for k in range(17)]
    u02 = [c[0] for c in g02_top.centres]
    hb, ha = np.polyfit(u02, h02, 1)
    g02 = geometry("1202", bottom_from=(ha, hb))
    res["geometry"] = {"1203": g03.as_dict(), "1202": g02.as_dict()}
    text.append("Face geometry 12/03: height %.0f -> %.0f px, width %.0f -> %.0f px (pos 1 -> 17); "
                "top line from positions %s, bottom line from %s"
                % (g03.height(0), g03.height(16), g03.widths[0], g03.widths[16],
                   g03.info["top_used"], g03.info["bottom_used"]))
    text.append("Face geometry 12/02: top line from positions %s; height from the 12/03 "
                "height/width ratio: %.0f -> %.0f px" % (g02.info["top_used"], g02.height(0),
                                                         g02.height(16)))
    overlay(img("1203", "row_17_retake"), g03, os.path.join(OUT, "face_quads_1203.png"))
    overlay(img("1202", "row_17"), g02, os.path.join(OUT, "face_quads_1202.png"))

    clf03, faces03 = classifier("1203", g03)
    contact_sheet(faces03, os.path.join(OUT, "contact_sheet_1203.png"))
    times = []
    for name, truth in SETS["1203"]["tests"].items():
        rows, dt = read_image(clf03, img("1203", name), g03, truth)
        times.append(dt)
        res[name] = dict(rows=rows, seconds=round(dt, 3))
        text.append("\n" + table("12/03 templates -> 12/03 %s" % name, rows, dt))

    text.append("\n(d) cross-session, templates = upper %d %% of the face, queries = whole face" % round(100 * D_KEEP))
    c03k, _ = classifier("1203", g03, D_KEEP)
    c02k, _ = classifier("1202", g02, D_KEEP)
    res["cross"] = {}
    for src, clf, day, geo in (("1203", c03k, "1202", g02), ("1202", c02k, "1203", g03)):
        for name, truth in SETS[day]["tests"].items():
            rows, dt = read_image(clf, img(day, name), geo, truth)
            times.append(dt)
            res["cross"]["%s->%s_%s" % (src, day, name)] = dict(rows=rows, seconds=round(dt, 3))
            text.append("\n" + table("%s/%s templates -> %s/%s %s" % (src[:2], src[2:], day[:2],
                                                                     day[2:], name), rows, dt))
    # same-session control with the shortened face (is the 85 % crop itself a loss?)
    text.append("\nControl: 12/03 templates (upper %d %% of the face) -> 12/03 images"
                % round(100 * D_KEEP))
    for name, truth in SETS["1203"]["tests"].items():
        rows, dt = read_image(c03k, img("1203", name), g03, truth)
        ok, mmin, conf, _ = summary(rows)
        text.append("  %-15s %2d/17, lowest correct margin %s, wrong %s"
                    % (name, ok, "%.3f" % mmin if mmin is not None else "-", conf or "none"))
    text.append("\nTime per image (17 crops + 34 classes x 3 scales x 2 orientations), "
                "laptop: %.2f-%.2f s, mean %.2f s" % (min(times), max(times), np.mean(times)))
    res["params"] = dict(face=FACE, margin=MARGIN, border=BORDER, scales=SCALES, d_keep=D_KEEP)
    with open(os.path.join(OUT, "classify_1203.json"), "w", encoding="utf-8") as fp:
        json.dump(res, fp, indent=1, ensure_ascii=False)
    with open(os.path.join(OUT, "classify_1203.txt"), "w", encoding="utf-8") as fp:
        fp.write("\n".join(text) + "\n")
    print("\n".join(text))


if __name__ == "__main__":
    main()
