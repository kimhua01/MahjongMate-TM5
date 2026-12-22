"""Printable 1:1 placement guide for the 17 hand-row positions.

  .venv/bin/python tools/make_placement_guide.py           -> docs/placement_guide_A.pdf
  .venv/bin/python tools/make_placement_guide.py --spaced  -> docs/placement_guide.pdf

Touching row (default since 12/08), 2 A4 landscape sheets:
a START line at the outer edge of tile 1 and an END line at the outer edge of tile 17
(17 x 24.70 = 419.9 mm apart), the row centre line and the two footprint edge lines
(dashed), a short mark at every seam and the numbers 1..17 on the back side (away from
the webcam, so the webcam sees only white paper under the faces), crosses at the centres
of tiles 1, 9 and 17 (the arm points of method B: config layout.method_b_tile1_xy /
method_b_tile17_xy, 16 x 24.70 = 395.2 mm apart). The sheet-2 cut runs through the seam
between tiles 9 and 10.

Spaced row (--spaced, the 11/26 - 12/07 guide, kept for the old sessions):

17 boxes (tile footprint 24.73 x 19.12 mm, the size of a standing tile on the
table) at 35.80 mm pitch, a cross at every box centre (jog target), on 3 A4
landscape sheets:
  - sheet 2 and 3 have a dashed CUT line on the left; the cut edge goes onto the
    "sheet 2 / sheet 3 edge here" line of the previous sheet, and the row line
    and the two box-edge lines must continue straight across the joint;
  - every sheet has a 100 mm scale bar: check it with a ruler (print at 100 %,
    "Actual size"; a wrong scale moves position 17 by several mm).
Pure Python PDF (Helvetica, no packages); ASCII text only.
"""
from __future__ import annotations

import argparse
import os
import sys
from typing import List, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "docs", "placement_guide.pdf")
OUT_A = os.path.join(ROOT, "docs", "placement_guide_A.pdf")
PITCH_A = 24.70                     # touching row: tile width (12/08, config layout.pitch_mm)
CUT_A = 8.5 * PITCH_A               # sheet-2 cut on the seam between tiles 9 and 10

N = 17
PITCH = 35.80                       # mm (405 x sqrt(2) / 16 = 35.797, 11/26 row)
TILE_W, TILE_T = 24.73, 19.12       # footprint of a standing tile: along the row x front-back
PAGE_W, PAGE_H = 297.0, 210.0       # A4 landscape, mm
ROW_Y = 105.0                       # row centre line on the page
CUTS = (6.5 * PITCH, 12.5 * PITCH)  # cut lines in the gaps 7|8 and 13|14 (row coordinate s, mm)
HIDDEN = 12.0                       # strip of a sheet that the next sheet covers
CUT_X = 15.0                        # page x of the cut line on sheets 2 and 3
MM = 72.0 / 25.4

Op = Tuple                          # ("rect"|"line"|"text"|"dash"|"width", ...) in page mm


def centre_s(k: int) -> float:
    """Row coordinate of box k (1..17): 0 at tile 1."""
    return (k - 1) * PITCH


def sheets() -> List[Tuple[float, float, float]]:
    """(s_start, s_end, page x of s_start) for each sheet."""
    first = -TILE_W / 2 - 8.0
    last = centre_s(N) + TILE_W / 2 + 8.0
    return [(first, CUTS[0] + HIDDEN, 14.0),
            (CUTS[0], CUTS[1] + HIDDEN, CUT_X),
            (CUTS[1], last, CUT_X)]


def page_ops(i: int) -> List[Op]:
    s0, s1, x0 = sheets()[i]
    X = lambda s: x0 + (s - s0)
    ops: List[Op] = [("width", 0.25)]
    # row line and the two box-edge lines, across the whole sheet (straight across joints)
    for dy, dash in ((0.0, None), (TILE_T / 2, (1.5, 1.5)), (-TILE_T / 2, (1.5, 1.5))):
        ops += [("dash", dash), ("line", X(s0), ROW_Y + dy, X(s1), ROW_Y + dy)]
    ops.append(("dash", None))
    ops.append(("width", 0.4))
    for k in range(1, N + 1):
        c = centre_s(k)
        a, b = c - TILE_W / 2, c + TILE_W / 2
        if b <= s0 or a >= s1:
            continue
        if a >= s0 and b <= s1:
            ops.append(("rect", X(a), ROW_Y - TILE_T / 2, TILE_W, TILE_T))
            ops += [("line", X(c) - 3, ROW_Y, X(c) + 3, ROW_Y),
                    ("line", X(c), ROW_Y - 3, X(c), ROW_Y + 3)]
            ops.append(("text", X(c) - (1.9 if k > 9 else 1.0), ROW_Y + TILE_T / 2 + 3, 5.0,
                        str(k)))
    ops.append(("width", 0.25))
    # joints
    if i > 0:
        ops += [("dash", (3.0, 2.0)), ("line", X(s0), 20.0, X(s0), PAGE_H - 20.0), ("dash", None),
                ("text", X(s0) + 1.5, PAGE_H - 24.0, 3.2, "CUT along the dashed line"),
                ("text", X(s0) + 1.5, PAGE_H - 29.0, 3.2,
                 "and put this edge on the line of sheet %d" % i)]
    if i < 2:
        xe = X(CUTS[i])
        ops += [("width", 0.5), ("line", xe, 25.0, xe, PAGE_H - 25.0), ("width", 0.25),
                ("text", xe + 1.5, 30.0, 3.0, "sheet %d edge here" % (i + 2))]
    # labels
    ops.append(("text", 14.0, PAGE_H - 12.0, 4.2,
                "MahjongMate placement guide  sheet %d / 3   pitch %.2f mm, box %.2f x %.2f mm"
                % (i + 1, PITCH, TILE_W, TILE_T)))
    ops.append(("text", 14.0, PAGE_H - 18.0, 3.2,
                "Print at 100 % (Actual size). Check the 100 mm bar with a ruler."))
    ops.append(("text", X(s0) + 2.0, ROW_Y - TILE_T / 2 - 7.0, 3.2,
                "FACE SIDE: the tile faces look this way (toward the webcam)"))
    if i == 0:
        ops.append(("text", X(centre_s(1)) - 10.0, ROW_Y + TILE_T / 2 + 12.0, 3.2,
                    "TILE 1 = far from the robot base"))
    if i == 2:
        ops.append(("text", X(centre_s(N)) - 40.0, ROW_Y + TILE_T / 2 + 12.0, 3.2,
                    "TILE 17 = near the robot base"))
    # 100 mm scale bar with 10 mm ticks
    bx, by = 40.0 if i == 0 else 40.0 + CUT_X, 35.0
    ops += [("width", 0.4), ("line", bx, by, bx + 100.0, by)]
    for t in range(11):
        h = 4.0 if t % 5 == 0 else 2.0
        ops.append(("line", bx + 10.0 * t, by, bx + 10.0 * t, by + h))
    ops += [("width", 0.25), ("text", bx + 38.0, by - 6.0, 3.5, "100 mm")]
    return ops


# ---- touching row -------------------------------------------------------------------------
def centre_a(k: int) -> float:
    """Row coordinate of tile k (1..17) in the touching row: 0 at tile 1's centre."""
    return (k - 1) * PITCH_A


def sheets_a() -> List[Tuple[float, float, float]]:
    first = -PITCH_A / 2 - 14.0
    last = centre_a(N) + PITCH_A / 2 + 14.0
    return [(first, CUT_A + HIDDEN, 14.0), (CUT_A, last, CUT_X)]


def page_ops_a(i: int) -> List[Op]:
    s0, s1, x0 = sheets_a()[i]
    X = lambda s: x0 + (s - s0)                                 # noqa: E731
    start, end = -PITCH_A / 2, centre_a(N) + PITCH_A / 2
    back, face = ROW_Y + TILE_T / 2, ROW_Y - TILE_T / 2         # back side = up on the page
    ops: List[Op] = [("width", 0.25), ("line", X(s0), ROW_Y, X(s1), ROW_Y)]
    a, b = max(s0, start), min(s1, end)
    if b > a:                                                   # footprint edges (dashed)
        ops += [("dash", (1.5, 1.5)), ("line", X(a), back, X(b), back),
                ("line", X(a), face, X(b), face), ("dash", None)]
    ops.append(("width", 0.6))
    for s, name in ((start, "START"), (end, "END")):
        if s0 <= s <= s1:
            ops.append(("line", X(s), face - 10.0, X(s), back + 10.0))
            ops.append(("text", X(s) - (13.0 if name == "START" else 0.0) + 1.0, back + 12.0,
                        3.5, name))
    ops.append(("width", 0.3))
    for k in range(1, N):                                       # seam marks, back side
        s = centre_a(k) + PITCH_A / 2
        if s0 < s < s1:
            ops.append(("line", X(s), back, X(s), back + 3.0))
    for k in range(1, N + 1):
        c = centre_a(k)
        if s0 + 3 < c < s1 - 3 and not (i == 0 and c > CUT_A):
            ops.append(("text", X(c) - (1.9 if k > 9 else 1.0), back + 5.0, 3.5, str(k)))
        if k in (1, 9, N) and s0 + 4 < c < s1 - 4 and not (i == 0 and c > CUT_A):
            ops += [("width", 0.4), ("line", X(c) - 4, ROW_Y, X(c) + 4, ROW_Y),
                    ("line", X(c), ROW_Y - 4, X(c), ROW_Y + 4), ("width", 0.3)]
    ops.append(("width", 0.25))
    if i == 1:
        ops += [("dash", (3.0, 2.0)), ("line", X(s0), 20.0, X(s0), PAGE_H - 20.0), ("dash", None),
                ("text", X(s0) + 1.5, PAGE_H - 24.0, 3.2, "CUT along the dashed line"),
                ("text", X(s0) + 1.5, PAGE_H - 29.0, 3.2, "and put this edge on the line of sheet 1")]
    else:
        xe = X(CUT_A)
        ops += [("width", 0.5), ("line", xe, 25.0, xe, PAGE_H - 25.0), ("width", 0.25),
                ("text", xe + 1.5, 30.0, 3.0, "sheet 2 edge here")]
    ops.append(("text", 14.0, PAGE_H - 12.0, 4.2,
                "MahjongMate placement guide A (tiles touching)  sheet %d / 2   tile %.2f mm, "
                "START to END %.1f mm" % (i + 1, PITCH_A, end - start)))
    ops.append(("text", 14.0, PAGE_H - 18.0, 3.2,
                "Print at 100 % (Actual size). Check the 100 mm bar with a ruler. "
                "Crosses = tile 1, 9, 17 centres (arm points)."))
    ops.append(("text", X(max(s0, start)) + 3.0, face - 7.0, 3.2,
                "FACE SIDE: the tile faces look this way (toward the webcam)"))
    if i == 0:
        ops.append(("text", X(start) + 2.0, back + 18.0, 3.2, "TILE 1 = far from the robot base"))
    else:
        ops.append(("text", X(end) - 52.0, back + 18.0, 3.2, "TILE 17 = near the robot base"))
    bx, by = 40.0 if i == 0 else 40.0 + CUT_X, 35.0
    ops += [("width", 0.4), ("line", bx, by, bx + 100.0, by)]
    for t in range(11):
        ops.append(("line", bx + 10.0 * t, by, bx + 10.0 * t, by + (4.0 if t % 5 == 0 else 2.0)))
    ops += [("width", 0.25), ("text", bx + 38.0, by - 6.0, 3.5, "100 mm")]
    return ops


def _esc(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def content_stream(ops: List[Op]) -> bytes:
    out = ["%.6f 0 0 %.6f 0 0 cm" % (MM, MM), "0 0 0 RG 0 0 0 rg"]
    for op in ops:
        kind = op[0]
        if kind == "width":
            out.append("%.3f w" % op[1])
        elif kind == "dash":
            out.append("[] 0 d" if op[1] is None else "[%.2f %.2f] 0 d" % op[1])
        elif kind == "line":
            out.append("%.3f %.3f m %.3f %.3f l S" % op[1:])
        elif kind == "rect":
            out.append("%.3f %.3f %.3f %.3f re S" % op[1:])
        elif kind == "text":
            x, y, size, text = op[1:]
            out.append("BT /F1 %.2f Tf %.3f %.3f Td (%s) Tj ET" % (size, x, y, _esc(text)))
    return ("\n".join(out) + "\n").encode("ascii")


def pdf_bytes(pages: List[List[Op]]) -> bytes:
    objs: List[bytes] = []
    n = len(pages)
    kids = " ".join("%d 0 R" % (4 + 2 * k) for k in range(n))
    objs.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objs.append(("<< /Type /Pages /Kids [%s] /Count %d >>" % (kids, n)).encode())
    objs.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    for k, ops in enumerate(pages):
        stream = content_stream(ops)
        objs.append(("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 %.3f %.3f] "
                     "/Resources << /Font << /F1 3 0 R >> >> /Contents %d 0 R >>"
                     % (PAGE_W * MM, PAGE_H * MM, 5 + 2 * k)).encode())
        objs.append(b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"endstream")
    body = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, o in enumerate(objs, 1):
        offsets.append(len(body))
        body += b"%d 0 obj\n" % i + o + b"\nendobj\n"
    xref = len(body)
    body += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    for off in offsets:
        body += b"%010d 00000 n \n" % off
    body += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref)
    return bytes(body)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spaced", action="store_true",
                    help="the old spaced 35.80 mm box guide (11/26 - 12/07)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    sh, ops = (sheets, page_ops) if args.spaced else (sheets_a, page_ops_a)
    out = args.out or (OUT if args.spaced else OUT_A)
    for i, (s0, s1, x0) in enumerate(sh()):
        if x0 + (s1 - s0) > PAGE_W - 8.0:
            raise SystemExit("sheet %d does not fit on A4" % (i + 1))
    data = pdf_bytes([ops(i) for i in range(len(sh()))])
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "wb") as fp:
        fp.write(data)
    print("%s  (%d sheets, %.1f kB)" % (out, len(sh()), len(data) / 1024))
    return 0


if __name__ == "__main__":
    sys.exit(main())
