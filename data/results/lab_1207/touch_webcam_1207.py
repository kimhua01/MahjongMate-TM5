"""12/08: the runtime webcam reader on the 12/07 touching-row images.

Run from the repo root:
  .venv/bin/python data/results/lab_1207/touch_webcam_1207.py

Reader = vision/hand_row.HandRowReader + hand_tile_reader with the real
config/mahjongmate.json (templates webcam_1203, face_margin 0.14, read_border_px 10,
min_margin 0.05), built as app/main.py builds it. Nothing in the reader is changed.

Baseline: row_A / row_A_2 (spaced row, method-B boxes) with the 12/07 session file
(clicked points + face geometry from tools/session_setup.py columns).

Touching row (step 8 of the 12/07 lab procedure): 17 tiles touching, 9m on box 9, total length
420 mm (record sheet) -> pitch P = 420 / 17 = 24.706 mm. The webcam and the guide did not
move between row_A (19:50) and touch_1 (20:27), so the 17 touching-face points are
PREDICTED, not clicked: the row_A clicks give the projective map u(s) of the table line
(s = mm along the row from box 1, fitted as u = (a s + b) / (c s + 1), the same model as
vision/face_geometry.fit_u), and touching tile j (0..16) is at s = 8 * pitch_A + (j - 8) * P.
The predicted seams are then compared with the dark seam lines measured in touch_1.
Face geometry for the touching row = face_geometry.build on touch_1 + touch_2 with these
points (what `session_setup.py columns` would store).

180 deg: no real image of a touching row with upside-down tiles exists. A SYNTHETIC
image turns the face of every second tile (positions 2, 4, ..., 16) by 180 deg in place
(the face quad's box), so both orientations are in one image.

Truth = what the images show (checked by eye 12/08): box 1 -> 17 = 8p 7p 6p 5p 4p 3p 2p 1p
9m 8m 7m 6m 5m 4m 3m 2m 1m in row_A, touch_1, touch_2; touch_gap = the same without 3p
(box 6) and 6m (box 12).
"""
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, ".")
from common.config import DEFAULT_PATH, Config  # noqa: E402
from mahjong.tiles import parse_tiles, tile_name  # noqa: E402
from robot.positions import SessionLayoutPositions  # noqa: E402
from vision import face_geometry as fg  # noqa: E402
from vision.hand_row import HandRowReader, hand_tile_reader  # noqa: E402

LAB = "data/lab_1207"
OUT = "data/results/lab_1207"
SESSION = os.path.join(LAB, "session_layout_195313.json")
ROW = parse_tiles("87654321p") + parse_tiles("987654321m")
ROW_LENGTH_MM = 420.0
N = 17


def name(t):
    return "-" if t is None else tile_name(t)


def fit_map(s, u):
    """u = (a s + b) / (c s + 1), least squares; returns a function."""
    s, u = np.asarray(s, float), np.asarray(u, float)
    A = np.stack([s, np.ones_like(s), -s * u], axis=1)
    (a, b, c), *_ = np.linalg.lstsq(A, u, rcond=None)
    return lambda x: (a * np.asarray(x, float) + b) / (c * np.asarray(x, float) + 1.0)


def measured_seams(img, geo, pred_bounds, search_px=14):
    """Dark seam columns between touching faces near each predicted boundary (touch image)."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(float)
    out = []
    for xb in pred_bounds:
        t = geo.top[0] + geo.top[1] * xb
        b = geo.bottom[0] + geo.bottom[1] * xb
        h = b - t
        y0, y1 = int(t + 0.15 * h), int(b - 0.15 * h)
        x0, x1 = int(xb - search_px), int(xb + search_px) + 1
        prof = np.median(g[y0:y1, x0:x1], axis=0)       # median: prints do not count
        prof = np.convolve(prof, np.ones(3) / 3, mode="same")
        i = int(np.argmin(prof[1:-1])) + 1
        depth = float(np.median(prof) - prof[i])
        out.append((x0 + i, round(depth, 1)))
    return out


def rotate_every_second(img, geo):
    out = img.copy()
    for k in range(1, N, 2):
        q = np.asarray(geo.quad(k))
        x0, x1 = int(round(q[:, 0].min())), int(round(q[:, 0].max()))
        y0, y1 = int(round(q[:, 1].min())) - 2, int(round(q[:, 1].max())) + 2
        out[y0:y1, x0:x1] = cv2.rotate(img[y0:y1, x0:x1], cv2.ROTATE_180)
    return out


def run(reader, img, truth):
    t0 = time.perf_counter()
    r = reader.read(img, list(range(1, N + 1)))
    dt = time.perf_counter() - t0
    rows, fails = [], []
    for k in range(1, N + 1):
        exp = truth[k - 1]
        occ = r.occupancy["positions"][k - 1] if r.occupancy.get("positions") else {}
        stand = k in r.standing
        rd = r.reads.get(k)
        row = dict(pos=k, truth=name(exp), standing=stand, cover=occ.get("cover"),
                   b=occ.get("b"), run_px=occ.get("run_px"), offset_mm=r.offsets.get(k))
        if rd is not None:
            row.update(read=tile_name(rd.label), score=round(rd.score, 3),
                       margin=round(rd.margin, 3), runner_up=tile_name(rd.runner_up),
                       accepted=rd.accepted)
        rows.append(row)
        if exp is None and stand:
            fails.append("box %d: empty but read as standing" % k)
        elif exp is not None and not stand:
            fails.append("box %d: %s standing but not seen" % (k, name(exp)))
        elif exp is not None and rd is not None:
            if rd.label != exp:
                fails.append("box %d: %s read as %s (margin %.3f, accepted %s)"
                             % (k, name(exp), tile_name(rd.label), rd.margin, rd.accepted))
            elif not rd.accepted:
                fails.append("box %d: %s right but margin %.3f < min_margin (not accepted)"
                             % (k, name(exp), rd.margin))
    return rows, fails, dt, r.occupancy.get("reference")


def main():
    cfg = Config.load(DEFAULT_PATH)
    with open(SESSION, encoding="utf-8") as fp:
        session = json.load(fp)
    cam = session["webcam"]
    pts_a = SessionLayoutPositions(data=session).xy()
    spacing_a = [float(np.hypot(a[0] - b[0], a[1] - b[1])) for a, b in zip(pts_a, pts_a[1:])]
    pitch_a = sum(spacing_a) / len(spacing_a)
    tmpl = hand_tile_reader(cfg)
    geo_a = fg.FaceGeometry.from_dict(cam["face_geometry"])
    reader_a = HandRowReader(cfg, cam["points_px"], cam["size_px"], spacing_a, tmpl, geo_a)

    # predicted touching points from the row_A clicks
    clicks = np.asarray(cam["points_px"], float)
    s_a = np.arange(N) * pitch_a
    u_of_s = fit_map(s_a, clicks[:, 0])
    bv, av = np.polyfit(clicks[:, 0], clicks[:, 1], 1)
    P = ROW_LENGTH_MM / N
    s_t = 8 * pitch_a + (np.arange(N) - 8) * P
    u_t = u_of_s(s_t)
    pts_t = [[float(u), float(av + bv * u)] for u in u_t]
    click_fit_res = np.abs(u_of_s(s_a) - clicks[:, 0])

    imgs = {n: cv2.imread(os.path.join(LAB, "webcam", n + ".png"))
            for n in ("row_A", "row_A_2", "touch_1", "touch_2", "touch_gap")}
    as_is = "ok"
    try:
        fg.build([imgs["touch_1"], imgs["touch_2"]], pts_t, cfg.get("tiles.width_mm", float), P)
    except fg.GeometryError as exc:
        as_is = "GeometryError: %s" % exc
    # analysis-only patch (vision/ unchanged): measure_edges searches the top / bottom edge
    # in windows scaled by the pitch in px, tuned for the 35.8 mm pitch; for the touching
    # pitch the face top lies outside [v - 0.65 p, v - 0.35 p]. Scale p back to the spaced
    # pitch (= the same windows relative to the face size).
    # (12/08: vision/face_geometry.py now scales the windows by the face width
    # itself, EDGE_SCALE; then no patch is needed and the "as it is" line above says ok.)
    orig = fg.measure_edges
    if not hasattr(fg, "EDGE_SCALE"):
        fg.measure_edges = lambda img, c, p: orig(img, c, np.asarray(p) * pitch_a / P)
    try:
        geo_t = fg.build([imgs["touch_1"], imgs["touch_2"]], pts_t,
                         cfg.get("tiles.width_mm", float), P)
    finally:
        fg.measure_edges = orig
    reader_t = HandRowReader(cfg, pts_t, cam["size_px"], [P] * (N - 1), tmpl, geo_t)

    # seams: predicted boundaries (half way between predicted centres, plus the two ends)
    cen = np.asarray(geo_t.centres)[:, 0]
    bounds = list((cen[:-1] + cen[1:]) / 2)
    seams = measured_seams(imgs["touch_1"], geo_t, bounds)
    px_per_mm = float(np.median(np.diff(cen))) / P
    seam_err_px = [m - p for (m, _), p in zip(seams, bounds)]

    gap_truth = list(ROW)
    gap_truth[5] = None
    gap_truth[11] = None
    rot = rotate_every_second(imgs["touch_1"], geo_t)
    cv2.imwrite(os.path.join(OUT, "touch_1_rot_synthetic_row.jpg"), rot[740:1010, 300:1700],
                [cv2.IMWRITE_JPEG_QUALITY, 85])
    tests = [("row_A", reader_a, imgs["row_A"], ROW), ("row_A_2", reader_a, imgs["row_A_2"], ROW),
             ("touch_1", reader_t, imgs["touch_1"], ROW), ("touch_2", reader_t, imgs["touch_2"], ROW),
             ("touch_gap", reader_t, imgs["touch_gap"], gap_truth),
             ("touch_1_rot_synthetic (2,4,..,16 turned 180)", reader_t, rot, ROW)]

    L = ["12/08: runtime webcam reader on the 12/07 touching row",
         "config: face_margin %.2f, read_border_px %d, min_margin %.2f, templates %s"
         % (cfg.get("vision.hand_camera.face_margin"), cfg.get("vision.hand_camera.read_border_px"),
            cfg.get("vision.hand_camera.min_margin"), cfg.get("vision.hand_camera.templates_dir")),
         "spaced row pitch %.2f mm (method B); touching pitch P = %.1f / 17 = %.3f mm"
         % (pitch_a, ROW_LENGTH_MM, P),
         "row_A click fit u(s): residual max %.1f px, mean %.1f px (click noise)"
         % (click_fit_res.max(), click_fit_res.mean()),
         "face_geometry.build as it is, touching points: %s" % as_is,
         "with the edge windows scaled by %.3f (analysis patch only):" % (pitch_a / P),
         "touching face geometry: width %.1f -> %.1f px, height %.1f -> %.1f px, top used %s, "
         "bottom used %s" % (geo_t.widths[0], geo_t.widths[-1], geo_t.height(0), geo_t.height(16),
                             geo_t.info["top_used"], geo_t.info["bottom_used"]),
         "seams in touch_1, automatic darkest column within +-14 px of the predicted seam "
         "(UNRELIABLE: it takes dark prints near the face edge, seams 1-4 and 7 are off by "
         "-11..-13 px; the overlay touch_gap_quads.jpg was checked by eye instead: the predicted "
         "face boxes sit on the visible seams along the whole row): predicted - measured, px: %s"
         % [round(-e, 1) for e in seam_err_px],
         "  = mm (%.2f px/mm): max |%.2f| mm, mean %.2f mm; seam depth (grey levels): %s"
         % (px_per_mm, max(abs(e) for e in seam_err_px) / px_per_mm,
            float(np.mean(seam_err_px)) / px_per_mm, [d for _, d in seams]),
         ""]
    result = dict(pitch_touch_mm=P, points_touch=pts_t, seams=seams, seam_err_px=seam_err_px,
                  px_per_mm=px_per_mm, geometry_touch=geo_t.as_dict(), images={})
    for label, rdr, img, truth in tests:
        rows, fails, dt, ref = run(rdr, img, truth)
        n_exp = sum(t is not None for t in truth)
        right = sum(1 for r in rows if r.get("read") and r["truth"] == r["read"] and r["accepted"])
        L.append("%s: %.2f s, reference %s" % (label, dt, ref))
        L.append("  right and accepted %d / %d; occupancy errors %d; failures: %s"
                 % (right, n_exp, sum("standing" in f or "not seen" in f for f in fails),
                    fails or "none"))
        for r in rows:
            L.append("   %2d %-3s stand=%-5s cover=%-5s run=%-4s off=%-6s read=%-3s score=%-5s "
                     "margin=%-5s 2nd=%s"
                     % (r["pos"], r["truth"], r["standing"], r["cover"], r["run_px"],
                        r["offset_mm"], r.get("read", ""), r.get("score", ""),
                        r.get("margin", ""), r.get("runner_up", "")))
        result["images"][label] = dict(rows=rows, failures=fails, seconds=dt, reference=ref)
    vis = imgs["touch_gap"].copy()
    for k in range(N):
        q = np.round(np.asarray(geo_t.quad(k))).astype(np.int32)
        cv2.polylines(vis, [q], True, (0, 0, 255), 2)
    for x, _ in seams:
        cv2.line(vis, (x, 780), (x, 800), (255, 0, 0), 2)
    cv2.imwrite(os.path.join(OUT, "touch_gap_quads.jpg"), vis[740:1010, 300:1700],
                [cv2.IMWRITE_JPEG_QUALITY, 85])
    with open(os.path.join(OUT, "touch_webcam_1207.txt"), "w", encoding="utf-8") as fp:
        fp.write("\n".join(L) + "\n")
    with open(os.path.join(OUT, "touch_webcam_1207.json"), "w", encoding="utf-8") as fp:
        json.dump(result, fp, indent=1, ensure_ascii=False, default=float)
    print("\n".join(L))


if __name__ == "__main__":
    main()
