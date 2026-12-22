"""Find the 17 front faces of a touching hand row in a webcam image (12/08).

Bare black cloth (main mode) or the white guide paper (backup). No click.

Bare cloth, since 12/11 (`row_candidates`; on the 12/10 images the old search found 0 of 14 and
accepted 7 wrong ones: its brightness threshold came from the ceiling lamp, so the band ends
were unknown, and a comb one tile to the right also fits 16 lines):
  a. the faces' bottom edge = a long straight line with something pale above and darker below;
  b. along that line the face level F and the cloth level C are measured on the row itself;
     a column belongs to the row when the lower half of the face strip is brighter than the
     middle of F and C. That gives both ends of the row (+-3 px on the 12/10 images);
  c. the comb of 3. may move the ends only `END_SLACK` of a tile, so it cannot slip by one;
  d. the fit residual must be <= `ROW_MAX_RESID_PX` (a row of 16 does not fit 17 equal faces);
  e. the strip just outside both ends must be dark there, all 17 slots must be bright.

Other candidates (guide paper):
  1. faces = bright, low-saturation pixels (ivory) relative to the image; a horizontal
     closing joins the faces across their symbols and seams; the face band = the component
     that is long and thin (width >= 8 x height, width >= 25 % of the image). On the paper the
     faces merge with the paper below them: the band is then cut at the face height found
     above the paper (the top edge + the face height from the band width / 17 x 1.32).
  2. the band's left and right ends u_L, u_R and its middle line v(u);
  3. seams: dark minima of the grey profile along the middle line (touching faces show a dark
     line where their rounded edges meet); boundaries j = 0..17 follow the image of 18
     equally spaced points, u(j) = (a j + b) / (c j + 1) (pinhole), fitted to the ends and
     the seams found near their predicted place, refitted twice;
  4. accepted only if >= `min_seams` of the 16 seams are found within `tol_frac` of the
     pitch and the fit residual is <= `max_resid_px`. Else FindError: the teammate clicks
     (tools/session_setup.py columns --click), the old way.

Position 1 = the left end in the webcam image (tile 1, far from the base, is on the left of a
person facing the tile faces; 12/07 clicks: position 1 at u 125).
Image files only; nothing moves.
"""
from __future__ import annotations

from typing import List, Tuple

import cv2
import numpy as np

N = 17
FACE_RATIO = 32.76 / 24.73                 # face height / width
ROW_MAX_RESID_PX = 2.0                     # bare cloth: 12/10 rows of 17 <= 0.9, of 16 >= 3.6
END_SLACK = 0.3                            # tile widths the comb may move the measured ends


class FindError(Exception):
    """The 17 faces were not found automatically (click them instead)."""


def _fit_proj(j: np.ndarray, u: np.ndarray) -> Tuple[float, float, float]:
    A = np.stack([j, np.ones_like(j), -j * u], axis=1)
    (a, b, c), *_ = np.linalg.lstsq(A, u, rcond=None)
    return float(a), float(b), float(c)


def _proj(abc, j):
    a, b, c = abc
    return (a * j + b) / (c * j + 1.0)


def face_band(img: np.ndarray, min_width_frac: float = 0.25):
    """(mask of the face band, x0, x1, top(u), bottom(u)) of the row of faces."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    s, v = hsv[..., 1].astype(np.float32), hsv[..., 2].astype(np.float32)
    h, w = v.shape
    v_ref = float(np.percentile(v, 99))
    ivory = (s < 70) & (v > 0.62 * v_ref)
    k = max(9, w // 120)
    m = cv2.morphologyEx(ivory.astype(np.uint8), cv2.MORPH_CLOSE,
                         cv2.getStructuringElement(cv2.MORPH_RECT, (k, 5)))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 9)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    best = None
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if bw < min_width_frac * w or bw < 8 * min(bh, bw):
            # a band merged with paper can be taller: allow it, the height is cut below
            if not (bw >= min_width_frac * w and area > 0.2 * bw * bh):
                continue
        score = bw * min(1.0, area / float(bw * bh))
        if best is None or score > best[0]:
            best = (score, i)
    if best is None:
        raise FindError("no long row of tile faces found in the webcam image")
    comp = lab == best[1]
    xs = np.flatnonzero(comp.any(axis=0))
    tops = np.full(w, np.nan)
    bots = np.full(w, np.nan)
    for x in range(int(xs.min()), int(xs.max()) + 1):
        ys = np.flatnonzero(comp[:, x])
        if ys.size:
            tops[x], bots[x] = ys.min(), ys.max()
    # the faces are the tall part of the band (paper beside the row is a thin strip; a tall
    # thing behind the row that touches the band is taller than the faces)
    hh = bots - tops
    ok = np.isfinite(hh)
    lo_h, hi_h = np.percentile(hh[ok], 20), np.percentile(hh[ok], 90)
    tall = ok & (hh > 0.5 * (lo_h + hi_h)) if hi_h > 1.3 * lo_h else ok
    med = np.median(hh[tall]) if tall.any() else 0.0
    tall &= hh < 1.35 * med
    x0, x1 = _longest_run(tall, gap=12)
    if x1 - x0 < min_width_frac * w:
        raise FindError("the row of faces is only %d px wide" % (x1 - x0))
    return comp, x0, x1, tops, bots


def _longest_run(mask: np.ndarray, gap: int) -> Tuple[int, int]:
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        raise FindError("no row of tile faces found")
    best, start, prev = (idx[0], idx[0]), idx[0], idx[0]
    for i in idx[1:]:
        if i - prev > gap:
            start = i
        prev = i
        if prev - start > best[1] - best[0]:
            best = (start, prev)
    return int(best[0]), int(best[1])


def _edge_points(img: np.ndarray):
    """(gray, u, v) of every "pale above, darker below" edge point, every 2nd column."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (3, 3), 0).astype(np.float32)
    h, w = g.shape
    L = max(10, h // 50)
    zero = np.zeros((1, w), np.float32)
    cg = np.vstack([zero, np.cumsum(g, axis=0)])
    cp = np.vstack([zero, np.cumsum((hsv[..., 1] < 110).astype(np.float32), axis=0)])
    y = np.arange(L + 2, h - L - 2)
    above, below = (cg[y - 1] - cg[y - 1 - L]) / L, (cg[y + 1 + L] - cg[y + 1]) / L
    pale = (cp[y - 1] - cp[y - 1 - L]) / L
    sc = np.where((above > 1.5 * below + 15) & (pale > 0.5), above - below, 0.0)
    us, vs = [], []
    for u in range(2, w - 2, 2):
        c = sc[:, u]
        pk = np.flatnonzero((c[1:-1] >= c[:-2]) & (c[1:-1] > c[2:]) & (c[1:-1] > 25)) + 1
        pk = pk[np.argsort(-c[pk])[:5]]
        us += [float(u)] * len(pk)
        vs += [float(v) for v in y[pk]]
    return g, np.array(us), np.array(vs)


def _edge_lines(us, vs, w: int, h: int, n: int = 5, min_width_frac: float = 0.25):
    """Up to `n` long straight lines v = a + b u through the edge points:
    (number of points, a, b, u at 2 %, u at 98 %), most points first."""
    out, used = [], np.zeros(len(us), bool)
    for _ in range(2 * n):
        best = None
        for b in np.arange(-0.08, 0.0801, 0.0025):
            hist, e = np.histogram((vs - b * us)[~used], bins=np.arange(-100, h + 100, 3))
            k = int(np.argmax(hist))
            if best is None or hist[k] > best[0]:
                best = (int(hist[k]), float(b), float(e[k] + 1.5))
        if best[0] < 0.25 * min_width_frac * w:
            break
        on = (~used) & (np.abs(vs - best[2] - best[1] * us) < 4)
        b, a = np.polyfit(us[on], vs[on], 1)
        on = (~used) & (np.abs(vs - a - b * us) < 4)
        used |= np.abs(vs - a - b * us) < 6
        if on.sum() < 20:
            continue
        out.append((int(on.sum()), float(a), float(b), float(np.percentile(us[on], 2)),
                    float(np.percentile(us[on], 98))))
        if len(out) >= n:
            break
    return sorted(out, key=lambda t: -t[0])


def _row_levels(g, a, b, fh):
    """Per column: brightness of the lower half of the face strip above the line, and the
    median below the line (NaN where the strip leaves the image)."""
    h, w = g.shape
    face, under = np.full(w, np.nan), np.full(w, np.nan)
    for x in range(w):
        v = a + b * x
        y0, y1, y2, y3 = int(v - 0.5 * fh), int(v - 0.08 * fh), int(v + 6), int(v + 0.4 * fh)
        if y0 < 0 or y3 >= h or y1 - y0 < 4 or y3 - y2 < 2:
            continue
        face[x] = np.percentile(g[y0:y1, x], 92)
        # the upper part too: a flat tile of the meld area is only 0.6 face heights tall
        u0, u1 = int(v - 0.92 * fh), int(v - 0.68 * fh)
        if u0 >= 0 and u1 - u0 >= 4:
            face[x] = min(face[x], np.percentile(g[u0:u1, x], 92))
        under[x] = np.median(g[y2:y3, x])
    return face, under


def _face_height(g, a, b, xa, xb, fh, thr) -> float:
    """Median height [px] of the bright run above the bottom edge (a standing face; more
    than half of the run stands, so flat tiles at its end do not change it)."""
    hs = []
    for x in range(max(0, xa), xb, 3):
        v = int(a + b * x) - 3
        top = max(0, int(v - 1.15 * fh))
        col = (g[top:v, x] > thr)[::-1]
        if col.size < 10:
            continue
        col = np.convolve(col, np.ones(17), mode="same") > 0      # symbols are gaps < 17 px
        run = int(np.argmin(col)) if not col.all() else col.size
        hs.append(run - 8)
    return max(float(np.median(hs)), 0.4 * fh) if hs else fh


def row_candidates(img: np.ndarray, min_width_frac: float = 0.25, n: int = N):
    """Rows of faces standing on a darker cloth: [(x0, x1, a, b, F, C)], best first; bottom
    edge v = a + b u, face level F, cloth level C."""
    g, us, vs = _edge_points(img)
    h, w = g.shape
    out = []
    if len(us) < 20:
        return out
    for _, a, b, xa, xb in _edge_lines(us, vs, w, h, min_width_frac=min_width_frac):
        ok, f_lv = True, None
        for _ in range(2):
            fh = (xb - xa) / n * FACE_RATIO
            if f_lv is not None:                 # flat tiles may make the run too long
                fh = min(fh, _face_height(g, a, b, int(xa), int(xb), fh,
                                          0.5 * (f_lv + c_lv)))
            face, under = _row_levels(g, a, b, fh)
            run = slice(max(0, int(xa)), int(xb) + 1)
            if np.isfinite(face[run]).sum() < 0.5 * (xb - xa):
                ok = False
                break
            f_lv, c_lv = float(np.nanmedian(face[run])), float(np.nanmedian(under[run]))
            on = np.nan_to_num(face, nan=-1.0) > 0.5 * (f_lv + c_lv)
            # symbols may darken a whole column strip: gaps up to a third of a tile
            try:
                xa, xb = _longest_run(on, gap=max(6, int(0.33 * (xb - xa) / n)))
            except FindError:
                ok = False
                break
            if xb - xa < min_width_frac * w:
                ok = False
                break
        # standing faces on cloth: clearly brighter than what is below the line
        if ok and f_lv > 1.6 * c_lv and 0 < xa and xb < w - 1:
            out.append((int(xa), int(xb), a, b, f_lv, c_lv))
    return out


def find_faces(img: np.ndarray, min_seams: int = 13, tol_frac: float = 0.25,
               max_resid_px: float = 4.0, n: int = N) -> Tuple[List[List[float]], dict]:
    """17 face centres (u, v) px, position 1 left, and a report. FindError if not sure.
    Candidates: rows on the bare cloth (ends measured), then the ivory band (guide paper).
    The first candidate whose seams fit and that passes the checks is used.
    n = 16 (12/16: the normal start, box 17 empty): 16 faces are found and the 17th point is
    put where the next face would stand (same perspective fit)."""
    min_seams -= N - n
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float64)
    cands, errors, band_err = [], [], ""
    for x0, x1, a, b, f_lv, c_lv in row_candidates(img, n=n):
        fh0 = (x1 - x0) / n * FACE_RATIO
        cands.append(("row", (x0, x1, a - fh0, b, a, b, False), (f_lv, c_lv)))
    try:
        comp, x0, x1, tops, bots = face_band(img)
        cands.append(("band", _band_lines(x0, x1, tops, bots, n), None))
    except FindError as e:
        band_err = str(e)
    for kind, (x0, x1, at, bt, ab, bb, merged), levels in cands:
        try:
            pts, rep = _fit_comb(img, g, x0, x1, at, bt, ab, bb, merged, min_seams,
                                 min(max_resid_px, ROW_MAX_RESID_PX) if levels else max_resid_px,
                                 measured=levels, n=n)
        except FindError as e:
            errors.append("%s %d..%d: %s" % (kind, x0, x1, str(e).split(" (")[0]))
            continue
        rep["found_by"] = kind
        rep["tried"] = errors
        return pts, rep
    raise FindError("the %d faces were not found automatically: click them instead. Tried: %s"
                    % (n, "; ".join(errors + ([band_err] if band_err else [])) or "nothing"))


def _band_lines(x0, x1, tops, bots, n=N):
    us = np.arange(x0, x1 + 1)
    t_ok = np.isfinite(tops[us])
    bt, at = np.polyfit(us[t_ok], tops[us][t_ok], 1)
    res_t = np.abs(tops[us][t_ok] - (at + bt * us[t_ok]))
    keep = res_t <= max(3.0, 2.5 * np.median(res_t))
    bt, at = np.polyfit(us[t_ok][keep], tops[us][t_ok][keep], 1)
    face_h = (x1 - x0) / n * 32.76 / 24.73                     # upright face height (px)
    b_meas = bots[us]
    ok_b = np.isfinite(b_meas) & (b_meas - (at + bt * us) < 1.25 * face_h)
    if ok_b.sum() > 0.5 * len(us):
        bb, ab = np.polyfit(us[ok_b], b_meas[ok_b], 1)
        return x0, x1, at, bt, ab, bb, False
    return x0, x1, at, bt, at + face_h, bt, True               # band merged with paper


def _fit_comb(img, g, x0, x1, at, bt, ab, bb, merged, min_seams, max_resid_px, measured=None,
              n=N):
    """`measured` = (face level, cloth level) when x0, x1 are the measured ends of the row."""
    h, w = g.shape
    width = x1 - x0
    mid = lambda u: 0.5 * ((at + bt * u) + (ab + bb * u))     # noqa: E731
    fh = lambda u: (ab + bb * u) - (at + bt * u)               # noqa: E731
    p0 = width / n
    # over the band +- 2 tiles (the band ends may be cut by things behind the row)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    v_ref = float(np.percentile(hsv[..., 2], 99))
    ivory = (hsv[..., 1] < 70) & (hsv[..., 2] > 0.62 * v_ref)
    ua = np.arange(max(0, int(x0 - 2 * p0)), min(w, int(x1 + 2 * p0)))
    # seam score per column: a narrow dark vertical line through the whole face height
    # (touching faces meet with rounded edges). Per row the valley depth
    # min(g(u - 3), g(u + 3)) - g(u); per column its 60th percentile over the face rows, so a
    # symbol (dark over part of the height only) scores low. 12/07 webcam: seams 8..34,
    # symbols and plain face < 6.
    gb = cv2.GaussianBlur(g, (3, 3), 0)
    sc = np.zeros(len(ua))
    ivf = np.zeros(len(ua))
    for i, u in enumerate(ua):
        y0, y1 = int(mid(u) - 0.25 * fh(u)), int(mid(u) + 0.25 * fh(u)) + 1
        y0, y1 = max(0, y0), min(h, y1)
        if u < 3 or u > w - 4 or y1 - y0 < 5:
            continue
        col = gb[y0:y1, u]
        val = np.minimum(gb[y0:y1, u - 3], gb[y0:y1, u + 3]) - col
        sc[i] = np.percentile(val, 60)
        ivf[i] = ivory[y0:y1, u].mean()
    # comb: the 18 boundaries u(j) = (a j + b) / (c j + 1) of 17 equal faces under a pinhole
    # camera; search both ends (band ends +- 1 tile) and c; score = sum of the seam score at
    # the 16 inner boundaries (+-2 px). Symbols repeat on every face but never sit at all 16
    # boundaries at once, the seams do.
    scd = np.maximum.reduce([np.roll(sc, k) for k in range(-2, 3)])
    uidx = lambda u: np.clip(np.round(u).astype(int) - ua[0], 0, len(ua) - 1)   # noqa: E731
    jj = np.arange(n + 1, dtype=np.float64)
    if measured is None:
        r0 = np.arange(-2.2 * p0, 1.1 * p0 + 1, 2.0)      # ends: band end +1 / -2 tiles
    else:
        r0 = np.arange(-END_SLACK * p0, END_SLACK * p0 + 1, 2.0)
    best = None
    for c in np.arange(-0.004, 0.0041, 0.0005):
        U0 = (x0 + r0)[:, None]
        U17 = (x1 - r0)[None, :]
        A = (U17 * (n * c + 1.0) - U0) / n                    # a from u(17) = u17
        inner = jj[1:n]
        U = (A[..., None] * inner + U0[..., None]) / (c * inner + 1.0)
        S = scd[uidx(U)].sum(axis=-1)
        k = np.unravel_index(int(np.argmax(S)), S.shape)
        if best is None or S[k] > best[0]:
            best = (float(S[k]), float(U0[k[0], 0]), float(U17[0, k[1]]), float(c))
    _, u0, u17, c = best
    a_ = (u17 * (n * c + 1.0) - u0) / n
    abc = (a_, u0, c)
    pred = _proj(abc, jj)
    # refine each inner boundary to its seam peak (+-0.15 pitch); count the clear ones
    thr = max(5.0, 0.2 * float(np.percentile(sc, 99)))
    found = {}
    for j in range(1, n):
        pj = (pred[j + 1] - pred[j - 1]) / 2.0
        lo, hi = uidx(pred[j] - 0.15 * pj), uidx(pred[j] + 0.15 * pj) + 1
        if hi - lo < 3:
            continue
        i = lo + int(np.argmax(sc[lo:hi]))
        if sc[i] >= thr:
            found[j] = float(ua[i])
    n_seams = len(found)
    if n_seams >= 4:
        jm = np.array([0.0, float(n)] + [float(j) for j in found])
        um = np.array([pred[0], pred[n]] + list(found.values()))
        abc = _fit_proj(jm, um)
    pred = _proj(abc, jj)
    resid = [abs(found[j] - pred[j]) for j in found]

    # every slot must look like a face: its grey level (middle 60 %, face rows) not far
    # below the median slot (an empty slot shows the black cloth or whatever is behind)
    def slot_grey(lo_u, hi_u):
        lo_i, hi_i = uidx(lo_u), uidx(hi_u) + 1
        return float(np.percentile(grey_col[lo_i:hi_i], 50)) if hi_i > lo_i else 0.0
    def column(u, lo=-0.4, hi=0.4):
        y0, y1 = max(0, int(mid(u) + lo * fh(u))), min(h, int(mid(u) + hi * fh(u)) + 1)
        return float(np.percentile(g[y0:y1, u], 85)) if y1 > y0 else 0.0
    grey_col = np.array([column(u) for u in ua])            # the ivory around the symbols
    face_g = [slot_grey(pred[k] + 0.2 * (pred[k + 1] - pred[k]),
                        pred[k + 1] - 0.2 * (pred[k + 1] - pred[k])) for k in range(n)]
    med_g = float(np.median(face_g))
    face_ok = [x / max(med_g, 1.0) for x in face_g]
    pw = (pred[n] - pred[0]) / n
    outside = [slot_grey(pred[0] - 0.8 * pw, pred[0] - 0.2 * pw) / max(med_g, 1.0),
               slot_grey(pred[n] + 0.2 * pw, pred[n] + 0.8 * pw) / max(med_g, 1.0)]
    if measured is not None:                                # lower half only: cloth, not room
        grey_col = np.array([column(u, 0.0, 0.42) for u in ua])
        grey_col = np.minimum(grey_col, [column(u, -0.42, -0.18) for u in ua])
        outside = [slot_grey(pred[0] - 0.6 * pw, pred[0] - 0.2 * pw) / max(med_g, 1.0),
                   slot_grey(pred[n] + 0.2 * pw, pred[n] + 0.6 * pw) / max(med_g, 1.0)]
    rep = dict(band=[int(x0), int(x1)], merged_with_paper=merged, seams_found=n_seams,
               seam_threshold=round(thr, 1),
               resid_px=round(float(np.sqrt(np.mean(np.square(resid)))) if resid else 99.0, 2),
               ends_px=[round(pred[0], 1), round(pred[n], 1)], perspective_c=round(abc[2], 5),
               face_grey_min_rel=round(min(face_ok), 2), outside_grey_rel=[round(x, 2) for x in outside],
               top_line=[round(at, 2), round(bt, 5)], bottom_line=[round(ab, 2), round(bb, 5)])
    if n_seams < min_seams:
        raise FindError("only %d of 16 seams between the faces found (need %d): click the 17 "
                        "faces instead (%s)" % (n_seams, min_seams, rep))
    if rep["resid_px"] > max_resid_px:
        raise FindError("the seams are not evenly spaced (rms %.1f px > %.1f): click instead"
                        % (rep["resid_px"], max_resid_px))
    if min(face_ok) < 0.6:
        raise FindError("slot %d of the 17 is not a tile face (gap?): click instead (%s, %s)"
                        % (int(np.argmin(face_ok)) + 1, rep, [round(x, 2) for x in face_ok]))
    if max(abs(pred[0] - x0), abs(pred[n] - x1)) > 0.5 * p0 and measured is not None:
        raise FindError("the 17 faces do not end where the row ends (%s): click instead"
                        % rep["ends_px"])
    # paper backup: things behind the paper are bright too, only the cloth mode is checked
    if measured is not None and max(outside) > 0.75:
        raise FindError("something like a tile stands beside the row (%s): more than 17 tiles?"
                        % rep["outside_grey_rel"])
    cen = _proj(abc, np.arange(N) + 0.5)                     # always the 17 boxes
    if n < N and _proj(abc, float(N)) > w - 1:
        raise FindError("box 17 is outside the webcam image: move the row to the left in the "
                        "webcam view")
    pts = [[round(float(u), 1), round(float(mid(u)), 1)] for u in cen]
    return pts, rep
