#!/usr/bin/env python3
"""Live webcam viewer for the teammates (12/09 17:40): terminal 6, read-only.

    python3 tools/live_view.py                     # lab PC, terminal 6, after usb_cam (terminal 2)
    python3 tools/live_view.py --dry-run --image data/lab_1207/webcam/touch_1.png \\
        --question "Box 15: 3m or 2m?" --box 15    # laptop test, fake question
    ... --dry-run ... --save out.png --frames 1     # no window: write one frame and stop
    ... --dry-run --image IMG --state STATE.json    # dry run with a real state file

Shows the live webcam image (topic vision.hand_camera.ros_topic, the same best-effort
sensor QoS and image conversion as the main program, vision/hand_camera.py) scaled into
ui.live_view_max_px. It reads data/lab_MMDD/<ui.state_file>, written by the program in
terminal 3 (app/attention.py), ui.live_view_hz times a second. The 17 numbered boxes are
the reader's CURRENT face quads from the state file (after any in-game re-find); only
without them the points of today's session file (config/session_layout.json), with the
note "boxes from session file". While that program waits for an answer (12/09
18:46): a flashing red frame, a big banner, the asked box outlined in red from its own
quad, and the exact crop the reader matched (saved next to the state file, path in the
state) ui.live_view_zoom times larger in a corner (fallback: a cut of the live image);
the window tries to come to the front (cv2.WND_PROP_TOPMOST, ignored where not available).

Answers are typed in terminal 3, never here. This viewer changes nothing, plays no sound
(only the main program does), and runs in its own process, so it cannot slow the main
program. No webcam image or no state file: it says so on the image and keeps trying.
q or Esc in the window closes only the viewer. OpenCV fonts cannot draw Chinese, so the
banner shows the English part of the question and a short label; the full question is in
terminal 3.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from common import session_layout as sl  # noqa: E402
from common.config import DEFAULT_PATH, Config, ConfigError  # noqa: E402

KEYS = ["vision.hand_camera.ros_topic", "ui.state_file", "ui.live_view_hz",
        "ui.live_view_zoom", "ui.live_view_max_px"]
WINDOW = "MahjongMate live_view"
RED, GREEN, WHITE, BLACK = (0, 0, 255), (0, 200, 0), (255, 255, 255), (0, 0, 0)
LABELS = {
    "tile": "WHICH TILE IS IN BOX %s?",
    "box_empty": "IS BOX %s EMPTY?",
    "moving": "IMAGES DIFFER: CLEAR THE ROW (BOX %s)",
    "neighbour_moved": "STAND BOX %s STRAIGHT AGAIN",
    "push_together": "PUSH THE TILES TOGETHER",
    "accuracy_jog": "ACCURACY TEST: TILE %s",
    "accuracy_ruler": "ACCURACY TEST: TILE %s (RULER)",
    "observation": "WHAT DID YOU SEE? (BOX %s)",
    "stop": "PROGRAM STOPPED: READ TERMINAL 3",
    "question": "QUESTION: READ TERMINAL 3",
}


# ---- reading (never writing) --------------------------------------------------------------
def read_state(path: str):
    """The state dict, or None when the file is missing / unreadable (keep trying)."""
    try:
        with open(path, encoding="utf-8") as fp:
            data = json.load(fp)
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


class SessionPoints:
    """webcam.points_px of today's session file; re-read when the file changes."""

    def __init__(self, path: str):
        self.path, self.mtime, self.pts, self.note = path, None, None, ""

    def get(self):
        try:
            m = os.path.getmtime(self.path)
        except OSError:
            self.pts, self.note = None, "no webcam points yet (no session file)"
            return self.pts
        if m != self.mtime:
            self.mtime = m
            try:
                data = sl.load(self.path, require_today=False)
                cam = data.get("webcam") or {}
                self.pts, self.note = cam.get("points_px"), ""
                if data["date"] != sl.today():        # an old row: its boxes would mislead
                    self.pts = None
                    self.note = "no webcam points yet (session file from %s)" % data["date"]
                elif not self.pts:
                    self.note = "no webcam points yet (session file has none)"
            except (sl.SessionError, OSError, ValueError) as exc:
                self.pts, self.note = None, "session file not readable: %s" % exc
        return self.pts


# ---- drawing --------------------------------------------------------------------------
def ascii_part(text: str) -> str:
    out = "".join(c if 32 <= ord(c) < 127 else " " for c in str(text))
    return " ".join(out.split())


def banner_lines(state: dict):
    kind = state.get("kind") or "question"
    boxes = ", ".join(str(b) for b in state.get("boxes") or []) or "-"
    label = LABELS.get(kind, LABELS["question"])
    first = label % boxes if "%s" in label else label
    q = ascii_part(state.get("question", ""))
    lines = [first]
    if q and len(q) >= 6:
        lines += [q[i:i + 70] for i in range(0, min(len(q), 140), 70)]
    lines.append("ANSWER IN TERMINAL 3")
    return lines


def box_rect(pts, k: int):
    """(x0, y0, x1, y1) of box k (1..17) in image pixels, as app.row_camera.draw_webcam."""
    step = (pts[-1][0] - pts[0][0]) / 16.0
    u, v = pts[k - 1]
    return (int(u - step / 2), int(v - 0.65 * step), int(u + step / 2), int(v + 0.65 * step))


def box_quad_from_points(pts, k: int):
    x0, y0, x1, y1 = box_rect(pts, k)
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def fit_scale(w: int, h: int, max_px) -> float:
    return min(float(max_px[0]) / w, float(max_px[1]) / h, 1.0)


def state_faces(state):
    """The reader's 17 current face quads from the state file, or None."""
    f = (state or {}).get("faces")
    if isinstance(f, list) and len(f) == 17 and all(isinstance(q, list) and len(q) == 4
                                                     for q in f):
        return f
    return None


def asked_entries(state) -> dict:
    """{pos: {quad, crop}} of the asked boxes (main program, 12/09 18:46)."""
    out = {}
    for k, e in ((state or {}).get("asked") or {}).items():
        try:
            if isinstance(e, dict) and len(e.get("quad") or []) == 4:
                out[int(k)] = e
        except ValueError:
            pass
    return out


def box_quads(state, pts):
    """({pos: quad}, source): the reader's faces from the state ("program"), the asked boxes
    from their own quads, else the session-file points ("session file"), else nothing."""
    faces = state_faces(state)
    quads, source = {}, None
    if faces is not None:
        quads, source = {k: faces[k - 1] for k in range(1, 18)}, "program"
    elif pts and len(pts) == 17:
        quads, source = {k: box_quad_from_points(pts, k) for k in range(1, 18)}, "session file"
    if state and state.get("waiting"):
        for k, e in asked_entries(state).items():    # the asked box: its own quad
            quads[k] = e["quad"]
            source = source or "program"
    return quads, source


def _quad_px(quad, s):
    return np.round(np.asarray(quad, np.float64) * s).astype(np.int32).reshape(-1, 1, 2)


def render(img, pts, state, t: float, zoom: float, max_px, notes=(), crops=None) -> np.ndarray:
    """One frame of the viewer (pure function: tested offline). Boxes: the reader's current
    face quads from the state file (the asked box from its own quad); only without them the
    session-file points, with the note "boxes from session file". Zoom: the exact crop the
    reader matched (`crops` = {pos: image}, loaded from the state's crop paths), zoom x;
    without it a cut of the live image."""
    notes = list(notes)
    if img is None:
        canvas = np.zeros((int(max_px[1] * 0.6), int(max_px[0] * 0.6), 3), np.uint8)
        s = 1.0
    else:
        h, w = img.shape[:2]
        s = fit_scale(w, h, max_px)
        canvas = cv2.resize(img, (int(round(w * s)), int(round(h * s))),
                            interpolation=cv2.INTER_AREA) if s < 1.0 else img.copy()
    H, W = canvas.shape[:2]
    waiting = bool(state and state.get("waiting"))
    asked = [int(b) for b in (state.get("boxes") or [])] if waiting else []
    entries = asked_entries(state) if waiting else {}
    quads, source = box_quads(state, pts)
    if source == "session file":
        notes.append("boxes from session file")
    if img is not None:
        for k in sorted(quads):
            hit = k in asked
            q = _quad_px(quads[k], s)
            cv2.polylines(canvas, [q], True, RED if hit else GREEN, 4 if hit else 1)
            x0, y0 = int(q[:, 0, 0].min()), int(q[:, 0, 1].min())
            cv2.putText(canvas, str(k), (x0 + 2, y0 - 6), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8 if hit else 0.5, RED if hit else GREEN, 2 if hit else 1)
    y = H - 10
    for n in notes[::-1]:
        cv2.putText(canvas, n, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, BLACK, 4)
        cv2.putText(canvas, n, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 1)
        y -= 26
    if state and state.get("win") and not waiting:
        draw_win(canvas, state["win"])
    if not waiting:
        return canvas
    # the asked tile, zoom x larger, in the corner away from it
    if asked and asked[0] in quads:
        k = asked[0]
        qa = np.asarray(quads[k], np.float64)
        crop = (crops or {}).get(k)
        f = float(zoom)                              # saved crop: its own pixels x zoom
        if crop is None and img is not None:         # fallback: cut of the live image
            ih, iw = img.shape[:2]
            x0, y0 = max(0, int(qa[:, 0].min())), max(0, int(qa[:, 1].min()))
            x1, y1 = min(iw, int(qa[:, 0].max())), min(ih, int(qa[:, 1].max()))
            crop = img[y0:y1, x0:x1] if x1 > x0 and y1 > y0 else None
            f = zoom * s
        if crop is not None and crop.size:
            cw, ch = int(crop.shape[1] * f), int(crop.shape[0] * f)
            cap = min(0.55 * H / max(ch, 1), 0.45 * W / max(cw, 1))
            if cap < 1.0:
                cw, ch = int(cw * cap), int(ch * cap)
            if cw > 0 and ch > 0:
                crop = cv2.resize(crop, (cw, ch), interpolation=cv2.INTER_CUBIC)
                left = float(qa[:, 0].mean()) * s > W / 2.0
                cx = 20 if left else W - cw - 20
                cy = H - ch - 20
                if cx >= 0 and cy >= 0:
                    canvas[cy:cy + ch, cx:cx + cw] = crop
                    cv2.rectangle(canvas, (cx, cy), (cx + cw, cy + ch), RED, 4)
                    cv2.putText(canvas, "BOX %d" % k, (cx + 6, cy + 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.0, RED, 3)
    # banner
    lines = banner_lines(state)
    bh = 18 + 40 * len(lines)
    cv2.rectangle(canvas, (0, 0), (W, bh), (0, 0, 170), -1)
    for i, ln in enumerate(lines):
        scale = 1.1 if i == 0 else 0.8
        cv2.putText(canvas, ln, (16, 44 + 40 * i), cv2.FONT_HERSHEY_SIMPLEX, scale, WHITE,
                    3 if i == 0 else 2)
    if int(t * 2) % 2 == 0:                          # flashing red frame, 1 Hz
        cv2.rectangle(canvas, (0, 0), (W - 1, H - 1), RED, 24)
    return canvas


def draw_win(canvas, win: dict) -> None:
    """The robot's tai as large text (OpenCV fonts cannot draw Chinese)."""
    H, W = canvas.shape[:2]
    lines = [("ROBOT WINS: %s TAI" % win.get("total", "?"), 2.2)]
    lines += [("%s  %s" % (name, tai), 1.1) for name, tai in (win.get("items") or [])[:10]]
    f = min(W / 1400.0, H / 800.0)
    y, box = int(90 * f), int((110 + 48 * len(lines)) * f)
    y0 = max(0, (H - box) // 2)
    cv2.rectangle(canvas, (0, y0), (W, min(H, y0 + box)), (0, 90, 0), -1)
    for text, size in lines:
        cv2.putText(canvas, ascii_part(text), (int(60 * f), y0 + y), cv2.FONT_HERSHEY_SIMPLEX,
                    size * f, WHITE, max(2, int(3 * size * f)))
        y += int((70 if size > 2 else 48) * f)


class CropCache:
    """Crop images named in the state file (paths relative to the state file's folder)."""

    def __init__(self, state_path: str):
        self.folder = os.path.dirname(os.path.abspath(state_path))
        self.cache = {}

    def get(self, state) -> dict:
        out = {}
        for k, e in asked_entries(state).items():
            path = e.get("crop")
            if not path:
                continue
            if not os.path.isabs(path):
                path = os.path.join(self.folder, path)
            if path not in self.cache:
                self.cache[path] = cv2.imread(path)          # None if missing: live cut
            if self.cache[path] is not None:
                out[k] = self.cache[path]
        return out


# ---- sources ------------------------------------------------------------------------------
class RosFrames:
    """Newest webcam frame of the topic (vision.hand_camera.RosNode: same QoS and conversion)."""

    def __init__(self, topic: str):
        from vision.hand_camera import RosNode
        self.ros = RosNode("mahjongmate_live_view")
        self.src = self.ros.source(topic)
        self.topic = topic

    def latest(self, spin_s: float):
        from vision.hand_camera import CameraError, imgmsg_to_bgr
        self.ros.spin(spin_s)
        if self.src.last is None:
            return None, "no webcam image on %s yet: is usb_cam running (terminal 2)? " \
                         "Still trying." % self.topic
        try:
            return imgmsg_to_bgr(self.src.last[1]), None
        except CameraError as exc:
            return None, str(exc)

    def close(self):
        self.ros.close()


class FileFrame:
    def __init__(self, path: str):
        self.img = cv2.imread(path)
        if self.img is None:
            raise SystemExit("cannot read the image %s" % path)

    def latest(self, spin_s: float):
        time.sleep(spin_s)
        return self.img, None

    def close(self):
        pass


def _topmost(on: bool) -> None:
    prop = getattr(cv2, "WND_PROP_TOPMOST", None)
    if prop is None:
        return
    try:
        cv2.setWindowProperty(WINDOW, prop, 1 if on else 0)
    except cv2.error:
        pass


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=DEFAULT_PATH)
    ap.add_argument("--session", default=sl.SESSION_PATH)
    ap.add_argument("--state", help="state file (default data/lab_MMDD/<ui.state_file>); "
                    "with --dry-run: read this file instead of the fake question")
    ap.add_argument("--dry-run", action="store_true", help="saved image + fake question")
    ap.add_argument("--image", help="dry run: webcam image file")
    ap.add_argument("--question", default="Box 15: is it 3m or 2m? (fake question)")
    ap.add_argument("--box", type=int, action="append", help="dry run: asked box (repeat)")
    ap.add_argument("--kind", default="tile", help="dry run: question kind (%s)"
                    % ", ".join(sorted(LABELS)))
    ap.add_argument("--frames", type=int, help="stop after N frames")
    ap.add_argument("--save", help="write the last frame to this PNG")
    ap.add_argument("--no-window", action="store_true", help="no window (with --save)")
    args = ap.parse_args(argv)
    try:
        cfg = Config.load(args.config)
        cfg.require(KEYS)
        hz = cfg.get("ui.live_view_hz", (int, float))
        zoom = cfg.get("ui.live_view_zoom", (int, float))
        max_px = cfg.get_vector("ui.live_view_max_px", 2)
        if hz <= 0 or zoom <= 0 or min(max_px) <= 0:
            raise ConfigError("ui.live_view_hz, ui.live_view_zoom, ui.live_view_max_px must "
                              "be > 0")
    except ConfigError as exc:
        print("STOP: %s" % exc, file=sys.stderr)
        return 1
    state_path = args.state or os.path.join(sl.data_dir(), cfg.get("ui.state_file", str))
    points = SessionPoints(args.session)
    if args.dry_run:
        if not args.image:
            ap.error("--dry-run needs --image FILE")
        frames = FileFrame(args.image)
        fake = None if args.state else dict(waiting=True, kind=args.kind,
                                            question=args.question, boxes=args.box or [15])
    else:
        frames = RosFrames(cfg.get("vision.hand_camera.ros_topic", str))
        fake = None
    crops = CropCache(state_path)
    print("live_view: state file %s, session file %s. q / Esc in the window closes only "
          "this viewer; answers go into terminal 3." % (state_path, args.session))
    window = not args.no_window
    if window:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    was_waiting, n, out = False, 0, None
    try:
        while args.frames is None or n < args.frames:
            img, note = frames.latest(1.0 / hz)
            state = fake if fake is not None else read_state(state_path)
            notes = [x for x in (note, points.note if points.get() is None or points.note
                                 else None) if x]
            if state is None:
                notes.append("no %s yet: the program in terminal 3 has not started (still "
                              "trying)" % os.path.basename(state_path))
            out = render(img, points.get(), state, time.time(), zoom, max_px, notes,
                         crops.get(state))
            waiting = bool(state and state.get("waiting"))
            if window:
                cv2.imshow(WINDOW, out)
                if waiting != was_waiting:
                    _topmost(waiting)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
            was_waiting = waiting
            n += 1
    except KeyboardInterrupt:
        pass
    finally:
        frames.close()
        if window:
            cv2.destroyAllWindows()
    if args.save and out is not None:
        cv2.imwrite(args.save, out)
        print("saved %s" % args.save)
    return 0


if __name__ == "__main__":
    sys.exit(main())
