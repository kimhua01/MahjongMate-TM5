"""Guide-free hand row: TM top-view looks, checks, placement advice, the accuracy gate.

12/08: from lab B on the main mode is guide-free. The teammates stand 16
touching tiles by eye and give the 17th; the TM camera at vision.top.pose finds the slots
(vision/row_locate.py) with the stored calibration (vision.top.calib_file). Guide A is the
backup: a camera check that fails `looks` (3) looks in a row stops with the reason and the
exact switch command (SWITCH_TO_GUIDE); nothing moves toward the tiles.

One look (`RowCamera.look_once`): arm to the top pose (PTP, Z >= safe_z), Vision_DoJob, the
first image newer than the request, locate with the scale self-correction, every check of
vision/row_locate.check_row (+ tile count vs the webcam / game when given). The image of
every look that failed is saved (data/lab_MMDD/camera/look_*.jpg), and the last good one.

Descending camera picks / pushes need the accuracy test passed once with the calibration in
use (`descend_gate`, any date: the result is stored with the calib_id). Before that the
camera is used only for the setup check, the placement and the accuracy test itself.
Nothing moves on import.
"""
from __future__ import annotations

import json
import math
import os
import re
import time
from dataclasses import replace
from typing import Callable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from app import attention
from common import session_layout as sl
from common.config import Config, ConfigError
from robot.positions import FixedPositions
from vision import row_locate as rl
from vision.stillness import StillWatch

SWITCH_TO_GUIDE = "python3 tools/row_cam.py mode guide"
GUIDE_TEXT = ("guide A by the arm method (tile 1 (394.18, 616.37), tile 17 (111.49, 340.20), "
              "tiles touching)")
FREE_KEYS = ["row_max_saturated", "row_min_contrast", "row_min_p95", "max_width_sd_mm",
             "max_line_dev_mm", "max_row_bow_mm", "row_length_tol_mm", "max_row_angle_deg", "max_from_tested_mm",
             "scale_deadband", "scale_max", "scale_min_seams", "loose_row_error", "looks",
             "view_margin_px", "accuracy_fit_tiles",
             "accuracy_test_tiles", "accuracy_retest_tiles", "accuracy_hover_z",
             "accuracy_scale_min_resid_mm", "accuracy_scale_min_gain", "image_dir",
             "save_looks_max"]
WATCH_KEYS = ["still_s", "still_max_frac", "relook_after_s"]
KEYS = (["vision.top.%s" % k for k in ("pose", "calib_file", "accuracy_file",
                                        "accuracy_along_mm", "accuracy_across_mm")]
        + ["vision.top.free.%s" % k for k in FREE_KEYS]
        + ["layout.pitch_mm", "layout.touching", "layout.method_b_tile1_xy",
           "layout.method_b_tile17_xy", "tiles.width_mm", "tiles.thickness_mm",
           "tiles.height_mm", "robot.row_reach_mm", "robot.safe_z"])


OFF_ROW = re.compile(r"^tile (\d+) is ([\d.]+) mm off the row")


def off_row_only(problems: Sequence[str]) -> List[Tuple[int, float]]:
    """[(tile, mm), ...] when every problem of a look is a tile off the row (12/14), else []."""
    hits = [OFF_ROW.match(p) for p in problems]
    if not problems or not all(hits):
        return []
    return [(int(m.group(1)), float(m.group(2))) for m in hits]


# 12/16: problems the teammates can fix by straightening the row. With a webcam watcher
# these are asked until they are fixed, they never stop the game.
FIXABLE = tuple(re.compile(p) for p in (
    r"^tile \d+ is [\d.]+ mm off the row", r"^slots \d+ and \d+ are ", r"^slot \d+: (gap of|the edges) ",
    r"^%s" % rl.PUSH_TOGETHER, r"^\d+ of \d+ seams found", r"^tile width sd ",
    r"^the row is bent by "))
# 12/16: the row is recognised but stands where the arm may not go: the teammates move it
TOO_FAR = tuple(re.compile(p) for p in (r"^row turned ", r"^a slot is \d+ mm from the area",
                                        r"^position \d+ \("))


def fixable(problems: Sequence[str]) -> bool:
    """At least one of FIXABLE; a wrong tile count beside it may come from the same crooked tile."""
    fix = [any(p.match(q) for p in FIXABLE + TOO_FAR) for q in problems]
    return any(fix) and all(f or q.startswith("TM camera sees tiles at")
                            for f, q in zip(fix, problems))


def fix_message(res: rl.RowResult, problems: Sequence[str]) -> Tuple[str, List[int]]:
    """What the teammates read, and the slots: the crooked / loose ones by number."""
    slots = [t for t, _ in off_row_only([p for p in problems if OFF_ROW.match(p)])]
    slots += [k for k, _ in res.info.get("pair_problems", [])]
    slots = sorted(set(slots))
    more = [p.split("expected ")[-1] for p in problems if p.startswith("TM camera sees tiles at")]
    more = "（現在應該站著的是第 %s 格）" % more[0] if more else ""
    if slots:
        return "第 %s 格的牌歪了或沒貼緊，請扶正、推緊%s" % ("、".join(map(str, slots)), more), slots
    if not any(p.match(q) for p in FIXABLE for q in problems):
        return "", []
    return "牌排不夠直或牌和牌之間有縫：請把相鄰的牌推緊、排直（空格留著）" + more, []


class CameraStop(RuntimeError):
    """The camera could not give usable slots in `looks` looks. Nothing moved toward the
    tiles; the message says why and how to switch to guide A."""


def _path(p: str) -> str:
    return p if os.path.isabs(p) else os.path.join(sl.ROOT, p)


def _json(path: str) -> Optional[dict]:
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as fp:
        return json.load(fp)


def free_cfg(cfg: Config) -> dict:
    cfg.require(KEYS)
    if not cfg.get("layout.touching", bool):
        raise ConfigError("the guide-free row needs layout.touching true")
    return dict(cfg.get("vision.top.free", dict))


def nominal_row(cfg: Config):
    return (cfg.get_vector("layout.method_b_tile1_xy", 2),
            cfg.get_vector("layout.method_b_tile17_xy", 2))


def nominal_deg(cfg: Config) -> float:
    a, b = nominal_row(cfg)
    return math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))


def load_calib(cfg: Config) -> rl.Calib:
    path = _path(cfg.get("vision.top.calib_file", str))
    d = _json(path)
    if d is None:
        raise CameraStop("no top-view calibration %s (it ships with the zip: "
                         "config/top_calib_1207_single.json -> config/top_calib.json)" % path)
    pose = cfg.get_vector("vision.top.pose", 6)
    if [round(v, 2) for v in d["pose"]] != [round(v, 2) for v in pose]:
        raise CameraStop("the calibration %s was made at pose %s, vision.top.pose is %s"
                         % (d.get("calib_id"), d["pose"], pose))
    return rl.Calib.from_json(d)


def load_accuracy(cfg: Config) -> Optional[dict]:
    return _json(_path(cfg.get("vision.top.accuracy_file", str)))


def descend_gate(cfg: Config, cal: rl.Calib) -> Tuple[bool, str]:
    """Camera picks / pushes only after the accuracy test passed once with this calibration
    (12/08; a result from an earlier date counts when the calib_id matches)."""
    acc = load_accuracy(cfg)
    if acc is None:
        return False, ("the accuracy test has not been done (python3 tools/row_cam.py accuracy)")
    if acc.get("calib_id") != cal.calib_id:
        return False, ("the accuracy test was made with calibration %r, the calibration in use is "
                       "%r: repeat the accuracy test" % (acc.get("calib_id"), cal.calib_id))
    if not acc.get("passed"):
        return False, "the accuracy test did not pass (%s)" % acc.get("why")
    return True, ("accuracy test passed %s with calibration %s (along max %.1f, across max "
                  "%.1f mm)" % (acc.get("date"), cal.calib_id, acc.get("along_max_mm", float("nan")),
                                acc.get("across_max_mm", float("nan"))))


def tested_area(cfg: Config, cal: rl.Calib) -> Optional[List[List[float]]]:
    """Robot X, Y of the tiles measured in the passed accuracy test (sorted along the row)."""
    acc = load_accuracy(cfg)
    if not acc or acc.get("calib_id") != cal.calib_id or not acc.get("tested_xy"):
        return None
    return acc["tested_xy"]


class CameraPositions(FixedPositions):
    """17 slot centres from one look; webcam points from today's session file."""

    measured = True          # robot/actions.Actions turns grip / push with the measured row

    def __init__(self, res: rl.RowResult, session: Optional[dict], source: str):
        super().__init__(res.centres_xy, source)
        self.data = session or {}
        self.result = res
        self.row_deg = res.row_deg
        self.standing = res.standing()
        self.pair_tol = res.info.get("pair_tol")

    def webcam_points(self):
        return self.data.get("webcam")


def reference_row(cfg: Config, tested: Optional[Sequence[Sequence[float]]] = None
                  ) -> Tuple[np.ndarray, str]:
    """The row 'place' compares with: the tested tiles after the accuracy test, else the
    guide-A line tile 1 - tile 17 (where the 12/07 calibration image was taken). Ordered from
    the tile-1 end."""
    g = np.asarray(nominal_row(cfg), np.float64)
    if tested is not None and len(tested) >= 2:
        t = np.asarray(tested, np.float64)
        if (t[-1] - t[0]) @ (g[1] - g[0]) < 0:
            t = t[::-1]
        return t, "tested tiles"
    return g, "guide-A row"


def slots_out_of_view(xy, cal: rl.Calib, img_shape, tile_w: float, tile_t: float,
                      tile_h: float, margin_px: float) -> List[int]:
    """Slots (1..17) whose tile top is not fully inside the TM image, `margin_px` from the
    border. `xy`: robot X, Y of the 17 slot centres (true positions, the accuracy-test
    correction of `cal` undone before projecting)."""
    st = cal.to_frame(np.asarray(xy, np.float64))
    d = st[-1] - st[0]
    d = d / max(np.linalg.norm(d), 1e-9)
    n = np.array([-d[1], d[0]])
    nad = cal.nadir_st
    raw = nad + (st - nad - np.asarray(cal.post_d)) / cal.post_f
    H, W = img_shape[:2]
    out = []
    for k, c in enumerate(raw, 1):
        corners = np.array([c + sa * tile_w / 2 * d + sb * tile_t / 2 * n
                            for sa in (-1, 1) for sb in (-1, 1)])
        px = cal.top_to_image(corners, tile_h)
        if (px.min() < margin_px or px[:, 0].max() > W - 1 - margin_px
                or px[:, 1].max() > H - 1 - margin_px):
            out.append(k)
    return out


def _signed_deg(v, ref) -> float:
    return math.degrees(math.atan2(ref[0] * v[1] - ref[1] * v[0], ref @ v))


def _place_eval(xy: np.ndarray, ref: np.ndarray, lim: dict, reach, view) -> dict:
    """The one placement rule (12/09 15:52) on 17 slot centres."""
    turn = _signed_deg(xy[-1] - xy[0], ref[-1] - ref[0])
    far = max(rl._dist_to_polyline(q, ref) for q in xy)
    from robot.actions import row_reach_problems
    reach_p = row_reach_problems([tuple(q) for q in xy], reach)
    out_view = view(xy) if view is not None else []
    fails = []
    if abs(turn) > lim["max_row_angle_deg"]:
        fails.append("turn")
    if far > lim["max_from_tested_mm"]:
        fails.append("far")
    if reach_p:
        fails.append("reach")
    if out_view:
        fails.append("view")
    return dict(turn_deg=round(turn, 2), far_mm=round(far, 1), reach=reach_p,
                out_of_view=out_view, fails=fails)


def _tiles(mm: float, pitch: float) -> float:
    """|mm| in tile widths, rounded to a whole or half tile."""
    return round(abs(mm) / pitch * 2.0) / 2.0


def _tiles_text(n: float) -> str:
    if n == 0.5:
        return "大約半張牌寬"
    return "大約 %s 張牌寬" % (("%d" % n) if n == int(n) else ("%.1f" % n))


def _moved(xy: np.ndarray, u: np.ndarray, nf: np.ndarray, turn_mm: float, along_mm: float,
           across_mm: float) -> np.ndarray:
    """xy after the tile-1 end moved turn_mm across (tile 9 fixed), then the whole row
    moved along / across (the reference row's directions)."""
    p9 = xy[8]
    r1 = xy[0] - p9
    a = math.radians(_signed_deg(r1 + turn_mm * nf, r1)) if turn_mm else 0.0
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    return p9 + (xy - p9) @ R.T + along_mm * u + across_mm * nf


ROW_COUNTS = (16, 17)          # standing tiles at placement: not the dealer / the dealer
FAIL_ZH = dict(turn="整排轉得太斜", far="離參考位置太遠", reach="有牌超出手臂範圍",
               view="有牌在 TM 相機畫面外面")


def placement_advice(res: rl.RowResult, cfg: Config, lim: dict,
                     tested: Optional[Sequence[Sequence[float]]] = None,
                     cal: Optional[rl.Calib] = None, img_shape=None
                     ) -> Tuple[bool, List[str], dict]:
    """(OK, screen lines in Traditional Chinese, log detail with the mm numbers).

    Since 12/16: 16 OR 17 tiles side by side from slot 1 (16 = the normal start,
    slot 17 waits for the robot's first draw). Two kinds of message: the camera does not see
    every tile (too few, a gap, outside the picture), or it sees them all and the row stands
    where the arm may not go (distance to the tested tiles, reach, angle).

    One rule before AND after the accuracy test (12/09 15:52): OK when the tiles
    are found, every slot inside robot.row_reach_mm and the TM view (needs `cal` and
    `img_shape`; skipped without them), the row within max_row_angle_deg of the reference
    line and every slot within max_from_tested_mm of the reference row (`reference_row`:
    guide A before the test, the tested tiles after it). Moves are printed in tile widths
    (layout.pitch_mm), rounded to whole or half tiles; mm only in the detail (log)."""
    pitch = cfg.get("layout.pitch_mm", float)
    ref, ref_name = reference_row(cfg, tested)
    u = (ref[-1] - ref[0]) / np.linalg.norm(ref[-1] - ref[0])      # toward tile 17 = the base
    nf = np.array([u[1], -u[0]])                                   # toward the webcam
    mid = (ref[0] + ref[-1]) / 2.0                                 # tile 9 of the reference
    reach = cfg.get_vector("robot.row_reach_mm", 2)
    view = None
    if cal is not None and img_shape is not None:
        tw, tt, th = (cfg.get("tiles.%s" % k, float) for k in ("width_mm", "thickness_mm",
                                                                "height_mm"))
        margin = float(lim["view_margin_px"])
        view = lambda q: slots_out_of_view(q, cal, img_shape, tw, tt, th, margin)  # noqa: E731
    xy = np.asarray(res.centres_xy, np.float64)
    n_found = res.count()
    renumbered = 0
    if 0 < n_found < 16 and view is not None and res.standing() == list(range(1, n_found + 1)):
        # the slots are numbered from the first tile found: if the empty slots after the
        # block are in view but the ones before it are not, the missing tiles are past the
        # image border at the tile-1 end -> number from there
        m = 17 - n_found
        before = xy[:1] + (np.arange(-m, 17 - m)[:, None]) * (xy[1] - xy[0])
        if (not [k for k in view(xy) if k > n_found]
                and any(k <= m for k in view(before))):
            xy, renumbered = before, m
    ev = _place_eval(xy, ref, lim, reach, view)
    d9 = xy[8] - mid
    along, across = float(d9 @ u), float(d9 @ nf)
    e1 = float((xy[0] - xy[8]) @ nf)                  # tile-1 end across, tile 9 as pivot
    detail = dict(reference=ref_name, slot9_along_mm=round(along, 1),
                  slot9_across_mm=round(across, 1), tile1_end_across_mm=round(e1, 1),
                  tiles_found=n_found, renumbered_by=renumbered, pitch_mm=pitch, **ev)
    gaps = [k for k in range(1, 17) if k not in res.standing()] if n_found >= 16 else []
    if 1 < n_found < 16:
        gaps = [k for k in range(1, max(res.standing())) if k not in res.standing()]
    detail["gaps"] = gaps
    ok = not ev["fails"] and n_found in ROW_COUNTS and not gaps
    lines: List[str] = []
    if ok:
        detail["moves"] = []
        return True, lines, detail

    # the move back toward the reference, only the parts that fix what failed
    comp = dict(turn=-e1, along=-along, across=-across)
    use = set()
    if "turn" in ev["fails"]:
        use.add("turn")
    if set(ev["fails"]) & {"far", "reach", "view"} or (n_found < 16 and ev["out_of_view"]):
        use |= {k for k in ("along", "across") if _tiles(comp[k], pitch) >= 0.5}

    def rounded(keys):
        return {k: math.copysign(_tiles(comp[k], pitch) * pitch, comp[k]) if k in keys else 0.0
                for k in comp}

    def still(keys):
        r = rounded(keys)
        return _place_eval(_moved(xy, u, nf, r["turn"], r["along"], r["across"]), ref, lim,
                           reach, view)["fails"]

    if ev["fails"] and still(use):
        use = {k for k in comp if _tiles(comp[k], pitch) >= 0.5}
    if ev["fails"] and not use:                       # all parts < a quarter tile: biggest
        k = max(("along", "across"), key=lambda q: abs(comp[q]))
        comp[k] = math.copysign(0.5 * pitch, comp[k])
        use = {k}
    moves = rounded(use)
    if "turn" in use and _tiles(comp["turn"], pitch) >= 0.5:
        lines.append("第 1 張那一端往%s移%s，第 9 張不動"
                     % (" webcam 方向" if comp["turn"] > 0 else "遠離 webcam 的方向",
                        _tiles_text(_tiles(comp["turn"], pitch))))
    if "along" in use and moves["along"]:
        lines.append("整排往%s移%s"
                     % ("機器人底座方向（第 17 張那一端）" if comp["along"] > 0
                        else "遠離機器人底座的方向（第 1 張那一端）",
                        _tiles_text(_tiles(comp["along"], pitch))))
    if "across" in use and moves["across"]:
        lines.append("整排往%s移%s"
                     % (" webcam 方向" if comp["across"] > 0 else "遠離 webcam 的方向",
                        _tiles_text(_tiles(comp["across"], pitch))))
    why = [FAIL_ZH[f] for f in ev["fails"]]
    if n_found < 16 or gaps or "view" in ev["fails"]:
        if n_found < 16:
            why.insert(0, "TM 相機只找到 %d 張牌" % n_found)
            if not ev["out_of_view"]:
                lines.append("請數一下：要有 16 張（莊家 17 張）直立的牌，不夠就補上")
        if gaps:
            why.append("第 %s 格空著" % "、".join(map(str, gaps)))
            lines.append("從第 1 格開始請一張接一張貼緊，中間不要留空格")
        lines.insert(0, "位置還不行（%s）：" % "、".join(why))
    else:
        # the motion limits only: nothing is wrong with the recognition
        lines.insert(0, "認得到全部 %d 張牌，但手臂不能去那裡（%s）：" % (n_found, "、".join(why)))
    detail["moves"] = [dict(part=k, mm=round(moves[k], 1),
                            tiles=_tiles(comp[k], pitch)) for k in sorted(use)]
    return False, lines, detail


MOVING_LOOKS_MAX = 5          # then the look counts even with motion (something always moves)


class RowCamera:
    def __init__(self, cfg: Config, arm, source, log: Optional[Callable[[dict], None]] = None,
                 say: Callable[[str], None] = print, folder: Optional[str] = None,
                 session: Optional[dict] = None,
                 ask: Optional[Callable[[str], str]] = None, save_raw: bool = False,
                 webcam: Optional[Callable[[], np.ndarray]] = None,
                 poll: Optional[Callable[[], Optional[str]]] = None,
                 sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.monotonic):
        """`arm`: robot.arm.Arm (FakeArm in dry runs); `source`: a frame source with
        frame_after(t, timeout) and clock() (vision/center_camera.make_source or FileFrames).
        `ask`: waits for the teammate after PUSH_TOGETHER (Enter; q = stop); None = no wait
        (dry runs). `save_raw`: keep the undrawn image of every look (the game on 12/14: the
        flat chow / pong tiles beside tile 17 are analysed from them, 12/11)."""
        self.cfg = cfg
        # 12/16 (the game only): `webcam` = one webcam frame whatever the arm pose. With it
        # a crooked or loose tile is waited for without Enter (_wait_fixed), and a look during
        # which the webcam saw hands does not count. `poll`: a typed line or None, no waiting.
        self.poll, self.sleep, self.clock = poll or (lambda: None), sleep, clock
        self.save_raw = save_raw
        self.lim = free_cfg(cfg)
        self.cal0 = load_calib(cfg)
        self.cal = self.cal0
        self.ask = ask
        # 12/09: after the accuracy test the scale is fixed (no per-look correction)
        self.scale_fixed = descend_gate(cfg, self.cal0)[0]
        self.arm, self.source = arm, source
        self.log = log or (lambda e: None)
        self.say = say
        self.folder = folder or os.path.join(sl.data_dir(), self.lim["image_dir"])
        self.session = session
        self.pose = cfg.get_vector("vision.top.pose", 6)
        if self.pose[2] < cfg.get("robot.safe_z", float):
            raise ConfigError("vision.top.pose Z %.1f is below robot.safe_z" % self.pose[2])
        self.pitch = cfg.get("layout.pitch_mm", float)
        self.tile_w = cfg.get("tiles.width_mm", float)
        self.tile_t = cfg.get("tiles.thickness_mm", float)
        self.tile_h = cfg.get("tiles.height_mm", float)
        self.reach = cfg.get_vector("robot.row_reach_mm", 2)
        self.timeout = (cfg.get("vision.center_camera.ros_timeout_s", float)
                        if cfg.has("vision.center_camera.ros_timeout_s") else 10.0)
        acc = load_accuracy(cfg) or {}
        self.pair_tol = rl.pair_tolerance(self.tile_w, cfg.get("robot.finger_width_mm", float),
                                          float(acc.get("along_max_mm", 1.0)))
        self.watch: Optional[StillWatch] = None
        if webcam is not None:
            cfg.require(["vision.top.free.%s" % k for k in WATCH_KEYS])
            self.watch = StillWatch(webcam, self._webcam_points, float(self.lim["still_s"]),
                                    float(self.lim["still_max_frac"]), clock, self.log)
        self.draw_slot: Optional[int] = None      # start look: a tile may already stand there
        self.ref_slot1: Optional[Sequence[float]] = None
        self.saved = 0
        self.last_image = None
        self.last: Optional[rl.RowResult] = None

    # ---- one image -------------------------------------------------------------------
    def go_top(self) -> None:
        if self.arm.pose is None or any(abs(a - b) > 0.01 for a, b in zip(self.arm.pose,
                                                                         self.pose)):
            self.arm.ptp(self.pose)

    def grab(self) -> np.ndarray:
        self.go_top()
        t = self.source.clock()
        self.arm.trigger_photo()
        img, after, _ = self.source.frame_after(t, self.timeout)
        self.last_image = img
        return img

    def save(self, img, tag: str, res: Optional[rl.RowResult] = None, ok: bool = False) -> Optional[str]:
        if img is None or self.saved >= self.lim["save_looks_max"]:
            return None
        os.makedirs(self.folder, exist_ok=True)
        stem = os.path.join(self.folder, "%s_%s" % (tag, time.strftime("%H%M%S")))
        path, k = stem + ".jpg", 1
        while os.path.exists(path):
            k += 1
            path = "%s_%d.jpg" % (stem, k)
        out = img
        if res is not None:
            out = rl.draw(img, self.cal, res, self.tile_w, self.tile_t, self.tile_h, ok)
        cv2.imwrite(path, out, [cv2.IMWRITE_JPEG_QUALITY, 90])
        self.saved += 1
        return path

    def _save_raw(self, img) -> Optional[str]:
        try:
            return self._write_raw(img)
        except Exception as exc:                  # e.g. disk full: never stops the game
            self.log(dict(source="camera", event="raw_image_not_saved", error=repr(exc)))
            return None

    def _write_raw(self, img) -> Optional[str]:
        os.makedirs(self.folder, exist_ok=True)
        stem = os.path.join(self.folder, "game_top_%s" % time.strftime("%H%M%S"))
        path, k = stem + ".jpg", 1
        while os.path.exists(path):
            k += 1
            path = "%s_%d.jpg" % (stem, k)
        return path if cv2.imwrite(path, img, [cv2.IMWRITE_JPEG_QUALITY, 95]) else None

    def analyse(self, img, expected: Optional[Sequence[int]] = None, allow_scale: bool = False,
                ignore: Sequence[int] = ()) -> Tuple[Optional[rl.RowResult], List[str]]:
        """Locate + every check on one image (no arm). allow_scale: in the fixed-scale mode
        (after the accuracy test) correct a pitch error > loose_row_error instead of asking to
        push the tiles together (the caller passes True only after one PUSH_TOGETHER look)."""
        try:
            res, cal = rl.locate_with_scale(img, self.cal0, self.pitch, self.tile_t, self.tile_h,
                                            self.lim, ref_slot1_st=self.ref_slot1,
                                            fixed=self.scale_fixed, allow_scale=allow_scale,
                                            ignore=ignore)
        except rl.LocateError as exc:
            res, why = None, str(exc)
        if expected is not None and (res is None or sorted(expected) != res.standing()):
            again = self._anchor(img, sorted(expected), allow_scale, ignore)
            if again is not None:
                res, cal = again
        if res is None:
            return None, [why]
        self.cal = cal
        probs = list(res.problems) + rl.check_row(
            res, self.lim, self.pitch, nominal_deg(self.cfg), self.reach, expected,
            tested_area(self.cfg, self.cal0))
        pairs = rl.pair_problems(res, self.tile_w, self.pair_tol)
        res.info.update(pair_tol=self.pair_tol, pair_problems=pairs)
        probs += [t for _, t in pairs]
        res.problems = probs
        return res, probs

    def _anchor(self, img, expected: List[int], allow_scale: bool, ignore: Sequence[int]):
        """12/16: the slots do not fit the game state when they are numbered from the first
        look (or from the first tile found). If the pattern of standing and empty slots fits
        it at exactly ONE other numbering, the whole row was moved (or its first slot is
        empty): slot 1 is put there. Where the arm may go is checked afterwards as always.
        (result, calibration) or None."""
        def locate(ref, ign):
            return rl.locate_with_scale(img, self.cal0, self.pitch, self.tile_t, self.tile_h,
                                        self.lim, ref_slot1_st=ref, fixed=self.scale_fixed,
                                        allow_scale=allow_scale, ignore=ign)
        try:
            free, _ = locate(None, ())                     # numbered from the first tile seen
        except rl.LocateError:
            return None
        seen, ign = free.standing(), set(ignore)
        if not seen or not expected:
            return None
        fits = [s for s in range(1 - min(seen), 18 - max(seen))
                if sorted({k + s for k in seen} - ign) == expected]
        if len(fits) != 1:
            return None
        s, c = fits[0], np.asarray(free.centres_st)
        ref = c[0] - s * (c[-1] - c[0]) / (len(c) - 1)
        try:
            res, cal = locate([float(v) for v in ref], ignore)
        except rl.LocateError:
            return None
        if res.standing() != expected:
            return None
        moved = None
        if self.ref_slot1 is not None:
            d = np.asarray(res.info["dir_st"])
            moved = round(float((np.asarray(res.info["slot1_st"])
                                 - np.asarray(self.ref_slot1)) @ d) / self.pitch, 2)
        res.info["anchored"] = dict(row_moved_tiles=moved)
        self.log(dict(source="camera", event="slot1_anchored", row_moved_tiles=moved,
                      expected=expected, seen_from_first_tile=seen))
        return res, cal

    def look_once(self, expected=None, tag: str = "look", allow_scale: bool = False,
                  ignore: Sequence[int] = ()):
        img = self.grab()
        res, probs = self.analyse(img, expected, allow_scale, ignore)
        entry = dict(source="camera", event="look", calib_id=self.cal0.calib_id,
                     problems=probs, scale_factor=None if res is None else res.scale_factor)
        if res is not None:
            entry.update(res.summary())
            for k in ("scale_mode", "raw_pitch_mm", "scale_error_pct", "loose",
                      "camera_change", "scale_unchecked", "ignored_seen", "own_edges", "edge_dev"):
                if k in res.info:
                    entry[k] = res.info[k]
        if self.save_raw:
            entry["raw_image"] = self._save_raw(img)
        if probs or tag != "look":
            entry["image"] = self.save(img, tag if not probs else tag + "_fail", res, not probs)
        self.log(entry)
        if res is not None and res.info.get("scale_unchecked"):
            self.log(dict(source="camera", event="warning", kind="scale_unchecked",
                          calib_id=self.cal0.calib_id, n_seams=res.n_seams,
                          message=res.info.get("scale_warning")))
        if res is not None and res.info.get("camera_change"):
            self.log(dict(source="camera", event="camera_scale_change",
                          calib_id=self.cal0.calib_id, factor=res.scale_factor,
                          raw_error_pct=res.info.get("scale_error_pct"), problems=probs))
            err = res.info.get("scale_error_pct", float("nan"))
            why = ("stayed %+.1f %% off after the tiles were pushed together" % err if err > 0
                   else "is %+.1f %% short (gaps cannot make it shorter)" % err)
            self.say("TM camera: the tile pitch %s: scale corrected x%.4f and logged as a "
                     "camera change (height or focus). If this happens again, repeat the "
                     "accuracy test after the game." % (why, res.scale_factor))
        return res, probs, img

    def push_together(self, res: rl.RowResult) -> None:
        """PUSH_TOGETHER on the screen; wait for Enter when a teammate can answer."""
        msg = ("%s (push the tiles together): tile pitch %.2f mm, expected %.2f (%+.1f %%)."
               % (rl.PUSH_TOGETHER, res.pitch_mm, self.pitch,
                  res.info.get("scale_error_pct", float("nan"))))
        self.say(msg)
        if self.ask is None:
            return
        try:
            with attention.about((), "push_together"):
                ans = self.ask("%s 推好後按 Enter (q = stop): "
                               % rl.PUSH_TOGETHER).strip().lower()
        except EOFError:
            ans = ""
        self.log(dict(source="teammate", event="push_together", answer=ans or "enter"))
        if ans == "q":
            raise CameraStop("stopped with q after %s; nothing moved toward the tiles"
                             % rl.PUSH_TOGETHER)

    def push_off_row(self, off: Sequence[Tuple[int, float]]) -> None:
        """12/14: a look failed only because tiles stand off the row
        (max_line_dev_mm stays 3.0): 請把牌推緊, wait for Enter, look again (the next of the
        `looks` looks; no extra look)."""
        what = "、".join("第 %d 張偏離 %.1f mm" % (t, mm) for t, mm in off)
        self.say("%s：%s（最多 %.1f mm）。" % (rl.PUSH_TOGETHER, what,
                                          float(self.lim.get("max_line_dev_mm", 3.0))))
        if self.ask is None:
            return
        try:
            with attention.about([t for t, _ in off], "off_row"):
                ans = self.ask("%s（%s）。手臂在高處；把整排從兩端推緊、對齊，手離開後按 Enter "
                               "(q = stop): " % (rl.PUSH_TOGETHER, what)).strip().lower()
        except EOFError:
            ans = ""
        self.log(dict(source="teammate", event="push_off_row", tiles=[t for t, _ in off],
                      answer=ans or "enter"))
        if ans == "q":
            raise CameraStop("stopped with q after %s; nothing moved toward the tiles"
                             % rl.PUSH_TOGETHER)

    # ---- no Enter: wait until the row is fixed and the hands are gone (12/16) ---------------
    def _webcam_points(self) -> Optional[list]:
        w = (self.session or {}).get("webcam") or {}
        return w.get("points_px")

    def _keys(self) -> bool:
        """True = Enter (look now). q stops. Other lines are refused, not used as an answer."""
        line = self.poll()
        if line is None:
            return False
        ans = line.strip().lower()
        if ans == "q":
            self.log(dict(source="teammate", event="row_fix", answer="q"))
            raise CameraStop("stopped with q while waiting for the hand row; nothing moved "
                             "toward the tiles")
        if ans:
            self.say("現在在等牌排弄好，這一行沒有用，請等程式繼續後再輸入：%s" % line.strip())
            return False
        return True

    def _wait_still(self, limit_s: float) -> bool:
        """Until the webcam sees no hands for still_s (True) or limit_s passed (False)."""
        self.watch.reset()
        t0 = self.clock()
        while self.clock() - t0 < limit_s:
            if self.watch.tick() or self._keys():
                return True
            self.sleep(0.1)
        return False

    def _wait_fixed(self, signal) -> bool:
        """Arm at the top pose. Wait for hands at the row and then still_s without motion;
        Enter = now; nobody came for relook_after_s = look again anyway (the look may have
        been wrong). Returns True when somebody touched the row (or pressed Enter)."""
        attention.flush_stdin()               # keys typed before the message are no answer
        self.watch.reset()
        t0 = self.clock()
        while True:
            still = self.watch.tick()
            if self._keys():
                why = "enter"
            elif still and self.watch.moved:
                why = "still after motion"
            elif self.clock() - t0 >= self.lim["relook_after_s"] and (
                    still or self.watch.error is not None):
                why = "nobody came"
            else:
                signal.tick()
                self.sleep(0.1)
                continue
            self.log(dict(source="camera", event="row_relook", why=why,
                          waited_s=round(self.clock() - t0, 1), change=self.watch.last))
            return why != "nobody came"

    def _look_watched(self, expected, tag, allow_scale, ignore):
        """look_once(); again (not counted) while the webcam saw motion during the look."""
        for _ in range(MOVING_LOOKS_MAX):
            before = self.watch.sample()
            out = self.look_once(expected, tag, allow_scale, ignore)
            after = self.watch.sample()
            if before is None or after is None:
                return out
            frac, slot = self.watch.change(before, after)
            if frac <= self.watch.max_frac:
                return out
            self.log(dict(source="camera", event="look_not_counted", change=round(frac, 3),
                          slot=slot))
            self.say("webcam 看到牌排有人在動（第 %d 格），這次不算，等手離開再看。" % slot)
            self._wait_still(self.lim["relook_after_s"])
        return out

    def look(self, expected: Optional[Sequence[int]] = None, tag: str = "look",
             ignore: Sequence[int] = ()) -> rl.RowResult:
        """`ignore`: slots whose content does not count (chow / pong positions). Up to `looks` looks; the first one without problems is returned. Else CameraStop.
        Fixed scale (after the accuracy test): a look whose pitch is > loose_row_error off
        asks to push the tiles together (counts as a look); a later look of this call may
        then correct the scale (camera change). A look that fails only because tiles stand
        off the row asks the same (push_off_row, 12/15)."""
        if self.watch is not None:
            return self._look_until_fixed(expected, tag, ignore)
        n = int(self.lim["looks"])
        why: List[str] = []
        loose_seen = False
        for k in range(1, n + 1):
            res, probs, img = self.look_once(expected, tag, allow_scale=loose_seen, ignore=ignore)
            if not probs:
                return self._accept(res)
            why = probs
            self.say("TM camera look %d of %d: %s" % (k, n, "; ".join(probs)))
            if res is not None and res.info.get("loose"):
                loose_seen = True
                if k < n:
                    self.push_together(res)
            elif off_row_only(probs) and k < n:
                self.push_off_row(off_row_only(probs))
        return self._stop(why, n)

    def _move_back(self, res: rl.RowResult) -> List[str]:
        """Which way and how many tile widths, in the words of the placement check."""
        tested = tested_area(self.cfg, self.cal0)
        ref, _ = reference_row(self.cfg, tested)
        pitch, xy = self.cfg.get("layout.pitch_mm", float), np.asarray(res.centres_xy)
        ev = _place_eval(xy, ref, self.lim, self.reach, None)
        why = "、".join(FAIL_ZH[f] for f in ev["fails"]) or "離測過的位置太遠"
        full = replace(res, occupied=[True] * 17)       # the gaps of a game are no mistake
        _, lines, _ = placement_advice(full, self.cfg, self.lim, tested, self.cal, None)
        return ["認得到全部的牌，但手臂不能去那裡（%s）" % why] + lines[1:]

    def _accept(self, res: rl.RowResult) -> rl.RowResult:
        self.last = res
        if self.ref_slot1 is None or res.info.get("anchored"):
            self.ref_slot1 = res.info["slot1_st"]
        seen = [k for k in res.info.get("ignored_seen", []) if k != self.draw_slot]
        if seen:                              # only a standing tile has a green top
            self.say("注意：第 %s 格（吃碰推倒的格子）好像還有直立的牌，程式照常繼續，"
                     "手臂停下後請拿走。" % "、".join(map(str, seen)))
        return res

    def _look_until_fixed(self, expected, tag, ignore) -> rl.RowResult:
        """A row the teammates can straighten is waited for as long as it takes (clap, only
        q stops); any other problem still stops after `looks` looks that count."""
        n, bad, touched, signal = int(self.lim["looks"]), 0, False, None
        try:
            while True:
                # a scale correction only after somebody pushed the tiles together
                res, probs, _ = self._look_watched(expected, tag, touched, ignore)
                if not probs:
                    if signal is not None:
                        self.say("牌排可以了，程式繼續，請把手離開。")
                    return self._accept(res)
                if res is not None and fixable(probs):
                    msg, slots = fix_message(res, probs)
                    if any(p.match(q) for p in TOO_FAR for q in probs):
                        msg = "；".join([m for m in [msg] if m] + self._move_back(res))
                    self.log(dict(source="camera", event="row_not_straight", problems=probs,
                                  slots=slots, message=msg))
                    if signal is not None:
                        signal.close()
                    signal = attention.watch(msg + "。空格不用補，弄好後手離開就好", slots,
                                             "row_fix", self.say)
                    touched = self._wait_fixed(signal) or touched
                    continue
                bad += 1
                self.say("TM camera look %d of %d: %s" % (bad, n, "; ".join(probs)))
                if bad >= n:
                    return self._stop(probs, n)
                self._wait_still(self.lim["relook_after_s"])
        finally:
            if signal is not None:
                signal.close()

    def _stop(self, why: Sequence[str], n: int):
        msg = stop_message(why, n)
        self.log(dict(source="camera", event="camera_stop", why=why, message=msg))
        raise CameraStop(msg)

    def positions(self, res: rl.RowResult) -> CameraPositions:
        return CameraPositions(res, self.session, "TM camera %s, calibration %s, scale x%.4f"
                               % (time.strftime("%H:%M:%S"), self.cal0.calib_id,
                                  res.scale_factor))


def stop_message(why: Sequence[str], looks: int) -> str:
    return ("the TM camera did not give usable tile positions in %d looks: %s.\n"
            "Nothing moved toward the tiles. Look at the saved image (data/lab_MMDD/camera/"
            "look_*_fail.jpg).\nIf the cause cannot be removed (light, row not straight, "
            "something on the tiles), switch to the backup: lay %s, then run\n  %s"
            % (looks, "; ".join(why), GUIDE_TEXT, SWITCH_TO_GUIDE))


# ---- used by tools/row_cam.py, tools/pick_test.py and app/main.py ------------------------------
def camera_positions(rc: "RowCamera", cfg: Config, expected: Optional[Sequence[int]] = None,
                     need_gate: bool = True, ignore: Sequence[int] = ()
                     ) -> Tuple[CameraPositions, str]:
    """Positions for a pick or push in camera mode: the accuracy gate (once per calibration),
    then a look with every check. Any failure -> CameraStop (nothing moved toward the tiles)."""
    if need_gate:
        ok, why = descend_gate(cfg, rc.cal0)
        if not ok:
            raise CameraStop("camera picks and pushes need the accuracy test first: %s.\n"
                             "Until then use the backup: lay %s, then run\n  %s"
                             % (why, GUIDE_TEXT, SWITCH_TO_GUIDE))
    else:
        why = "accuracy gate not needed (no descent)"
    res = rc.look(expected, ignore=ignore)
    return rc.positions(res), "TM camera look (%s): %s" % (rc.cal0.calib_id, why)


def photo_pose_pixels(cal: rl.Calib, top_pose: Sequence[float], photo_pose: Sequence[float],
                      xy, h: float = 0.0) -> np.ndarray:
    """PREDICTED TM-image pixels of robot points `xy` (height h above the table) at the
    photo pose, from the top-pose calibration: the camera is fixed to the flange, both poses
    have the tool pointing down at the same Z, so the photo pose sees a point p as the top
    pose sees p' = tcp_top + Rz(rz_top - rz_photo) (p - tcp_photo). Not measured (no
    calibration at the photo pose); an outline to check by eye."""
    if abs(top_pose[2] - photo_pose[2]) > 0.5 or any(
            abs(((a - b) + 180.0) % 360.0 - 180.0) > 0.5
            for a, b in zip(top_pose[3:5], photo_pose[3:5])):
        raise ValueError("photo pose and top pose differ in Z or tilt: no prediction")
    d = math.radians(top_pose[5] - photo_pose[5])
    R = np.array([[math.cos(d), -math.sin(d)], [math.sin(d), math.cos(d)]])
    p = np.atleast_2d(np.asarray(xy, np.float64))
    q = np.asarray(top_pose[:2]) + (p - np.asarray(photo_pose[:2])) @ R.T
    return cal.top_to_image(cal.to_frame(q), h)


def save_webcam_faces(cfg: Config, session_path: str, img: np.ndarray, image_path: str,
                      dry_run: bool, n: int = 17) -> Tuple[Optional[list], str]:
    """`n` = 16 or 17 standing tiles (what the TM camera counted). Find the 17 faces in the webcam image (vision/webcam_find.py) and, unless dry_run,
    store them as today's webcam points (session file; made from the guide-A numbers if there
    is none today). (points or None, text)."""
    from vision import face_geometry as fg
    from vision import webcam_find as wf
    try:
        pts, rep = wf.find_faces(img, n=n)
    except wf.FindError as exc:
        return None, "webcam: %s" % exc
    try:
        geo = fg.build([img], pts, cfg.get("tiles.width_mm", float),
                       cfg.get("layout.pitch_mm", float))
    except fg.GeometryError as exc:
        return None, "webcam: faces found but their edges not (%s)" % exc
    text = ("webcam: %d faces found (%d of %d seams, fit %.2f px, %s)"
            % (n, rep["seams_found"], n - 1, rep["resid_px"], rep["found_by"]))
    if dry_run:
        return pts, text + "; dry run: session file not changed"
    try:
        data = sl.load(session_path, require_today=True)
    except sl.SessionError:
        data = sl.method_b_layout(cfg)
    data["webcam"] = {"image": os.path.relpath(os.path.abspath(image_path), sl.ROOT),
                      "date": data["date"], "size_px": [img.shape[1], img.shape[0]],
                      "pos1_side": "left", "method": "auto_faces",
                      "points_px": [[round(u, 1), round(v, 1)] for u, v in pts],
                      "face_geometry": geo.as_dict(), "find_report": {
                          k: (v if not isinstance(v, (np.floating,)) else float(v))
                          for k, v in rep.items() if k in ("seams_found", "resid_px",
                                                           "found_by")}}
    sl.save(data, session_path)
    return pts, text + "; saved in %s" % os.path.relpath(session_path, sl.ROOT)


def draw_webcam(img: np.ndarray, pts, ok: bool) -> np.ndarray:
    out = img.copy()
    if pts:
        step = (pts[-1][0] - pts[0][0]) / 16.0
        for k, (u, v) in enumerate(pts, 1):
            x0, x1 = int(u - step / 2), int(u + step / 2)
            cv2.rectangle(out, (x0, int(v - 0.65 * step)), (x1, int(v + 0.65 * step)),
                          (0, 200, 0), 2)
            cv2.putText(out, str(k), (int(u) - 10, int(v - 0.75 * step)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    cv2.putText(out, "PASS" if ok else "FAIL", (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.8,
                (0, 180, 0) if ok else (0, 0, 255), 4)
    return out


def tm_source(cfg: Config, driver):
    """TM-camera frames for the top view: vision.center_camera.source (topic / file) on any
    driver with spin() (and image_source() for "topic")."""
    from vision.center_camera import LatestFile
    kind = cfg.get("vision.center_camera.source", str)
    if kind == "topic":
        return driver.image_source(cfg.get("vision.center_camera.ros_topic", str))
    return LatestFile(cfg.get("vision.center_camera.image_file", str), driver.spin)


def last_top_image(folder: Optional[str] = None) -> str:
    """The newest raw top-view image of today saved when a look passed (setup / place):
    data/lab_MMDD/camera/top_ok_*.png. Used by the dry runs (--top-image last)."""
    import glob as _glob
    folder = folder or os.path.join(sl.data_dir(), "camera")
    hits = sorted(_glob.glob(os.path.join(folder, "top_ok_*.png")), key=os.path.getmtime)
    if not hits:
        raise CameraStop("no top_ok_*.png in %s yet: run python3 tools/row_cam.py place "
                         "first (it saves the image of the placed row)" % folder)
    return hits[-1]


def save_top_ok(img, folder: Optional[str] = None) -> str:
    """Raw image of a look that passed (never overwrites)."""
    folder = folder or os.path.join(sl.data_dir(), "camera")
    os.makedirs(folder, exist_ok=True)
    stem = os.path.join(folder, "top_ok_%s" % time.strftime("%H%M%S"))
    path, k = stem + ".png", 1
    while os.path.exists(path):
        k += 1
        path = "%s_%d.png" % (stem, k)
    cv2.imwrite(path, img)
    return path
