#!/usr/bin/env python3
"""Live check of the meld reader (vision/meld_zone.py) on real melds.

The teammates lay the tiles of one layout (00..09, each adds one thing to the one before) and
run one command. It takes two TM photos (Vision_DoJob(job1), as tools/pick_test.py snap), saves
them as data/lab_MMDD/camera/meld_NNa.png / meld_NNb.png, reads them at once and prints what it
read next to what lies there. It only looks: no motion script and no set_io is ever sent, and it
refuses unless the arm stands at robot.photo_pose.

  python3 tools/meld_check.py 00                the photos of layout 00 (walls only) = new series
  python3 tools/meld_check.py 01                ... then 01, 02, ... 09 in this order
  python3 tools/meld_check.py 03 --misplaced    the tiles of the last 03 were laid wrong: again,
                                                the earlier photos of 03 do not count
  python3 tools/meld_check.py result            the PASS / FAIL line again (09 prints it too)
  python3 tools/meld_check.py 03 --files a.png b.png      laptop: these images, no robot

As in the game, a photo is compared with the photo before the new tiles were laid, and the
meld must be three clearly read tiles side by side at one wall that make a pong or a chow. The
discard reader of the game (vision/tm_discard.py) looks at the same photos.

MELD ZONES PASS = all 10 layouts done and, over ALL photos that count:
  0 wrong tiles or seats, 0 melds / flowers read as a discard, 0 discards read as a meld; and
  at least 3 of the 4 plain melds (01-04) read right, 01 (對家 pong, as in game S6) among them;
  and the discard read right in both layouts that have one (06, 09).
A read counts as right only when both photos give it (the game's rule); a wrong read counts
from one photo. "Not read" in 07 (1 cm off the wall) and 08 (middle tile sideways) is no fault:
the game then adds nothing. Standard library + numpy + cv2; every run is saved as JSON.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import sys
import time
from typing import Dict, List, NamedTuple, Optional, Tuple

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from common import session_layout as sl  # noqa: E402
from common.config import DEFAULT_PATH, Config, ConfigError  # noqa: E402
from mahjong.tiles import tile_index, tile_name, tile_name_zh  # noqa: E402
from vision.meld_zone import is_meld, read_meld  # noqa: E402
from vision.tm_discard import SEATS, DiscardDetector, new_light  # noqa: E402

SEAT_ZH = {"left": "上家", "across": "對家", "right": "下家"}
MIN_MELDS = 3                          # of PLAIN
MIN_WALL_CM2 = 30.0                    # a wall in view (12/15: 上家 76-85, 對家 506+, 下家 166+)
POSE_TOL = 0.5                         # mm / deg, as vision/center_camera.CenterCamera.grab
Read = Tuple[str, List[str]]           # (seat, tiles)


class Layout(NamedTuple):
    lay: str                           # what the teammates lay (one new thing)
    meld: Optional[Read]               # the new meld the reader should see
    discard: Optional[Read]
    undo: Optional[int] = None         # compare with a table where the meld of layout N is gone


LAYOUTS = [
    Layout("只有三家的牌牆，桌子中間是空的", None, None),
    Layout("對家碰 中中中，貼著它的牌牆", ("across", ["C", "C", "C"]), None),
    Layout("加上家吃 四萬五萬六萬，貼著它的牌牆", ("left", ["4m", "5m", "6m"]), None),
    Layout("加下家碰 五條 ×3，貼著它的牌牆", ("right", ["5s", "5s", "5s"]), None),
    Layout("加對家的第二個牌組：吃 一筒二筒三筒，放在第一個牌組旁邊",
           ("across", ["1p", "2p", "3p"]), None),
    Layout("加上家的一張花牌，放在它的牌組旁邊", None, None),
    Layout("加一張打出的 東，放在對家的區域，離牌組 3 cm", None, ("across", ["E"])),
    Layout("把對家的第一個牌組（中中中）離牆移開 1 cm", ("across", ["C", "C", "C"]), None, undo=1),
    Layout("把下家碰牌的中間那一張轉成橫的", ("right", ["5s", "5s", "5s"]), None, undo=3),
    Layout("把所有牌組和花牌拿走，只留下打出的 東", None, ("across", ["E"])),
]
PLAIN, DISCARDS, HARD = (1, 2, 3, 4), (6, 9), (7, 8)
KINDS = {"wrong": "讀錯", "meld_as_discard": "牌組當成丟牌", "discard_as_meld": "丟牌當成牌組"}


class Stop(Exception):
    """Nothing is saved or counted; the message says what to do."""


def text(r: Optional[Read], none: str) -> str:
    if r is None:
        return none
    return "%s %s" % (SEAT_ZH.get(r[0], r[0]), " ".join(
        "%s(%s)" % (tile_name_zh(tile_index(t)), t) for t in r[1]))


# ---- reading (pure: images in, result out) -------------------------------------------------
def walls_in_view(det: DiscardDetector) -> Dict[str, float]:
    """cm2 of wall (with its margin) in each seat's sector."""
    ys, xs = np.nonzero(det.walls[::8, ::8])
    if not len(xs):
        return {s: 0.0 for s in SEATS}
    a = det.geo.angles(det.geo.to_robot(np.stack([xs * 8, ys * 8], 1)))
    cm2 = (8 * det.geo.m.mm_per_px() / 10.0) ** 2
    return {s: float((((a >= lo) & (a < hi)) | (a + 360 < hi)).sum() * cm2)
            for s, (lo, hi) in SEATS.items()}


def before_image(n: int, photos: Dict[int, np.ndarray]) -> np.ndarray:
    """The table before the new thing of layout n. 07 and 08 move a meld that lies there already:
    its place gets the empty table of layout 00 back, so the moved meld is new again."""
    if n == 9:
        return photos[0]
    base = photos[max(n - 1, 0)]
    k = LAYOUTS[n].undo
    if k is not None:
        area = cv2.dilate(new_light(photos[k - 1], photos[k]),
                          np.ones((5, 5), np.uint8)) > 0        # 2 px: not the meld beside it
        base = base.copy()
        base[area] = photos[0][area]
    return base


def look(det: DiscardDetector, base, frame) -> dict:
    """What the game's two readers see in one photo."""
    _, info = read_meld(base, frame, det, -1)          # -1: no taken tile, only the three reads
    meld, why = None, info["reason"]
    if info["labels"] and why != "a tile is not read clearly":
        meld = (info["seat"], sorted(info["labels"]))
        why = "ok" if is_meld(meld[1]) else "the three tiles are no pong or chow"
    d = det.check(base, frame)
    disc = (d["seat"], [tile_name(d["label"])]) if d.get("accepted") else None
    return dict(meld=None if meld is None else (meld[0], [tile_name(t) for t in meld[1]]),
                meld_why=why, scores=info["scores"], discard=disc,
                discard_why=" / ".join(str(x) for x in (d.get("reason"), d.get("seat_check"))
                                       if x and x != "ok"))


def judge(n: int, looks: List[dict]) -> dict:
    """The looks of one layout against what lies there. Errors count from a single photo."""
    L, errors = LAYOUTS[n], []
    same = lambda got, want: got is not None and got[0] == want[0] and (      # noqa: E731
        sorted(got[1]) == sorted(want[1]))
    for k, v in zip("ab", looks):
        for what, got, want, kind in (("meld", v["meld"], L.meld, "discard_as_meld"),
                                      ("discard", v["discard"], L.discard, "meld_as_discard")):
            if got is not None and (want is None or not same(got, want)):
                errors.append(dict(photo=k, kind="wrong" if want else kind, what=what,
                                   read=text(got, "-")))
    right = all((L.meld is None or same(v["meld"], L.meld))
                and (L.discard is None or same(v["discard"], L.discard)) for v in looks)
    return dict(errors=errors, right=right and not errors)


def verdict(rows: List[dict]) -> Tuple[bool, str]:
    """rows = the records of one series (see `series`)."""
    done = {r["layout"]: r for r in rows if not r.get("void")}             # the last one counts
    n = {k: sum(e["kind"] == k for r in rows if not r.get("void") for e in r["errors"])
         for k in KINDS}
    melds = [k for k in PLAIN if k in done and done[k]["right"]]
    discs = [k for k in DISCARDS if k in done and done[k]["right"]]
    missing = [k for k in range(len(LAYOUTS)) if k not in done]
    ok = (not missing and not any(n.values()) and len(melds) >= MIN_MELDS and 1 in melds
          and len(discs) == len(DISCARDS))
    s = "MELD ZONES %s: %s；牌組讀對 %d / %d（要 %d 個以上，而且要有 01）；丟牌讀對 %d / %d" % (
        "PASS" if ok else "FAIL", "，".join("%s %d" % (KINDS[k], n[k]) for k in KINDS),
        len(melds), len(PLAIN), MIN_MELDS, len(discs), len(DISCARDS))
    if len(melds) >= MIN_MELDS and 1 not in melds:
        s += "；01 沒有讀對"
    if missing:
        s += "；還沒做：" + " ".join("%02d" % k for k in missing)
    return ok, s


# ---- the records of today --------------------------------------------------------------------
def series(folder: str) -> List[dict]:
    """The records since the last layout 00, oldest first; `void` = laid wrong (--misplaced)."""
    rows = []
    for p in glob.glob(os.path.join(folder, "meld_check_*.json")):
        with open(p, encoding="utf-8") as fp:
            rows.append(dict(json.load(fp), path=p))
    rows.sort(key=lambda r: r["time"])
    starts = [i for i, r in enumerate(rows) if r["layout"] == 0]
    rows = rows[starts[-1]:] if starts else []
    for i, r in enumerate(rows):
        if r["misplaced_before"]:
            for q in rows[:i]:
                q["void"] = q.get("void") or q["layout"] == r["layout"]
    return rows


def photo_names(folder: str, n: int) -> List[str]:
    """camera/meld_NNa.png, ...b.png; a repeated layout: meld_NNa2.png, ... (never overwritten)."""
    k = 1
    while True:
        out = [os.path.join(folder, "camera", "meld_%02d%s%s.png" % (n, c, "" if k == 1 else k))
               for c in "ab"]
        if not any(os.path.exists(p) for p in out):
            return out
        k += 1


def check_order(n: int, rows: List[dict]) -> None:
    last = rows[-1]["layout"] if rows else None
    if n and last is None:
        raise Stop("先做擺法 00（只有牌牆）：python3 tools/meld_check.py 00")
    if n and n not in (last, last + 1):
        raise Stop("上一個做的是擺法 %02d，接下來是 %s。牌不見了或順序亂了：從擺法 00 重新開始"
                   % (last, "%02d" % (last + 1) if last + 1 < len(LAYOUTS) else "看結果"))


# ---- the two photos --------------------------------------------------------------------------
def check_pose(state: Optional[dict], photo_pose) -> None:
    from robot.feedback import pose_error, tool_pose_mm_deg
    pose = tool_pose_mm_deg(state)
    if pose is None:
        raise Stop("看不到手臂的位置（TM driver 沒有回報）：請看終端機 1")
    d, a = pose_error(photo_pose, pose)
    if d > POSE_TOL or a > POSE_TOL:
        raise Stop("手臂不在拍照姿勢（差 %.1f mm、%.1f 度）。請用這個指令移過去（會動手臂，先看 "
                   "TMflow 的 Z 是不是 210 以上）：\n  python3 tools/pick_test.py move %s"
                   % (d, a, " ".join("%.2f" % v for v in photo_pose)))


def take_photos(cfg: Config, paths: List[str], image_dir: str, timeout: float) -> None:
    """Two new TM photos. The only script sent is Vision_DoJob(job1)."""
    from robot import feedback as fb
    from tools.pick_test import wait_new_file
    from tools.t1_8_queuetag import Recorder, Ros

    class Quiet(Recorder):
        def __call__(self, kind, **data):
            self.events.append(dict(event=kind, **data))
    ros = Ros(Quiet("meld_check"), 5.0)
    try:
        watch = fb.make_watch(ros.node, ros.topics, cfg.get("robot.feedback_topic", str))
        end = time.time() + cfg.get("robot.feedback_wait_s", float)
        while watch is not None and watch.msg is None and time.time() < end:
            ros.spin(0.1)
        check_pose(None if watch is None else watch.latest(),
                   cfg.get_vector("robot.photo_pose", 6))
        src = os.path.join(image_dir, "latest.png")
        os.makedirs(os.path.dirname(paths[0]), exist_ok=True)
        for p in paths:
            t0 = time.time()
            ros.send("Vision_DoJob(job1)")
            if wait_new_file(src, t0, timeout, ros.spin) is None:
                raise Stop("%.0f 秒內沒有新的 latest.png：請看終端機 4、5" % timeout)
            shutil.copyfile(src, p)
            print("存了 %s" % os.path.relpath(p, HERE))
    finally:
        ros.close()


def imread(path: str):
    img = cv2.imread(path)
    if img is None:
        raise Stop("讀不到影像 %s" % path)
    return img


# ---- commands --------------------------------------------------------------------------------
def load_cfg(args) -> Config:
    return sl.merged_config(Config.load(args.config), None, sl.load_lab_values(args.lab_values))


def run_layout(args, n: int, det: Optional[DiscardDetector] = None) -> int:
    folder, L = sl.data_dir(), LAYOUTS[n]
    rows = series(folder)
    if n:
        check_order(n, rows)
    if args.misplaced and not (rows and rows[-1]["layout"] == n):
        raise Stop("--misplaced 只能用在剛剛做的那個擺法")
    cfg = load_cfg(args)
    det = det or DiscardDetector(cfg)
    print("擺法 %02d：%s" % (n, L.lay))
    paths = args.files or photo_names(folder, n)
    if not args.files:
        take_photos(cfg, paths, args.image_dir, args.timeout)
    images = [imread(p) for p in paths]
    photos = {r["layout"]: imread(r["photos"][-1]) for r in rows if r["layout"] < n
              and not r.get("void")} if n else {0: images[0]}
    det.set_first_baseline(photos[0])
    if n == 0:
        gone = [SEAT_ZH[s] for s, v in walls_in_view(det).items() if v < MIN_WALL_CM2]
        if gone:
            raise Stop("照片裡看不到 %s 的牌牆：請把三家的牌牆擺好，再做一次擺法 00"
                       % "、".join(gone))
    base = before_image(n, photos)
    looks = [look(det, base, f) for f in (images if n else images[-1:])]
    res = judge(n, looks)
    rec = dict(tool="meld_check", layout=n, time=time.time(), at=time.strftime("%H:%M:%S"),
               lay=L.lay, expected=dict(meld=L.meld, discard=L.discard),
               photos=[os.path.abspath(p) for p in paths], misplaced_before=args.misplaced,
               looks=looks, calib_id=det.geo.calib_id, **res)
    sl.write_new(os.path.join(folder, "meld_check_%02d" % n), rec)
    report(n, looks, res)
    if n + 1 < len(LAYOUTS):
        print("下一個是擺法 %02d：%s" % (n + 1, LAYOUTS[n + 1].lay))
        return 0
    return result(folder)


def report(n: int, looks: List[dict], res: dict) -> None:
    L = LAYOUTS[n]
    print("  桌上應該是：牌組 %s｜丟牌 %s" % (text(L.meld, "沒有新的"), text(L.discard, "沒有新的")))
    for k, v in zip("ab" if len(looks) == 2 else "b", looks):
        print("  照片 %s 讀到：牌組 %s｜丟牌 %s" % (k, text(v["meld"], "沒有"),
                                            text(v["discard"], "沒有")))
        if L.meld and v["meld"] is None:
            print("      牌組沒讀到的原因：%s" % v["meld_why"])
        if L.discard and v["discard"] is None:
            print("      丟牌沒讀到的原因：%s" % v["discard_why"])
    for e in res["errors"]:
        print("  照片 %s %s：%s" % (e["photo"], KINDS[e["kind"]], e["read"]))
    print("擺法 %02d 結果：%s" % (n, "OK" if res["right"] else "讀錯" if res["errors"] else
                              "沒讀到（這個擺法沒讀到沒關係）" if n in HARD else "沒讀到"))


def result(folder: str) -> int:
    ok, line = verdict(series(folder))
    print("\n" + line)
    return 0 if ok else 3


def main(argv=None, det: Optional[DiscardDetector] = None) -> int:
    from tools.pick_test import IMAGE_DIR
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["%02d" % k for k in range(len(LAYOUTS))] + ["result"])
    ap.add_argument("--misplaced", action="store_true")
    ap.add_argument("--files", nargs=2, metavar=("A", "B"), help="laptop: read these images")
    ap.add_argument("--config", default=DEFAULT_PATH)
    ap.add_argument("--lab-values", default=sl.LAB_VALUES_PATH)
    ap.add_argument("--image-dir", default=IMAGE_DIR)
    ap.add_argument("--timeout", type=float, default=15.0)
    args = ap.parse_args(argv)
    try:
        if args.what == "result":
            return result(sl.data_dir())
        return run_layout(args, int(args.what), det)
    except (Stop, ConfigError, sl.SessionError, ValueError, RuntimeError, OSError) as exc:
        print("STOP（沒有算進結果，手臂沒有動）：%s" % exc, file=sys.stderr)
    except KeyboardInterrupt:
        print("stopped with Ctrl+C")
    return 1


if __name__ == "__main__":
    sys.exit(main())
