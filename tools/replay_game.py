#!/usr/bin/env python3
"""Replay the webcam observations of logged games through today's game engine (offline).

  python3 tools/replay_game.py data/lab_1215/game_130420.jsonl [more logs]

Every logged observation (standing tiles, reads, zones) goes through the same steps as in a
real run: the slot filter of vision/perception.py (closed slots, flat tiles seen through an
empty slot), the two-image agreement, mahjong/game.py. After an action of the game the replay
jumps to the first observation after the same action in the log (the arm needed that time). So
it shows which CHECKs of that day are gone and whether the decisions are still the same.

Limits: a log has reads only at the positions that were asked then, and no bottom-rim value
(new on 12/16). The rim is measured on the saved webcam image of the observation; an
observation without an image takes the value of the same slot in the nearest image within
10 s; without any it counts as standing (listed as "rim unknown"). Nothing moves, no file
is written.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from app import start_state  # noqa: E402
from common.config import DEFAULT_PATH, Config  # noqa: E402
from mahjong.game import GameState, Phase, Snapshot  # noqa: E402
from mahjong.tiles import tile_index  # noqa: E402
from vision.hand_row import RowResult  # noqa: E402
from vision.perception import row_filter  # noqa: E402

DECISIONS = ("draw", "discard_seen", "discard", "chow", "pong", "win", "claim_cancelled",
             "discard_confirmed")
NEAR_S = 10.0


def load(path):
    with open(path, encoding="utf-8") as fp:
        return [json.loads(ln) for ln in fp]


def start_of(entries):
    """GameState arguments from the start file named in the log (its row as logged)."""
    e = next(x for x in entries if x.get("event") == "start_state")
    _, st = start_state.load(os.path.join(HERE, e["file"]))
    return st


class Rims:
    """Bottom-rim values of the saved webcam images of one log."""

    def __init__(self, path, entries, cfg):
        self.known, self.unknown = [], set()           # (t, {slot: rim})
        folder = os.path.join(os.path.dirname(path), "webcam")
        read = None
        obs = []
        for e in entries:
            if e.get("event") == "observation":
                obs.append(e)
            files = e.get("saved") or ([e["webcam_image"]] if e.get("webcam_image") else [])
            for f in files:
                f = os.path.join(folder, os.path.basename(f))
                if not os.path.exists(f) or not obs:
                    continue
                m = re.search(r"check_.*_(\d+)\.jpg$", f)
                o = obs[-1]
                if m:
                    back = [x for x in obs[-8:] if x["n"] == int(m.group(1))]
                    o = back[-1] if back else o
                read = read or self._reader(path, cfg)
                if read is not None:
                    self.known.append((o["t"], read(f)))

    @staticmethod
    def _reader(path, cfg):
        """Reader with the newest session file of that day saved before the game."""
        from vision.face_geometry import FaceGeometry
        from vision.hand_row import HandRowReader
        import cv2
        t = re.search(r"_(\d{6})", os.path.basename(path)).group(1)
        files = [f for f in sorted(glob.glob(os.path.join(os.path.dirname(path),
                                                          "session_layout_*.json")))
                 if re.search(r"_(\d{6})\.json", f).group(1) <= t]
        if not files:
            return None
        with open(files[-1], encoding="utf-8") as fp:
            w = json.load(fp)["webcam"]
        rd = HandRowReader(cfg, w["points_px"], w["size_px"],
                           [cfg.get("layout.pitch_mm", float)] * 16, None,
                           FaceGeometry.from_dict(w["face_geometry"]))
        return lambda f: rd.read(cv2.imread(f)).rim

    def at(self, t, slots):
        out = {}
        for p in slots:
            near = [(abs(t - tk), r[p]) for tk, r in self.known if p in r and abs(t - tk) <= NEAR_S]
            if near:
                out[p] = min(near)[1]
            else:
                self.unknown.add(p)
        return out


def replay(path, cfg=None):
    cfg = cfg or Config.load(DEFAULT_PATH)
    entries = load(path)
    st = start_of(entries)
    g = GameState(st["row"], cfg.get("game.claim_window_s", float), st["draw_position"],
                  flowers=True, melds=st["melds"], visible=st["visible"],
                  after_claim=st["after_claim"])
    rims = Rims(path, entries, cfg)
    min_rim = cfg.get("vision.hand_camera.occ_new_min_rim", float)
    t_start = next(x["t"] for x in entries if x.get("event") == "start_state")
    obs = [e for e in entries if e.get("event") == "observation" and e["t"] >= t_start]
    acts = [e for e in entries if e.get("event") == "action"]
    checks, events, notes, dropped = [], [], [], {}
    i, prev, last_kind = 0, None, None
    while i < len(obs) and g.phase != Phase.GAME_OVER:
        o = obs[i]
        i += 1
        if o["n"] == 1:
            prev = None
        empty = [p for p in o["standing"] if p not in g.occupied() and p not in g.closed]
        row = RowResult(standing=list(o["standing"]), rim=rims.at(o["t"], empty))
        row, drop = row_filter(row, sorted(g.closed), g.occupied(), min_rim)
        for k, v in drop.items():
            dropped.setdefault(k, set()).update(v)
        reads = {int(p): tile_index(t) for p, t in o["reads"].items() if int(p) in row.standing
                 and int(p) in g.read_positions()}
        probs = [q for q in o["problems"] if not re.match(r"position (\d+):", q)
                 or int(re.match(r"position (\d+):", q).group(1)) in row.standing]
        if probs:
            prev = None
            if o["n"] == cfg.get("perception.max_images", int):
                checks.append((o["t"], probs[0]))
            continue
        zones = {z: (c, None if t is None else tile_index(t)) for z, (c, t) in o["zones"].items()}
        key = (row.standing, reads, zones)
        if key != prev:
            prev = key
            continue
        cmds = g.update(Snapshot(row.standing, reads, zones), o["t"])
        for e in g.events:
            if e["event"] in DECISIONS:
                events.append((o["t"], e))
            elif e["event"] == "error":
                checks.append((o["t"], e["msg"]))
        g.events.clear()
        prev = None
        for c in cmds:
            hit = [a for a in acts if a["kind"] == c.kind and a["positions"] == c.positions
                   and a["t"] >= o["t"] - 0.5]
            last_kind = c.kind
            if not hit:
                notes.append("%.1f: %s %s is not in the log (the old program never got there)"
                             % (o["t"], c.kind, c.positions))
                return dict(game=g, events=events, checks=checks, notes=notes, dropped=dropped,
                            entries=entries, unknown=rims.unknown)
            acts.remove(hit[0])
            while i < len(obs) and obs[i]["t"] < hit[0]["t"]:
                i += 1
    return dict(game=g, events=events, checks=checks, notes=notes, dropped=dropped,
                entries=entries, unknown=rims.unknown)


def brief(e):
    keys = ("seat", "tile", "decision", "position", "positions", "claim")
    return "%s %s" % (e["event"], " ".join("%s" % (e[k],) for k in keys if k in e))


def logged(entries):
    ev = [e for e in entries if e.get("source") == "game" and e.get("event") in DECISIONS]
    ck = [(e["t"], e["msg"]) for e in entries if e.get("source") == "game"
          and e.get("event") == "error"]
    ck += [(e["t"], "; ".join(e["problems"])) for e in entries if e.get("event") == "no_snapshot"]
    return ev, sorted(ck)


def report(path, cfg=None) -> dict:
    r = replay(path, cfg)
    old, ock = logged(r["entries"])
    a, b = [brief(e) for e in old], [brief(e) for _, e in r["events"]]
    same = 0
    while same < min(len(a), len(b)) and a[same] == b[same]:
        same += 1
    print("== %s" % os.path.basename(path))
    print("   CHECKs: log %d -> replay %d | decisions: log %d, replay %d, the first %d are the same"
          % (len(ock), len(r["checks"]), len(a), len(b), same))
    for name, lst in (("log", ock), ("replay", r["checks"])):
        kinds = {}
        for t, m in lst:
            kinds.setdefault(m, []).append(t)
        for m, ts in kinds.items():
            print("     %-6s %2dx %s: %s" % (name, len(ts), "%.0f-%.0f s" % (ts[0], ts[-1]), m[:150]))
    for k, v in r["dropped"].items():
        print("   dropped %s: slots %s" % (k, sorted(v)))
    if r["unknown"]:
        print("   rim unknown (no image near): slots %s" % sorted(r["unknown"]))
    for x in a[same:]:
        print("     log only    : %s" % x)
    for x in b[same:]:
        print("     replay only : %s" % x)
    for n in r["notes"]:
        print("   %s" % n)
    return dict(checks_log=len(ock), checks_new=len(r["checks"]), log=a, new=b, same=same)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="+")
    cfg = Config.load(DEFAULT_PATH)
    for p in ap.parse_args(argv).logs:
        report(p, cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
