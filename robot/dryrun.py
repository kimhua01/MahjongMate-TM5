"""Dry run of the robot actions: prints the exact TM scripts, moves nothing.

  .venv/bin/python -m robot.dryrun discard 9            (robot.discard_mode: pick or push)
  .venv/bin/python -m robot.dryrun discard 9 --mode push
  .venv/bin/python -m robot.dryrun discard 9 --spot 1 --offset 2.5
  .venv/bin/python -m robot.dryrun pong 3 4
  .venv/bin/python -m robot.dryrun nod
  .venv/bin/python -m robot.dryrun reveal              (all 17 positions)
  options: --config PATH  (default config/dryrun_example.json, FAKE values)
           --wait-mode arrive|fixed|tag  (override robot.wait_mode, for time estimates)
           --quiet        (only the summary)
Positions are 1..17 (tape marks on the table).
"""
from __future__ import annotations

import argparse
import os
import sys

from common.config import Config, ConfigError
from .actions import Actions, CheckNeeded
from .arm import FakeArm, SafetyError

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CONFIG = os.path.join(HERE, "config", "dryrun_example.json")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["discard", "pong", "chow", "nod", "reveal", "photo"])
    ap.add_argument("positions", nargs="*", type=int)
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--wait-mode", choices=["arrive", "fixed", "tag"])
    ap.add_argument("--mode", choices=["pick", "push"], help="override robot.discard_mode")
    ap.add_argument("--spot", type=int, default=0, help="release spot index (pick)")
    ap.add_argument("--offset", type=float, default=0.0, help="webcam offset along the row, mm")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    try:
        cfg = Config.load(args.config)
        if args.wait_mode:
            cfg._data["robot"]["wait_mode"] = args.wait_mode
        if args.mode:
            cfg._data["robot"]["discard_mode"] = args.mode
        arm = FakeArm(cfg, echo=not args.quiet)
        act = Actions(arm, cfg)
        if cfg.get("robot.dry_run_only", bool):
            print("NOTE: %s has FAKE values (dry_run_only = true)" % args.config)
        act.go_photo()
        start_lines, start_t = len(arm.log), arm.sim_time_s
        if args.action == "photo":
            arm.trigger_photo()
        elif args.action == "nod":
            act.nod()
        elif args.action == "reveal":
            act.reveal(args.positions or list(range(1, act.n_pos + 1)))
        elif args.action == "discard":
            if len(args.positions) != 1:
                ap.error("discard needs 1 position")
            pos = args.positions[0]
            if act.mode == "pick":
                act.pick_discard(pos, args.spot, args.offset)
            else:
                act.push([pos], {pos: args.offset})
        else:
            if len(args.positions) != 2:
                ap.error("%s needs 2 positions" % args.action)
            act.push(args.positions)
    except (ConfigError, SafetyError, CheckNeeded, ValueError) as exc:
        print("STOP: %s" % exc, file=sys.stderr)
        return 1
    label = args.action + (" (%s)" % act.mode if args.action == "discard" else "")
    print("%s [%s]: %d commands, about %.1f s (after reaching the photo pose)"
          % (label, arm.wait_mode, len(arm.log) - start_lines, arm.sim_time_s - start_t))
    return 0


if __name__ == "__main__":
    sys.exit(main())
