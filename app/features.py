"""What one run needs, taken from its scenario file (12/16 23:35).

On 12/15 the TM camera recognised the discards in a test tool, but app.main still asked for typed
ones. Since 12/17 every scenario file has a "needs" block and the start command alone gives the
right setup:

  "needs": {"center": "auto", "claims": true, "flowers": false, "reveal_level": "tested"}

  center        "auto" = the TM camera types the other seats' discards (app/auto_center.py);
                "typed" = a teammate types them
  claims        true = win / pong / chow / pass on other seats' discards
  flowers       true = the robot's flowers (game.flowers_enabled), needs the 8 flower templates
  meld_zones    (may be left out = false) true = the TM camera also reads the other seats' melds
                at their walls (vision/meld_zone.py); only with center "auto"
  free          (may be left out = false) true = free start (app/free_start.py): the webcam reads
                the 16 start tiles; the file's hand is only compared with what was read. Only for
                a file that starts at the normal game start (12/17, script_1221b)
  reveal_level  "tested" = the level stored by `tools/pick_test.py reveal-level` (a fault in a run
                sets it back to 0 by itself); 0 = the 12/15 motion; 1 / 2 only when that level is
                the stored one

`apply()` puts them into the config of this run only (no file changes); `preflight()` builds
everything that can be built without the arm. Both run before the YES prompt: what cannot be
turned on stops the program before anything moves. `banner()` = the lines for report.txt.
"""
from __future__ import annotations

import copy
from typing import List, Optional

from common.config import Config, ConfigError
from common.version import VERSION

CENTER = ("auto", "typed")
KEYS = ("center", "claims", "flowers", "reveal_level")
OPTIONAL = {"meld_zones": False, "free": False}   # S6 and script_1221 do not have them: off


class FeatureError(ValueError):
    """A needed feature cannot be turned on; nothing has moved."""


def from_script(script: Optional[dict]) -> dict:
    """The checked "needs" block ({} when the file has none: the config decides)."""
    needs = dict((script or {}).get("needs") or {})
    unknown = sorted(set(needs) - set(KEYS) - set(OPTIONAL))
    if unknown:
        raise FeatureError("needs: unknown feature %s (known: %s)" % (
            ", ".join(unknown), ", ".join(KEYS + tuple(OPTIONAL))))
    if needs and not set(KEYS) <= set(needs):
        raise FeatureError("needs: %s missing" % ", ".join(k for k in KEYS if k not in needs))
    if not needs:
        return {}
    needs = dict(OPTIONAL, **needs)
    if needs["center"] not in CENTER:
        raise FeatureError('needs.center must be "auto" or "typed", got %r' % needs["center"])
    for k in ("claims", "flowers", "meld_zones", "free"):
        if not isinstance(needs[k], bool):
            raise FeatureError("needs.%s must be true or false, got %r" % (k, needs[k]))
    if needs["meld_zones"] and needs["center"] != "auto":
        raise FeatureError('needs.meld_zones needs center "auto"')
    lv = needs["reveal_level"]
    if lv != "tested" and (isinstance(lv, bool) or not isinstance(lv, int) or lv < 0):
        raise FeatureError('needs.reveal_level must be "tested", 0, 1 or 2, got %r' % (lv,))
    return needs


def override(needs: dict, free: bool = False, no_free: bool = False,
             no_meld_zones: bool = False) -> tuple:
    """The fallback switches of the command line (12/17 17:06) over the file's needs:
    (needs, notes). `free` turns free start on (also without a needs block), `no_free` takes the
    hand from the file, `no_meld_zones` turns the meld zones off. notes = banner remarks."""
    if free and no_free:
        raise FeatureError("--free and --no-free together")
    needs, notes = dict(needs), {}
    if free and not needs.get("free"):
        needs["free"], notes["free"] = True, "--free"
    if no_free and needs.get("free"):
        needs["free"], notes["free"] = False, "--no-free: the hand comes from the file"
    if no_meld_zones:
        if needs.get("meld_zones"):
            notes["meld_zones"] = "--no-meld-zones"
        needs["meld_zones"] = False
    return needs, notes


def apply(cfg: Config, needs: dict, center: Optional[str] = None) -> Config:
    """The config of this run: `needs` (and the command-line `center`, the backup) over `cfg`."""
    d = copy.deepcopy(cfg._data)
    if "meld_zones" in needs or set(KEYS) <= set(needs):     # --no-meld-zones without a block
        d["vision"].setdefault("auto_center", {})["meld_zones"] = needs.get("meld_zones", False)
    if set(KEYS) <= set(needs):
        d["game"]["claims_enabled"] = needs["claims"]
        d["game"]["flowers_enabled"] = needs["flowers"]
        tested, want = cfg.get("push.reveal_level", int), needs["reveal_level"]
        if want not in ("tested", 0, tested):
            raise FeatureError("needs.reveal_level %d: the tested level is %d (python3 "
                               "tools/pick_test.py reveal-level %d)" % (want, tested, want))
        if want == 0:
            d["push"]["reveal_level"] = 0
    if needs.get("center") or center:
        d["game"]["center_input"] = "typed"          # auto = the camera types the lines
    return Config(d, cfg.source)


def center_of(needs: dict, flag: Optional[str]) -> Optional[str]:
    """"auto" | "typed" | None (= the config decides); the command line wins."""
    return flag or needs.get("center")


def preflight(cfg: Config, auto: bool, start: Optional[dict]):
    """Everything that can fail is built here, without an arm. Returns the discard detector
    (auto) or None."""
    from mahjong.game import GameState
    from robot.actions import PUSH_KEYS
    from vision.hand_row import hand_tile_reader
    claims = cfg.get("game.claims_enabled", bool)
    try:
        if claims:
            cfg.require(list(PUSH_KEYS) + ["nod.dz_mm", "nod.count"])
        hand_tile_reader(cfg)                        # 34 tiles, + 8 flowers when they are on
        if start is not None:
            GameState(start["row"], cfg.get("game.claim_window_s", float), start["draw_position"],
                      claims=claims, flowers=cfg.get("game.flowers_enabled", bool),
                      melds=start["melds"], visible=start["visible"],
                      after_claim=start["after_claim"])
        if not auto:
            return None
        if not claims or cfg.get("game.center_input", str) != "typed":
            raise ConfigError('center "auto" needs claims and game.center_input "typed"')
        cfg.require(["vision.center_camera.source", "vision.center_camera.ros_timeout_s",
                     "vision.auto_center.meld_zones", "game.chow_window_s"])
        from vision.tm_discard import DiscardDetector
        return DiscardDetector(cfg)
    except FeatureError:
        raise
    except Exception as exc:
        raise FeatureError("a needed feature cannot be turned on: %s: %s (nothing moved)"
                           % (type(exc).__name__, exc))


def banner(cfg: Config, name: str, auto: bool, row_source: str, free: bool = False,
           notes: Optional[dict] = None, compared: bool = False) -> List[str]:
    """`notes`: command-line switches that changed the file's needs (override()); `compared`:
    free start with a scenario file (its hand is compared with the read one)."""
    on = lambda b: "on" if b else "off"                                    # noqa: E731
    notes = notes or {}
    note = lambda k: " (%s)" % notes[k] if k in notes else ""             # noqa: E731
    free_text = ("on (the webcam reads the 16 start tiles%s)" % (
        "; checked against the file's hand" if compared else "") if free
        else "off (the hand comes from the file)" if "free" in notes else "off")
    claims = cfg.get("game.claims_enabled", bool)
    mode = ("auto (TM camera, typing x / a discard = backup)" if auto else
            cfg.get("game.center_input", str) if claims else "none")
    level = cfg.get("push.reveal_level", int) if cfg.has("push.reveal_level") else 0
    return ["==== MahjongMate %s ====" % VERSION,
            "scenario     : %s" % name,
            "center input : %s" % mode,
            "claims       : %s (win / pong window %g s, chow window %g s)"
            % (on(claims), cfg.get("game.claim_window_s", float),
               cfg.get("game.chow_window_s", float)),
            "flowers      : %s" % on(cfg.get("game.flowers_enabled", bool)),
            "meld zones   : %s%s" % (on(auto and cfg.get("vision.auto_center.meld_zones", bool)),
                                     note("meld_zones")),
            "free start   : %s%s" % (free_text, "" if "free" in notes and not free
                                     else note("free")),
            "reveal level : %d" % level,
            "tai          : %s" % on(cfg.get("scoring.enabled", bool)),
            "row source   : %s" % row_source,
            "=" * 40]
