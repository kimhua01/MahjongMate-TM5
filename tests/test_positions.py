"""robot/positions.py: one interface for the 17 table positions (session layout now, part C later)."""
import json
import math

import pytest

from common import session_layout as sl
from common.config import Config, ConfigError
from robot import dryrun
from robot.actions import Actions
from robot.arm import FakeArm
from robot.positions import FixedPositions, PositionError, SessionLayoutPositions

T1, T17 = [455.26, 665.0], [50.26, 260.0]
with open(dryrun.DEFAULT_CONFIG, encoding="utf-8") as fp:
    BASE = json.load(fp)


def test_session_positions_are_the_taught_row_and_refuse_an_old_file(tmp_path, monkeypatch):
    monkeypatch.setattr(sl, "DATA_ROOT", str(tmp_path / "data"))
    path = str(tmp_path / "s.json")
    sl.save(sl.new_layout(T1, T17, sl.SPACED_PITCH_MM, date="2026-11-26"), path, keep_copy=False)
    with pytest.raises(sl.SessionError):
        SessionLayoutPositions(path)                         # real runs: today only
    p = SessionLayoutPositions(path, require_today=False)
    assert p.xy()[0] == pytest.approx(tuple(T1)) and p.xy()[-1] == pytest.approx(tuple(T17))
    assert p.pitch_mm() == pytest.approx(405 * 2 ** 0.5 / 16)      # 35.797 mm
    assert "2026-11-26" in p.source and p.webcam_points() is None


def test_fixed_positions_check_count_order_and_numbers():
    pts = [[100 + 30 * k, 400.0] for k in range(17)]
    assert FixedPositions(pts).min_spacing_mm() == pytest.approx(30.0)
    with pytest.raises(PositionError):
        FixedPositions(pts[:16])
    with pytest.raises(PositionError):
        FixedPositions(pts[::-1][:1] + pts[1:])               # position 1 out of order
    with pytest.raises(PositionError):
        FixedPositions(pts[:5] + [[math.nan, 1.0]] + pts[6:])


def test_actions_from_the_session_source_match_the_old_config_path():
    """Same scripts whether the row comes from layout.tile1_xy/tile17_xy or the interface."""
    cfg = Config(BASE, "example")
    a1 = FakeArm(cfg, echo=False)
    Actions(a1, cfg).pick_discard(9, 1)
    pos = SessionLayoutPositions(data=sl.new_layout(T1, T17, sl.SPACED_PITCH_MM, date="2026-12-01"))
    d = json.loads(json.dumps(BASE))
    del d["layout"]["tile1_xy"], d["layout"]["tile17_xy"]      # not needed with a source
    cfg2 = Config(d, "example without row")
    a2 = FakeArm(cfg2, echo=False)
    act2 = Actions(a2, cfg2, positions=pos)
    act2.pick_discard(9, 1)
    assert a1.log == a2.log and act2.positions_source.startswith("session 2026-12-01")
    with pytest.raises(ConfigError):                           # no source and no row in config
        Actions(FakeArm(cfg2, echo=False), cfg2)


def test_part_c_points_replace_the_interpolation_without_other_changes():
    """A measured (not evenly spaced) position 9 is used exactly; offsets still move along the row."""
    pts = [list(p) for p in sl.positions(sl.new_layout(T1, T17, sl.SPACED_PITCH_MM, date="2026-12-01"))]
    pts[8] = [pts[8][0] + 1.5, pts[8][1] - 2.0]
    cfg = Config(BASE, "example")
    act = Actions(FakeArm(cfg, echo=False), cfg, positions=FixedPositions(pts, "TM camera"))
    assert act.centre_xy(9) == pytest.approx(tuple(pts[8]))
    x, y = act.centre_xy(9, 2.0)
    assert math.dist((x, y), pts[8]) == pytest.approx(2.0)
    assert act.positions_source == "TM camera"
