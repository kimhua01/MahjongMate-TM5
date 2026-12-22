"""tools/log_summary.py (12/15) on a game log written by the table simulator."""
import glob
import os

from tools import log_summary
from tools.table_sim import TableSim

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_summary_of_a_simulated_game(capsys):
    sim = TableSim("1m 1m 5m 6m 2p 3p 4p 3s 3s 4s 5s 5s S N C C", speed_step=2)
    sim.draw("9s")
    sim.step()
    sim.take_away([13])
    sim.step()
    sim.type("9p A")
    sim.step()
    path = sim.loop.log.path
    sim.loop.log.close() if hasattr(sim.loop.log, "close") else None
    assert log_summary.main([path]) == 0
    out = capsys.readouterr().out
    assert "discard tile S position 13" in out and "ARM discard [13] done" in out
    assert "seen 9p from across -> pass" in out and "ARM nod" in out
    assert len(out.splitlines()) <= 25


def test_repeated_checks_are_one_line():
    ev = [dict(t=1.0 + k, source="game", event="error", msg="16 standing tiles, expected 14")
          for k in range(30)] + [dict(t=40.0, source="loop", event="end", phase="own_turn",
                                      status="CHECK")]
    lines = log_summary.summary(ev)
    assert len(lines) == 2 and lines[0].endswith("x30")


def test_the_1214_logs_if_present():
    for p in glob.glob(os.path.join(ROOT, "data", "lab_1214", "game_*.jsonl")):
        assert 3 <= len(log_summary.summary(log_summary.load(p))) <= 40


def test_largest_feedback_gap_line():
    ev = [dict(t=1.0, source="driver", event="arrived", seconds=1.7, max_gap_s=0.03),
          dict(t=2.0, source="driver", event="arrived", seconds=1.7, max_gap_s=0.12),
          dict(t=3.0, source="loop", event="action", kind="nod", positions=[], done=True)]
    out = "\n".join(log_summary.summary(ev))
    assert "largest FeedbackState gap in an arrival wait: 0.120 s" in out
