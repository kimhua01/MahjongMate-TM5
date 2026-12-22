"""12/16: the logged 12/15 games through today's engine (tools/replay_game.py)."""
import os

import pytest

from tools.replay_game import HERE, report

LAB = os.path.join(HERE, "data", "lab_1215")


def run(name):
    return report(os.path.join(LAB, "game_%s.jsonl" % name))


@pytest.mark.parametrize("name", ["221002", "104209", "110542"])
def test_good_games_decide_the_same(name):
    r = run(name)
    assert r["log"] == r["new"] and r["checks_log"] == r["checks_new"] == 0


@pytest.mark.parametrize("name, old", [("130420", 3), ("163226", 13), ("110815", 6)])
def test_the_checks_for_flat_tiles_are_gone(name, old):
    r = run(name)
    assert (r["checks_log"], r["checks_new"]) == (old, 0)
    assert r["same"] == len(r["log"])


def test_melds_seen_through_the_closed_slots():
    """game_212926: extra [14, 15, 16]. The 2 CHECKs left are real (hands in the row)."""
    r = run("212926")
    assert (r["checks_log"], r["checks_new"]) == (10, 2)


@pytest.mark.skipif(not os.path.isdir(os.path.join(LAB, "webcam")), reason="lab images not here")
def test_flat_tile_read_as_a_new_1m_is_not_a_draw():
    r = run("105028")
    assert r["checks_new"] == 0 and r["log"][r["same"]] == "draw 1m 14"
    assert not any(x.startswith("draw") for x in r["new"])
