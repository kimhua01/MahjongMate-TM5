"""Which seat's discard zone is a center-area point in? (11/30)

layout.center_zones: zone name -> convex polygon [[x, y], ...] in the robot base frame.
layout.zone_seats:   zone name -> seat ("left" 上家, "across" 對家, "right" 下家, "robot").
The seat names are the ones mahjong.game uses for Snapshot.zones, so a one-line
change in zone_seats moves a seat to another zone. The TM-camera pixel -> robot
XY mapping comes from the calibration; this module only does the lookup.
"""
from __future__ import annotations

from collections import Counter
from typing import Dict, Iterable, List, Optional, Tuple

from common.config import Config, ConfigError
from mahjong.game import ZONES
from robot.arm import convex_polygon, inside_polygon

Point = Tuple[float, float]


class CenterZones:
    def __init__(self, cfg: Config):
        zones = {k: v for k, v in cfg.get("layout.center_zones", dict).items()
                 if not k.startswith("_")}
        seats = {k: v for k, v in cfg.get("layout.zone_seats", dict).items()
                 if not k.startswith("_")}
        if set(seats) != set(zones):
            raise ConfigError("layout.zone_seats must name every zone of layout.center_zones "
                              "once: zones %s, seats given for %s" % (sorted(zones), sorted(seats)))
        if sorted(seats.values()) != sorted(ZONES):
            raise ConfigError("layout.zone_seats must use each of %s exactly once, got %r"
                              % (", ".join(ZONES), seats))
        self.polys = {z: convex_polygon(p, "layout.center_zones.%s" % z) for z, p in zones.items()}
        self.seat_of = dict(seats)
        self.zone_of_seat = {s: z for z, s in seats.items()}
        # zones must not overlap: each zone's centroid lies in that zone only
        for z, poly in self.polys.items():
            c = centroid(poly)
            inside = [o for o, q in self.polys.items() if inside_polygon(q, *c)]
            if inside != [z]:
                raise ConfigError("layout.center_zones overlap: the centre of %s is inside %s"
                                  % (z, inside))

    def seat_at(self, x: float, y: float) -> Optional[str]:
        """Seat whose zone contains (x, y); None outside the center area."""
        for z, poly in self.polys.items():
            if inside_polygon(poly, x, y):
                return self.seat_of[z]
        return None

    def counts(self, points: Iterable[Point]) -> Dict[str, int]:
        """Tiles per seat zone (points outside every zone are counted under None)."""
        c = Counter(self.seat_at(x, y) for x, y in points)
        out = {s: c.get(s, 0) for s in ZONES}
        if c.get(None):
            out[None] = c[None]
        return out


def centroid(poly: List[Point]) -> Point:
    return (sum(p[0] for p in poly) / len(poly), sum(p[1] for p in poly) / len(poly))
