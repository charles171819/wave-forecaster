"""Local surf spots and the rules that decide whether they have waves.

The buoy sits about a mile from the Elwha river mouth and five miles from
Crescent Beach. Generic surf apps miss here because the Strait blocks most
swell: the buoy often reads 0.5-1 m of short-period wind chop that never
turns into rideable surf. In summer the buoy reads about as high as in winter,
but the dominant period is ~8 s (wind chop) versus ~11 s (real swell) in winter.

So "waves at the spot" needs real swell: enough height AND a long period, plus
any spot-specific rule (direction window at the point break).

Thresholds are buoy readings (significant wave height at 46267). They come from
local knowledge and can be tuned as session logs come in.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Spot:
    key: str
    name: str
    kind: str                       # "point" or "beach"
    min_height_m: float             # buoy height where it starts to have waves
    good_height_m: float            # buoy height where it's properly good
    min_period_s: float = 9.0       # below this it is mostly wind chop, not swell
    swell_dir_range: tuple[float, float] | None = None  # degrees, [lo, hi)
    tide_notes: bool = False        # beach break: high tide = bigger, but closes out when big
    big_height_m: float | None = None
    notes: list[str] = field(default_factory=list)

    def has_waves(self, height, period, direction=None) -> np.ndarray:
        """Vectorised rule: True where the spot should have rideable waves."""
        height, period = np.asarray(height, float), np.asarray(period, float)
        ok = (height >= self.min_height_m) & (period >= self.min_period_s)
        if self.swell_dir_range is not None:
            lo, hi = self.swell_dir_range
            d = np.asarray(direction, float) % 360
            ok &= (d >= lo) & (d < hi)
        return ok


SPOTS: dict[str, Spot] = {
    "elwha": Spot(
        key="elwha",
        name="Elwha River mouth",
        kind="point",
        min_height_m=0.6,
        good_height_m=0.9,
        swell_dir_range=(270, 360),
        notes=["Point break. Only works with swell from 270° or higher."],
    ),
    "crescent": Spot(
        key="crescent",
        name="Crescent Beach",
        kind="beach",
        min_height_m=0.6,
        good_height_m=0.9,
        tide_notes=True,
        big_height_m=1.4,
        notes=["Beach break. Biggest at high tide; with a lot of swell at high tide "
               "the biggest sets close out."],
    ),
}


def size_label(height_m: float, spot: Spot) -> str:
    if height_m < spot.min_height_m:
        return "flat"
    if height_m < spot.good_height_m:
        return "small"
    if spot.big_height_m and height_m >= spot.big_height_m:
        return "big"
    return "good size"


def tide_note(spot: Spot, height_m: float, tide_m: float | None, high_tide_m: float = 1.8) -> str | None:
    """Plain-English tide caveat for beach breaks (tide in metres above MLLW)."""
    if not spot.tide_notes or tide_m is None or np.isnan(tide_m):
        return None
    high = tide_m >= high_tide_m
    if high and spot.big_height_m and height_m >= spot.big_height_m:
        return "high tide with a lot of swell: biggest sets may close out"
    if high:
        return "high tide: should be at its biggest"
    return None
