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
    station: str                    # buoy the rules are written against
    kind: str                       # "point" or "beach"
    min_height_m: float             # buoy height where it starts to have waves
    good_height_m: float            # buoy height where it's properly good
    min_period_s: float = 9.0       # below this it is mostly wind chop, not swell
    good_period_s: float = 10.0     # shorter-period swell stays "small" however big the buoy reads
    swell_dir_range: tuple[float, float] | None = None  # degrees, [lo, hi)
    # Same, for ECMWF's swell direction out on the coast. The 46267 buoy reads ~300 deg on nearly any
    # swell, because waves bend on their way down the strait, so its own direction can't tell them apart.
    coast_dir_range: tuple[float, float] | None = None
    tide_notes: bool = False        # beach break: high tide = bigger, but closes out when big
    big_height_m: float | None = None
    max_energy_kj: float | None = None          # above this it's too much for the spot
    big_tide_swing_m: float | None = None       # daily tide range that makes it bad
    offshore_dir_range: tuple[float, float] | None = None  # wind FROM these degrees is offshore
    max_wind_kt: float = 10.0       # sustained wind that ruins it, unless offshore
    max_gust_kt: float = 12.0       # onshore gusts that ruin it
    chop_is_poor: bool = False      # open coast: short-period swell still breaks, just messy
    # Call it good once the modelled chance of a good hour reaches this. None: go by the median size,
    # which runs low on big days. Picked on Jul 2023-Dec 2024, checked on 2025 onward.
    good_chance: float | None = None
    good_chance_outlook: float | None = None    # same, past the 2-day buoy model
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

    def wrong_coast_swell(self, direction) -> bool:
        """True where the swell out on the coast comes from a direction that misses this spot."""
        if self.coast_dir_range is None or direction is None or np.isnan(direction):
            return False
        lo, hi = self.coast_dir_range
        return not lo <= direction % 360 < hi

    def is_good(self, height, period, direction=None) -> np.ndarray:
        """Vectorised rule: True where the spot should be properly good (before wind)."""
        return (self.has_waves(height, period, direction)
                & (np.asarray(height, float) >= self.good_height_m)
                & (np.asarray(period, float) >= self.good_period_s))


SPOTS: dict[str, Spot] = {
    "elwha": Spot(
        key="elwha",
        name="Elwha River mouth",
        station="46267",
        kind="point",
        min_period_s=7.0,   # Charlie Dec 13: under 9 s is ok here
        min_height_m=0.6,
        good_height_m=0.9,
        swell_dir_range=(270, 360),
        good_chance=0.25,
        good_chance_outlook=0.25,
        offshore_dir_range=(135, 225),  # faces north: southerly wind is offshore
        notes=["Point break. Only works with swell from 270° or higher."],
    ),
    "crescent": Spot(
        key="crescent",
        name="Crescent Beach",
        station="46267",
        kind="beach",
        min_period_s=7.0,   # Charlie Dec 13: under 9 s is ok here
        swell_dir_range=(270, 360),  # Charlie Dec 13: 3 ft from 255° did not work
        min_height_m=0.6,
        good_height_m=0.9,
        good_chance=0.25,
        good_chance_outlook=0.25,
        tide_notes=True,
        big_height_m=1.0,   # session 2026-12-05: big sets closed out at ~3.3 ft, high tide
        offshore_dir_range=(135, 225),
        notes=["Beach break. Biggest at high tide; with a lot of swell at high tide "
               "the biggest sets close out."],
    ),
    # Charlie (Dec 27): really good, probably after noon, when the buoy read 2.0-2.3 ft, 12-14 s, ~300 deg.
    # So it's rated good from 2 ft. That's one session; period and direction are borrowed from Elwha
    # and Crescent. All of it is a guess until more sessions tune it.
    "twin": Spot(
        key="twin",
        name="Twin Rivers",
        station="46267",    # nearest buoy, ~17 miles further into the strait
        kind="point",
        min_period_s=7.0,
        min_height_m=0.5,
        good_height_m=0.6,
        good_chance=0.3,    # not in the outlook: there it added more false alarms than good days
        swell_dir_range=(270, 360),
        coast_dir_range=(270, 360),     # Charlie Dec 31: needs 270 deg, 253 deg wasn't working
        offshore_dir_range=(135, 225),  # faces north: southerly wind is offshore
        notes=["River mouth west of Joyce. Only works with swell from 270° or higher out on the coast. "
               "Surf guides say low to mid tide is best. The size limits are a first guess until your "
               "sessions tune them."],
    ),
    "jordan": Spot(
        key="jordan",
        name="Jordan River",
        station="46087",
        kind="point",
        min_height_m=2.4,   # ~8 ft (session 2026-02-14: waves at 8-9 ft @ 13 s)
        good_height_m=3.0,
        # Dec 16 check: from 240-250 deg only ~15% of offshore swell reaches Port Angeles vs ~25-35%
        # from 260-280; Jordan sits in between. Valentine's Day session worked at ~270-274.
        swell_dir_range=(255, 360),
        offshore_dir_range=(315, 45),  # faces south: northerly wind is offshore
        notes=["Vancouver Island. Needs a big swell: about 8 ft or more at the Neah Bay buoy, "
               "from 255° or more (SW swell loses too much getting into the strait)."],
    ),
    "sombrio": Spot(
        key="sombrio",
        name="Sombrio",
        station="46087",
        kind="beach",
        min_height_m=2.1,   # Charlie: ~5 ft = 1-2 ft, not worth it; ~7 ft = tiny but rideable
        good_height_m=2.5,  # session 2026-02-14: 8-9 ft Neah Bay @ 13 s from 274 = "good but not great"
        offshore_dir_range=(315, 45),
        min_period_s=8.0,   # session 2026-05-23: tiny but rideable at 7-8 ft @ 8-9 s
        # Charlie Dec 25: ratings were too optimistic; needs a W to NW swell (guide: 270-315 deg).
        # Starts at 265 because the 2026-02-14 session worked with the buoy at 260-280 (median 269).
        swell_dir_range=(265, 315),
        chop_is_poor=True,  # a big southwest swell isn't flat, it's just wrong for this spot
        notes=["Vancouver Island. Works with less swell than Jordan River, but the swell has to come "
               "from the west to northwest (about 265° to 315°)."],
    ),
    # Charlie (Dec 25): works with south and north swell, wide open with no protection, very wind
    # sensitive. The size and wind limits are guesses until sessions tune them.
    "hobuck": Spot(
        key="hobuck",
        name="Neah Bay (Hobuck Beach)",
        station="46087",
        kind="beach",
        min_height_m=0.9,
        good_height_m=1.2,
        min_period_s=8.0,
        max_energy_kj=500,
        max_wind_kt=7.0,
        max_gust_kt=10.0,
        offshore_dir_range=(45, 135),  # faces west
        chop_is_poor=True,
        notes=["Wide open beach. Takes south and north swell, but it's very sensitive to wind. "
               "The size and wind limits are a first guess until your sessions tune them."],
    ),
    # Charlie (Dec 25, map pin): works only with south swell, not too much onshore wind, can't be too large.
    # The exact direction window and size limits are guesses until sessions tune them.
    "lapush": Spot(
        key="lapush",
        name="La Push (First Beach)",
        station="46041",    # nearest open-coast buoy
        kind="beach",
        min_height_m=0.9,
        good_height_m=1.2,
        min_period_s=8.0,
        swell_dir_range=(160, 235),  # south through southwest
        max_energy_kj=500,
        offshore_dir_range=(0, 90),  # faces southwest
        chop_is_poor=True,  # a big west swell isn't flat, it's just wrong for this spot
        notes=["Open coast. Works only with south swell that isn't too large, without much onshore wind. "
               "The size limits are a first guess until your sessions tune them."],
    ),
    "westport": Spot(
        key="westport",
        name="Westport (the jetty)",
        station="46211",
        kind="jetty",
        min_height_m=0.9,
        good_height_m=1.2,
        min_period_s=8.0,
        max_energy_kj=500,
        big_tide_swing_m=3.0,
        offshore_dir_range=(45, 135),
        chop_is_poor=True,
        notes=["Open coast. Offshore (east) wind with long-period swell is amazing, especially "
               "at high tide, at any size that isn't huge. Over ~500 kJ of energy is too much; "
               "big tide swings make it bad."],
    ),
    # San Diego. First-guess rules (buoy readings); tune from Charlie's session logs.
    "tamarack": Spot(
        key="tamarack",
        name="Tamarack (Carlsbad)",
        station="46224",
        kind="beach",
        min_height_m=0.6,
        good_height_m=1.2,
        min_period_s=8.0,
        offshore_dir_range=(30, 120),
        notes=["San Diego. Rules are a first guess until your sessions tune them."],
    ),
    "pb_pier": Spot(
        key="pb_pier",
        name="Pacific Beach Pier",
        station="46258",
        kind="beach",
        min_height_m=0.6,
        good_height_m=1.2,
        min_period_s=8.0,
        offshore_dir_range=(30, 120),
        notes=["San Diego. Rules are a first guess until your sessions tune them."],
    ),
    "scripps": Spot(
        key="scripps",
        name="Scripps Pier",
        station="46254",
        kind="beach",
        min_height_m=0.5,   # nearshore buoy, reads smaller than offshore ones
        good_height_m=1.0,
        min_period_s=8.0,
        offshore_dir_range=(30, 120),
        notes=["San Diego. Rules are a first guess until your sessions tune them."],
    ),
}


def spots_for(station: str) -> list[Spot]:
    return [s for s in SPOTS.values() if s.station == station]


def size_label(height_m: float, spot: Spot, period_s: float | None = None) -> str:
    if height_m < spot.min_height_m:
        return "flat"
    if height_m < spot.good_height_m:
        return "small"
    if period_s is not None and not np.isnan(period_s) and period_s < spot.good_period_s:
        return "small"  # big but short-period: weak, mushy waves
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


LONG_PERIOD_S = 15.0


def period_note(period_s: float | None) -> str | None:
    """Very long-period swell can be inconsistent or poor even when it looks good."""
    if period_s is not None and not np.isnan(period_s) and period_s >= LONG_PERIOD_S:
        return "very long period (15 s+): watch out, it's not always good"
    return None


def energy_kj(height_m: float, period_s: float) -> float:
    """Deep-water wave energy per metre of crest over one wave period,
    E = rho g^2 H^2 T^2 / (64 pi) ~= 0.49 H^2 T^2 kJ. A rough match for the kJ
    numbers surf apps show."""
    return 0.49 * height_m ** 2 * period_s ** 2


def spot_notes(spot: Spot, height_m: float, period_s: float,
               tide_range_m: float | None = None, wind_kt: float | None = None,
               wind_dir: float | None = None, tide_m: float | None = None) -> list[str]:
    notes = []
    if spot.max_energy_kj and not np.isnan(period_s):
        e = energy_kj(height_m, period_s)
        if e > spot.max_energy_kj:
            notes.append(f"too much energy (~{e:.0f} kJ)")
    if spot.big_tide_swing_m and tide_range_m is not None and tide_range_m >= spot.big_tide_swing_m:
        notes.append(f"big tide swing ({tide_range_m * 3.28084:.0f} ft) can make it bad")
    if (spot.offshore_dir_range and wind_kt is not None and wind_dir is not None
            and is_offshore(spot, wind_dir) and spot.key == "westport"
            and wind_kt >= 3 and not np.isnan(period_s) and period_s >= 12
            and (not spot.max_energy_kj or energy_kj(height_m, period_s) <= spot.max_energy_kj)):
        hi = tide_m is not None and tide_m >= 2.0
        notes.append("offshore wind + long period: could be amazing" + (" (high tide)" if hi else ""))
    return notes


def is_offshore(spot: Spot, dir_deg: float | None) -> bool:
    if spot.offshore_dir_range is None or dir_deg is None or np.isnan(dir_deg):
        return False
    lo, hi = spot.offshore_dir_range
    d = dir_deg % 360
    return lo <= d <= hi if lo <= hi else (d >= lo or d <= hi)  # range can wrap past north
