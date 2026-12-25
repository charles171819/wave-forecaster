"""Wind-sensitive spots go bad at a lower wind, and a spot can have its own wind."""
import pandas as pd

from waveforecaster.forecast import hour_records, tier
from waveforecaster.spots import SPOTS

T = pd.Timestamp("2026-12-25T18:00Z")


def _wind(kt, deg, gust=0.0):
    idx = pd.date_range(T - pd.Timedelta(hours=8), T, freq="h")
    return pd.DataFrame({"wind_kt": kt, "gust_kt": gust, "wind_dir_deg": deg}, index=idx).astype(float)


def test_hobuck_goes_poor_in_wind_other_spots_handle():
    assert tier("waves", "good size", 8, 270, SPOTS["hobuck"]) == "poor"
    assert tier("waves", "good size", 8, 270, SPOTS["westport"]) == "good"
    assert tier("waves", "good size", 8, 90, SPOTS["hobuck"]) == "good"   # offshore


def test_spot_uses_its_own_wind():
    spots = [SPOTS["sombrio"], SPOTS["hobuck"]]
    grid = pd.DataFrame([{"lo": 2.4, "mid": 2.6, "hi": 2.8, "period": 11.0, "p_sombrio": 1.0, "p_hobuck": 1.0}], index=[T])
    rec = hour_records(grid, spots, None, _wind(3, 90), None, {"hobuck": _wind(9, 270)})[0]
    assert rec["wind_kt"] == 3 and "wind_kt" not in rec["spots"]["sombrio"]
    assert rec["spots"]["hobuck"]["wind_kt"] == 9
    assert (rec["spots"]["sombrio"]["tier"], rec["spots"]["hobuck"]["tier"]) == ("good", "poor")


def test_too_big_is_never_maybe():
    assert tier("maybe", "too big", 3, 90, SPOTS["hobuck"]) == "poor"


def test_la_push_needs_south_swell():
    ok = SPOTS["lapush"].has_waves([1.5, 1.5, 1.5], [12, 12, 12], [200, 280, 320])
    assert list(ok) == [True, False, False]


def test_sombrio_needs_west_to_northwest_swell():
    # Charlie Dec 25: a big southwest swell was rated too well. Valentine's Day (269 deg) did work.
    s = SPOTS["sombrio"]
    assert list(s.has_waves([3.5, 2.5, 2.5, 3.5], [13, 13, 13, 13], [247, 269, 300, 320])) == [False, True, True, False]
    assert tier("flat", "good size", spot=s, height_m=3.5) == "poor"
    assert tier("flat", "flat", spot=s, height_m=1.5) == "flat"
