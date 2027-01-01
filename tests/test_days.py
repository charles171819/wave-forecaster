"""Today's rating covers the whole day, not only the hours still left."""
import numpy as np
import pandas as pd

from waveforecaster.alerts import find_good
from waveforecaster.forecast import LOCAL_TZ, count_earlier_today


def _hours(tiers, first_hour):
    t0 = pd.Timestamp("2026-12-27", tz=LOCAL_TZ) + pd.Timedelta(hours=first_hour)
    return [{"time_utc": (t0 + pd.Timedelta(hours=i)).tz_convert("UTC").strftime("%Y-%m-%dT%H:%MZ"),
             "wave_m": 1.0, "period_s": 14.0, "swell_dir_deg": 300, "spots": {"elwha": {"tier": t, "p_waves": 1.0}}}
            for i, t in enumerate(tiers)]


def _today(tier):
    return [{"date": "2026-12-27", "tier": tier, "wave_ft": 2, "period_s": 13, "source": "outlook"}]


def test_great_morning_still_good_in_the_evening():
    days = _today("flat")
    count_earlier_today(days, {"hours_past": _hours(["good"] * 5 + ["small"] * 6, 7), "hours": _hours(["flat"], 18)}, "elwha")
    assert (days[0]["tier"], days[0]["left_tier"], days[0]["wave_ft"]) == ("good", "flat", 3)
    # but it's over, so no alert goes out for it
    forecast = {"order": ["b"], "buoys": {"b": {"days": {"elwha": days}}}, "spots": {"elwha": {"name": "Elwha"}}}
    assert find_good(forecast, pd.Timestamp("2026-12-27").date()) == []


def test_one_good_hour_or_night_hours_do_not_count():
    days = _today("small")
    count_earlier_today(days, {"hours_past": _hours(["good", "good", "good", "small"], 5), "hours": _hours(["small"], 9)}, "elwha")
    assert days[0]["tier"] == "small" and "left_tier" not in days[0]


def test_good_goes_by_chance_where_the_spot_says_so():
    from waveforecaster.forecast import by_chance
    from waveforecaster.spots import SPOTS
    elwha, jordan = SPOTS["elwha"], SPOTS["jordan"]
    cut = elwha.good_chance
    assert by_chance("maybe", "small", 0.3, cut) == ("waves", "good size")
    assert by_chance("waves", "good size", 0.1, cut) == ("waves", "small")
    assert by_chance("flat", "flat", 0.0, cut) == ("flat", "flat")
    assert by_chance("waves", "good size", None, cut) == ("waves", "good size")
    assert by_chance("waves", "small", 0.9, jordan.good_chance) == ("waves", "small")
    assert elwha.is_good(1.0, 14, 300) and not elwha.is_good(0.7, 14, 300) and not elwha.is_good(1.0, 8, 300)


def test_a_day_that_is_over_is_not_ahead():
    days = _today("good")  # the outlook can still call today good after dark
    count_earlier_today(days, {"hours_past": _hours(["good"] * 11, 7), "hours": _hours(["good"], 18)}, "elwha")
    assert (days[0]["tier"], days[0]["left_tier"], days[0]["wave_ft"]) == ("good", "flat", 3)


def test_twin_needs_270_swell_out_on_the_coast():
    from waveforecaster.forecast import add_swell_dir, spot_days
    t0 = pd.Timestamp("2026-12-31 08:00", tz=LOCAL_TZ).tz_convert("UTC")
    def buoy():
        return {"now": {"direction_deg": 300}, "hours_past": [], "hours": [
            {"time_utc": (t0 + pd.Timedelta(hours=i)).strftime("%Y-%m-%dT%H:%MZ"), "wave_m": 0.7, "period_s": 13.0,
             "spots": {k: {"tier": "good", "p_waves": 1.0} for k in ("twin", "elwha")}} for i in range(4)]}
    def om(deg):
        return pd.DataFrame({"wave_direction": deg}, index=pd.date_range(t0, periods=4, freq="h"))
    b = buoy()
    add_swell_dir(b, om(253))   # the buoy itself still reads 300
    assert spot_days(b, "twin")[0]["tier"] == "poor" and spot_days(b, "twin")[0]["swell_dir_deg"] == 253
    assert spot_days(b, "elwha")[0]["tier"] == "good" and b["hours"][0]["swell_dir_deg"] == 300
    for source in (om(270), None):  # no coast direction: keep the buoy-based rating
        b = buoy()
        add_swell_dir(b, source)
        assert spot_days(b, "twin")[0]["tier"] == "good"


def test_coast_direction_follows_the_coast_buoy():
    from waveforecaster.forecast import coast_direction
    t = pd.date_range("2027-01-01 00:00", periods=72, freq="h", tz="UTC")
    om = pd.DataFrame({"wave_direction": 260.0}, index=t)
    rad = np.deg2rad(284)
    seen = pd.DataFrame({"dominant_period_s": 15.0, "wave_dir_deg_sin": np.sin(rad), "wave_dir_deg_cos": np.cos(rad)},
                        index=t[:12])
    d = coast_direction(om, seen, 14)
    assert round(d.iloc[11]) == 284 and 274 < d.iloc[18] < 284 and abs(d.iloc[-1] - 274) < 0.5
    assert (coast_direction(om, None, 14) == 274).all()
    assert (coast_direction(om, seen.assign(dominant_period_s=5.0), 14) == 274).all()  # wind chop: ignored
    assert coast_direction(om.assign(wave_direction=355.0), None, 14).iloc[0] == 9
