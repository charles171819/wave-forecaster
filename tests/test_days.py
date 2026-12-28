"""Today's rating covers the whole day, not only the hours still left."""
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
