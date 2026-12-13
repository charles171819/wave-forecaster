"""Hourly wind forecasts from the US National Weather Service (api.weather.gov).

Local rule (applies at every spot): wind of 10 knots or more is bad either way.
Strong east wind blowing out of the strait knocks the swell down; strong
westerly/onshore wind makes it choppy.
"""

from __future__ import annotations

import pandas as pd
import requests

# NWS forecast grid cells near each target buoy's spots.
GRIDPOINTS = {
    "46267": "SEW/91,102",  # Port Angeles / Elwha / Crescent
    "46087": "SEW/61,118",  # Neah Bay, across the strait from Sombrio and Jordan River
    "46211": "SEW/61,47",   # Westport
}
MPH_TO_KT = 0.868976
STRONG_KT = 10.0
DIRS = {d: i * 22.5 for i, d in enumerate(
    "N NNE NE ENE E ESE SE SSE S SSW SW WSW W WNW NW NNW".split())}


def hourly(station: str) -> pd.DataFrame:
    """Wind speed (kt) and direction (deg, where it blows FROM) per hour, UTC."""
    url = f"https://api.weather.gov/gridpoints/{GRIDPOINTS[station]}/forecast/hourly"
    resp = requests.get(url, timeout=30,
                        headers={"User-Agent": "wave-forecaster (research project)"})
    resp.raise_for_status()
    rows = []
    for p in resp.json()["properties"]["periods"]:
        mph = float(p["windSpeed"].split()[0])  # e.g. "5 mph" (ranges use the low end)
        rows.append({"time_utc": pd.Timestamp(p["startTime"]).tz_convert("UTC"),
                     "wind_kt": round(mph * MPH_TO_KT, 1),
                     "wind_dir_deg": DIRS.get(p["windDirection"])})
    return pd.DataFrame(rows).set_index("time_utc")


def wind_note(speed_kt: float | None, dir_deg: float | None) -> str | None:
    if speed_kt is None or pd.isna(speed_kt) or speed_kt < STRONG_KT:
        return None
    if dir_deg is not None and not pd.isna(dir_deg):
        if 45 <= dir_deg <= 135:
            return f"strong east wind ({speed_kt:.0f} kt): can knock the swell down"
        if 200 <= dir_deg <= 340:
            return f"strong onshore wind ({speed_kt:.0f} kt): choppy"
    return f"windy ({speed_kt:.0f} kt)"


def strong_east(speed_kt: float | None, dir_deg: float | None) -> bool:
    return (speed_kt is not None and not pd.isna(speed_kt) and speed_kt >= STRONG_KT
            and dir_deg is not None and not pd.isna(dir_deg) and 45 <= dir_deg <= 135)


def strong_onshore(speed_kt: float | None, dir_deg: float | None) -> bool:
    return (speed_kt is not None and not pd.isna(speed_kt) and speed_kt >= STRONG_KT
            and dir_deg is not None and not pd.isna(dir_deg) and 200 <= dir_deg <= 340)
