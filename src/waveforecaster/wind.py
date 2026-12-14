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
    "46224": "SGX/53,34",   # Tamarack, Carlsbad
    "46258": "SGX/54,18",   # Pacific Beach
    "46254": "SGX/54,21",   # Scripps Pier, La Jolla
}
KMH_TO_KT = 0.539957
STRONG_KT = 10.0       # sustained wind that ruins it (Charlie: "10 knots or more")
STRONG_GUST_KT = 12.0  # gusts this strong make an onshore wind choppy too (Westport, Dec 13)
LEFTOVER_HOURS = 6     # chop hangs around after a strong onshore wind drops
DIRS = {d: i * 22.5 for i, d in enumerate(
    "N NNE NE ENE E ESE SE SSE S SSW SW WSW W WNW NW NNW".split())}


def _expand(values: list[dict], scale: float = 1.0) -> pd.Series:
    """NWS grid values come as {"validTime": "2026-12-13T14:00:00+00:00/PT2H", "value": x};
    expand each to one row per hour."""
    out = {}
    for v in values:
        start, dur = v["validTime"].split("/")
        hours = pd.Timedelta(dur).total_seconds() / 3600 if dur.startswith("P") else 1
        t0 = pd.Timestamp(start).tz_convert("UTC")
        for i in range(max(1, int(hours))):
            out[t0 + pd.Timedelta(hours=i)] = None if v["value"] is None else v["value"] * scale
    return pd.Series(out, dtype=float)


def hourly(station: str) -> pd.DataFrame:
    """Wind speed and gusts (kt) and direction (deg, where it blows FROM) per hour, UTC.

    Uses the raw forecast grid, which includes gusts and the earlier hours of today
    (needed to know if the sea is still choppy from wind that has since dropped)."""
    url = f"https://api.weather.gov/gridpoints/{GRIDPOINTS[station]}"
    resp = requests.get(url, timeout=30,
                        headers={"User-Agent": "wave-forecaster (research project)"})
    resp.raise_for_status()
    p = resp.json()["properties"]
    return pd.DataFrame({
        "wind_kt": _expand(p["windSpeed"]["values"], KMH_TO_KT).round(1),
        "gust_kt": _expand(p["windGust"]["values"], KMH_TO_KT).round(1),
        "wind_dir_deg": _expand(p["windDirection"]["values"]),
    }).sort_index()


def wind_note(speed_kt: float | None, dir_deg: float | None, gust_kt: float | None = None) -> str | None:
    if strong_onshore(speed_kt, dir_deg, gust_kt) and (speed_kt is None or speed_kt < STRONG_KT):
        return f"gusty onshore wind (gusts {gust_kt:.0f} kt): choppy"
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


def strong_onshore(speed_kt: float | None, dir_deg: float | None, gust_kt: float | None = None) -> bool:
    if dir_deg is None or pd.isna(dir_deg) or not 200 <= dir_deg <= 340:
        return False
    strong = speed_kt is not None and not pd.isna(speed_kt) and speed_kt >= STRONG_KT
    gusty = gust_kt is not None and not pd.isna(gust_kt) and gust_kt >= STRONG_GUST_KT
    return strong or gusty


def leftover_chop(winds: pd.DataFrame | None, t: pd.Timestamp) -> bool:
    """True if a strong onshore wind blew in the hours before `t`."""
    if winds is None or winds.empty:
        return False
    w = winds.loc[t - pd.Timedelta(hours=LEFTOVER_HOURS):t - pd.Timedelta(hours=1)]
    return any(strong_onshore(r.wind_kt, r.wind_dir_deg, r.gust_kt) for r in w.itertuples())
