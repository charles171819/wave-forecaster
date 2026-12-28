"""Hourly wind forecasts: ECMWF via Open-Meteo (the model Windy shows by default,
which Charlie finds accurate), with the US National Weather Service as backup.

Local rule (applies at every spot): wind of 10 knots or more is bad either way.
Strong east wind blowing out of the strait knocks the swell down; strong
westerly/onshore wind makes it choppy.
"""

from __future__ import annotations

import time

import pandas as pd
import requests

# NWS forecast grid cells near each target buoy's spots (same keys as POINTS).
GRIDPOINTS = {
    "46267": "SEW/91,102",  # Port Angeles / Elwha / Crescent
    "twin": "SEW/79,105",   # Twin Rivers, west of Joyce
    "46087": "SEW/61,118",  # Neah Bay, across the strait from Sombrio and Jordan River
    "46041": "SEW/55,97",   # First Beach, La Push
    "hobuck": "SEW/58,118",  # Hobuck Beach, on the open coast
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


# Spot locations for the ECMWF wind: one point per target buoy's spots, plus any spot
# (by its key) too far from the others to share their wind.
POINTS = {
    "46267": (48.16, -123.68),  # between Elwha and Crescent
    "twin": (48.17, -123.95),   # Twin Rivers, west of Joyce
    "46087": (48.45, -124.20),  # Jordan River / Sombrio side of the strait
    "46041": (47.90, -124.64),  # First Beach, La Push
    "hobuck": (48.33, -124.68),  # Hobuck Beach, on the open coast
    "46211": (46.91, -124.12),  # Westport
    "46224": (33.15, -117.35),  # Tamarack
    "46258": (32.80, -117.26),  # Pacific Beach
    "46254": (32.87, -117.26),  # Scripps
}


def ecmwf_hourly(station: str) -> pd.DataFrame:
    """ECMWF IFS 0.25° wind (kt) from Open-Meteo, including yesterday for leftover chop."""
    lat, lon = POINTS[station]
    resp = requests.get("https://api.open-meteo.com/v1/forecast", timeout=30, params={
        "latitude": lat, "longitude": lon, "models": "ecmwf_ifs025",
        "hourly": "wind_speed_10m,wind_gusts_10m,wind_direction_10m",
        "wind_speed_unit": "kn", "timezone": "GMT", "past_days": 1, "forecast_days": 7})
    resp.raise_for_status()
    h = resp.json()["hourly"]
    idx = pd.to_datetime(h["time"]).tz_localize("UTC")
    df = pd.DataFrame({"wind_kt": h["wind_speed_10m"], "gust_kt": h["wind_gusts_10m"],
                       "wind_dir_deg": h["wind_direction_10m"]}, index=idx).astype(float)
    df = df.dropna(subset=["wind_kt"]).round(1)
    if df.empty:
        raise ValueError("no ECMWF wind")
    df.attrs["source"] = "ECMWF"
    return df


def hourly(station: str) -> pd.DataFrame:
    """ECMWF wind where available (3 tries), NWS otherwise."""
    err: Exception | None = None
    for attempt in range(3):
        try:
            return ecmwf_hourly(station)
        except Exception as exc:  # noqa: BLE001 - any failure: retry, then NWS
            err = exc
            time.sleep(5 * (attempt + 1))
    print(f"ECMWF wind failed for {station} ({err}); using NWS")
    df = nws_hourly(station)
    df.attrs["source"] = "NWS"
    return df


def nws_hourly(station: str) -> pd.DataFrame:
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


def wind_note(speed_kt: float | None, dir_deg: float | None, gust_kt: float | None = None,
              limit_kt: float = STRONG_KT, gust_limit_kt: float = STRONG_GUST_KT) -> str | None:
    if strong_onshore(speed_kt, dir_deg, gust_kt, limit_kt, gust_limit_kt) and (speed_kt is None or speed_kt < limit_kt):
        return f"gusty onshore wind (gusts {gust_kt:.0f} kt): choppy"
    if speed_kt is None or pd.isna(speed_kt) or speed_kt < limit_kt:
        return None
    if dir_deg is not None and not pd.isna(dir_deg):
        if strong_east(speed_kt, dir_deg):
            return f"strong east wind ({speed_kt:.0f} kt): can knock the swell down"
        if 200 <= dir_deg <= 340:
            return f"{'strong ' if speed_kt >= STRONG_KT else ''}onshore wind ({speed_kt:.0f} kt): choppy"
    return f"windy ({speed_kt:.0f} kt)"


def strong_east(speed_kt: float | None, dir_deg: float | None) -> bool:
    return (speed_kt is not None and not pd.isna(speed_kt) and speed_kt >= STRONG_KT
            and dir_deg is not None and not pd.isna(dir_deg) and 45 <= dir_deg <= 135)


def strong_onshore(speed_kt: float | None, dir_deg: float | None, gust_kt: float | None = None,
                   limit_kt: float = STRONG_KT, gust_limit_kt: float = STRONG_GUST_KT) -> bool:
    if dir_deg is None or pd.isna(dir_deg) or not 200 <= dir_deg <= 340:
        return False
    strong = speed_kt is not None and not pd.isna(speed_kt) and speed_kt >= limit_kt
    gusty = gust_kt is not None and not pd.isna(gust_kt) and gust_kt >= gust_limit_kt
    return strong or gusty


def leftover_chop(winds: pd.DataFrame | None, t: pd.Timestamp,
                  limit_kt: float = STRONG_KT, gust_limit_kt: float = STRONG_GUST_KT) -> bool:
    """True if a strong onshore wind blew in the hours before `t`."""
    if winds is None or winds.empty:
        return False
    w = winds.loc[t - pd.Timedelta(hours=LEFTOVER_HOURS):t - pd.Timedelta(hours=1)]
    return any(strong_onshore(r.wind_kt, r.wind_dir_deg, r.gust_kt, limit_kt, gust_limit_kt) for r in w.itertuples())
