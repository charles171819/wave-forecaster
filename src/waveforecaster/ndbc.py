"""Download and parse NDBC realtime "standard meteorological" text feeds.

Feed format (newest rows first, times in UTC, "MM" = missing):

    #YY  MM DD hh mm WDIR WSPD GST  WVHT   DPD   APD MWD   PRES ...
    #yr  mo dy hr mn degT m/s  m/s     m   sec   sec degT   hPa ...
    2026 12 13 06 00  MM   MM   MM   0.4    12   3.3 297     MM ...
"""

from __future__ import annotations

import io

import pandas as pd
import requests

from .config import REALTIME_URL

# Friendly column names for the NDBC codes.
COLUMNS = {
    "WDIR": "wind_dir_deg",
    "WSPD": "wind_speed_ms",
    "GST": "wind_gust_ms",
    "WVHT": "wave_height_m",
    "DPD": "dominant_period_s",
    "APD": "average_period_s",
    "MWD": "wave_dir_deg",
    "PRES": "pressure_hpa",
    "ATMP": "air_temp_c",
    "WTMP": "water_temp_c",
    "DEWP": "dewpoint_c",
    "VIS": "visibility_nmi",
    "PTDY": "pressure_tendency_hpa",
    "TIDE": "tide_ft",
}
OUTPUT_COLUMNS = ["time_utc", *COLUMNS.values()]


def fetch_realtime_text(station: str, timeout: float = 30) -> str:
    """Return the raw realtime feed text for one station (last ~45 days)."""
    resp = requests.get(
        REALTIME_URL.format(station=station),
        timeout=timeout,
        headers={"User-Agent": "wave-forecaster/0.1 (research project)"},
    )
    resp.raise_for_status()
    return resp.text


def parse_realtime(text: str) -> pd.DataFrame:
    """Parse feed text into a tidy DataFrame sorted oldest -> newest."""
    lines = text.splitlines()
    header = lines[0].lstrip("#").split()
    body = "\n".join(line for line in lines if line and not line.startswith("#"))
    if not body:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    df = pd.read_csv(
        io.StringIO(body),
        sep=r"\s+",
        header=None,
        names=header,
        na_values=["MM"],
        dtype=str,
    )
    df["time_utc"] = pd.to_datetime(
        {
            "year": df["YY"].astype(int),
            "month": df["MM"].astype(int),
            "day": df["DD"].astype(int),
            "hour": df["hh"].astype(int),
            "minute": df["mm"].astype(int),
        },
        utc=True,
    )
    df = df.rename(columns=COLUMNS)
    for col in COLUMNS.values():
        df[col] = pd.to_numeric(df[col], errors="coerce") if col in df else float("nan")

    df = df[OUTPUT_COLUMNS]
    return df.drop_duplicates("time_utc").sort_values("time_utc").reset_index(drop=True)


def fetch_realtime(station: str) -> pd.DataFrame:
    """Download and parse one station's realtime feed."""
    return parse_realtime(fetch_realtime_text(station))
