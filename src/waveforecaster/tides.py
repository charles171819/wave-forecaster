"""Tide predictions for Port Angeles (NOAA CO-OPS station 9444090)."""

from __future__ import annotations

import pandas as pd
import requests

API = "https://api.tidesandcurrents.noaa.gov/api/prod/datagetter"
STATION = "9444090"  # Port Angeles, WA


def _get(params: dict) -> list[dict]:
    base = dict(station=STATION, product="predictions", datum="MLLW", units="metric",
                time_zone="gmt", format="json", application="wave-forecaster")
    resp = requests.get(API, params={**base, **params}, timeout=30)
    resp.raise_for_status()
    return resp.json().get("predictions", [])


def hourly(start: pd.Timestamp, hours: int = 54) -> pd.Series:
    """Predicted tide height (m above MLLW) each hour from `start` (UTC)."""
    rows = _get(dict(interval="h", begin_date=start.strftime("%Y%m%d %H:%M"),
                     range=hours))
    s = pd.Series({pd.Timestamp(r["t"], tz="UTC"): float(r["v"]) for r in rows})
    return s.sort_index()


def high_low(start: pd.Timestamp, hours: int = 54) -> pd.DataFrame:
    """High and low tide times and heights."""
    rows = _get(dict(interval="hilo", begin_date=start.strftime("%Y%m%d %H:%M"),
                     range=hours))
    return pd.DataFrame(
        {"time_utc": [pd.Timestamp(r["t"], tz="UTC") for r in rows],
         "height_m": [float(r["v"]) for r in rows],
         "type": ["high" if r["type"] == "H" else "low" for r in rows]}
    )
