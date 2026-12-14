"""Offshore sea state from ECMWF as model inputs.

The buoy-only model can't see a swell that is still out in the Pacific. These
features give it the offshore wave height, period and direction now and at the
forecast time, from the outlook point at the entrance of each buoy's waters.

Training uses ERA5 (ECMWF's wave reanalysis, 2015 onward) because ECMWF WAM
forecasts are only archived from 2024. Live forecasts and the test set use
ECMWF WAM, so the model is checked on the same kind of data it gets live.
"""

from __future__ import annotations

import json
import time
from datetime import date

import numpy as np
import pandas as pd
import requests

from .config import REPO_ROOT

API = "https://marine-api.open-meteo.com/v1/marine"
CACHE_DIR = REPO_ROOT / "data" / "cache"
VARS = ["wave_height", "wave_period", "wave_direction"]
BASE = ["h", "t", "dir_sin", "dir_cos", "h_max12"]
EC_COLS = [f"ec_now_{c}" for c in BASE] + [f"ec_fut_{c}" for c in BASE]
START_YEAR = 2015


def _cache(point) -> "Path":
    return CACHE_DIR / f"era5_{point[0]}_{point[1]}.json"


def _get(params: dict, tries: int = 4) -> dict:
    for attempt in range(tries):
        try:
            resp = requests.get(API, params=params, timeout=180)
            resp.raise_for_status()
            return resp.json()
        except requests.RequestException:
            if attempt == tries - 1:
                raise
            time.sleep(5 * (attempt + 1))


def era5(point, refresh: bool = False) -> pd.DataFrame:
    """Hourly ERA5 wave history at `point`, cached; refresh re-fetches only the last year."""
    cache = _cache(point)
    old = pd.DataFrame()
    if cache.exists():
        old = pd.DataFrame(json.loads(cache.read_text()))
        old["time"] = pd.to_datetime(old["time"], utc=True)
        old = old.set_index("time")
        if not refresh:
            return old
    first = old.index.max().year if len(old) else START_YEAR
    frames = [old[old.index.year < first]] if len(old) else []
    for year in range(first, date.today().year + 1):
        end = min(date(year, 12, 31), date.today()).isoformat()
        d = pd.DataFrame(_get(dict(
            latitude=point[0], longitude=point[1], hourly=",".join(VARS), models="era5_ocean",
            start_date=f"{year}-01-01", end_date=end, timezone="GMT"))["hourly"])
        d["time"] = pd.to_datetime(d["time"], utc=True)
        frames.append(d.set_index("time"))
    df = pd.concat(frames)[VARS].apply(pd.to_numeric, errors="coerce").dropna(how="all")
    df = df[~df.index.duplicated(keep="last")].sort_index()
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(df.reset_index().to_json(orient="records", date_format="iso"))
    return df


QS = np.linspace(0, 1, 101)


def fit_calibration(wam: pd.DataFrame, era: pd.DataFrame, until: pd.Timestamp) -> dict:
    """Quantile map from ECMWF WAM to ERA5 (height and period), fit on overlap before `until`.

    WAM (live forecasts) runs bigger and longer-period than ERA5 (training data), by
    ~15% at the Strait and ~25% off San Diego; the model must see the same scale."""
    w = wam[VARS].apply(pd.to_numeric, errors="coerce")
    j = era[VARS].join(w, rsuffix="_wam", how="inner")
    j = j[j.index < until].dropna()
    return {c: {"wam": np.quantile(j[f"{c}_wam"], QS).tolist(), "era5": np.quantile(j[c], QS).tolist()}
            for c in ("wave_height", "wave_period")}


def calibrate(wam: pd.DataFrame, cal: dict | None) -> pd.DataFrame:
    """Put WAM values on the ERA5 scale the model was trained on."""
    out = wam[VARS].apply(pd.to_numeric, errors="coerce").copy()
    for c, q in (cal or {}).items():
        out[c] = np.interp(out[c], q["wam"], q["era5"])
    return out


def features(src: pd.DataFrame) -> pd.DataFrame:
    """Hourly sea-state features from any ECMWF wave source (ERA5 or WAM)."""
    src = src[VARS].apply(pd.to_numeric, errors="coerce").astype(float)
    f = pd.DataFrame(index=src.index)
    f["h"] = src["wave_height"]
    f["t"] = src["wave_period"]
    f["dir_sin"] = np.sin(np.deg2rad(src["wave_direction"]))
    f["dir_cos"] = np.cos(np.deg2rad(src["wave_direction"]))
    f["h_max12"] = src["wave_height"].rolling(12, min_periods=1).max()
    return f


def join(df: pd.DataFrame, f: pd.DataFrame, hz: int) -> pd.DataFrame:
    """Add ECMWF features for now and for the forecast time (now + hz) to each row."""
    fut = f.copy()
    fut.index = fut.index - pd.Timedelta(hours=hz)
    return df.join(f.add_prefix("ec_now_")).join(fut.add_prefix("ec_fut_"))


def row(f: pd.DataFrame | None, t: pd.Timestamp, hz: int) -> dict:
    """EC_COLS values for one forecast made at `t` for `t + hz` (NaN where missing)."""
    out = dict.fromkeys(EC_COLS, np.nan)
    if f is None or f.empty:
        return out
    for prefix, when in (("ec_now_", t), ("ec_fut_", t + pd.Timedelta(hours=hz))):
        if when in f.index:
            for c in BASE:
                out[prefix + c] = float(f.at[when, c])
    return out
