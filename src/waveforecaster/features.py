"""Turn raw buoy observations into an hourly, model-ready feature table.

Each row is one hour `t`. Features use only data available at `t` (no peeking
at the future). Targets are the target buoy's wave height at t+h.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import INPUTS, STATIONS, TARGET_STATION
from .history import load_history
from .storage import load_station

HORIZONS = [3, 6, 12, 18, 24, 36, 48]  # hours ahead (interpolated in between)
REPORT_HORIZONS = [6, 12, 24, 48]  # the ones shown in the README table
LAGS = [1, 3, 6, 12, 24]


def load_all_observations(station: str) -> pd.DataFrame:
    """Historical archives + hourly-collected realtime data, deduplicated."""
    frames = [load_history(station), load_station(station)]
    frames = [f for f in frames if not f.empty]
    df = pd.concat(frames, ignore_index=True)
    return df.drop_duplicates("time_utc", keep="last").sort_values("time_utc")


def to_hourly(df: pd.DataFrame) -> pd.DataFrame:
    """Resample irregular (10/30/60 min) observations onto an hourly grid.

    Directions are averaged as unit vectors so 350° and 10° average to 0°, not 180°.
    """
    df = df.set_index("time_utc")
    out = pd.DataFrame(index=df.index)
    for col in ["wave_height_m", "dominant_period_s", "average_period_s",
                "wind_speed_ms", "wind_gust_ms", "pressure_hpa"]:
        out[col] = df[col]
    for col in ["wave_dir_deg", "wind_dir_deg"]:
        rad = np.deg2rad(df[col])
        out[f"{col}_sin"] = np.sin(rad)
        out[f"{col}_cos"] = np.cos(rad)
    hourly = out.resample("1h").mean()
    # Keep gaps short: fill at most 2 missing hours, leave longer outages as NaN.
    return hourly.interpolate(limit=2, limit_area="inside")


def _station_features(h: pd.DataFrame, prefix: str, detailed: bool) -> pd.DataFrame:
    f = pd.DataFrame(index=h.index)
    wv = h["wave_height_m"]
    f[f"{prefix}_wvht"] = wv
    for col in ["dominant_period_s", "average_period_s", "wave_dir_deg_sin", "wave_dir_deg_cos",
                "wind_speed_ms", "wind_dir_deg_sin", "wind_dir_deg_cos", "pressure_hpa"]:
        if h[col].notna().mean() > 0.3:
            f[f"{prefix}_{col}"] = h[col]
    lags = LAGS if detailed else [3, 6, 12]
    for lag in lags:
        f[f"{prefix}_wvht_lag{lag}"] = wv.shift(lag)
    f[f"{prefix}_wvht_change3"] = wv - wv.shift(3)
    f[f"{prefix}_wvht_change6"] = wv - wv.shift(6)
    if detailed:
        f[f"{prefix}_wvht_mean24"] = wv.rolling(24, min_periods=12).mean()
        f[f"{prefix}_wvht_max24"] = wv.rolling(24, min_periods=12).max()
        f[f"{prefix}_wvht_std24"] = wv.rolling(24, min_periods=12).std()
    if "pressure_hpa" in f:
        f[f"{prefix}_pressure_change6"] = h["pressure_hpa"] - h["pressure_hpa"].shift(6)
    return f


def build_dataset(hourly: dict[str, pd.DataFrame] | None = None,
                  target_station: str = TARGET_STATION) -> pd.DataFrame:
    """Feature table + targets for one buoy, indexed by hour (UTC).

    Columns starting `t_` describe the target buoy; `s<id>_` the other buoys."""
    if hourly is None:
        hourly = {s: to_hourly(load_all_observations(s)) for s in INPUTS[target_station]}
    target = hourly[target_station]
    parts = [_station_features(target, "t", detailed=True)]
    for station, h in hourly.items():
        if station != target_station and station in INPUTS.get(target_station, hourly):
            parts.append(_station_features(h.reindex(target.index), f"s{station}", detailed=False))
    X = pd.concat(parts, axis=1)

    idx = X.index
    X["hour_sin"] = np.sin(2 * np.pi * idx.hour / 24)
    X["hour_cos"] = np.cos(2 * np.pi * idx.hour / 24)
    X["doy_sin"] = np.sin(2 * np.pi * idx.dayofyear / 365.25)
    X["doy_cos"] = np.cos(2 * np.pi * idx.dayofyear / 365.25)

    wv = target["wave_height_m"]
    period = target["dominant_period_s"]
    direction = np.rad2deg(np.arctan2(target["wave_dir_deg_sin"], target["wave_dir_deg_cos"])) % 360
    for hz in HORIZONS:
        X[f"y_wvht_{hz}h"] = wv.shift(-hz)
        X[f"y_period_{hz}h"] = period.shift(-hz)
        X[f"y_dir_{hz}h"] = direction.shift(-hz)
    return X


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if not c.startswith("y_")]
