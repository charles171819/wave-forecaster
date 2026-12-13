import numpy as np
import pandas as pd

from waveforecaster.features import HORIZONS, build_dataset, to_hourly


def synthetic(start="2024-01-01", hours=200, step="30min", dir_deg=300.0):
    t = pd.date_range(start, periods=hours * 2, freq=step, tz="UTC")
    n = len(t)
    return pd.DataFrame({
        "time_utc": t,
        "wave_height_m": 1 + 0.5 * np.sin(np.arange(n) / 10),
        "dominant_period_s": 10.0, "average_period_s": 5.0,
        "wind_speed_ms": 5.0, "wind_gust_ms": 7.0, "pressure_hpa": 1015.0,
        "wave_dir_deg": dir_deg, "wind_dir_deg": 270.0,
    })


def test_hourly_direction_averaging_wraps():
    df = synthetic(hours=2)
    df["wave_dir_deg"] = [350, 10, 350, 10]
    h = to_hourly(df)
    deg = np.rad2deg(np.arctan2(h["wave_dir_deg_sin"], h["wave_dir_deg_cos"])) % 360
    assert np.allclose(np.minimum(deg, 360 - deg), 0, atol=1e-6)


def test_targets_are_future_values_and_no_leakage():
    hourly = {s: to_hourly(synthetic()) for s in ["46267", "46087", "46088", "46041"]}
    ds = build_dataset(hourly)
    wv = hourly["46267"]["wave_height_m"]
    for hz in HORIZONS:
        assert np.allclose(ds[f"y_wvht_{hz}h"].iloc[:-hz], wv.shift(-hz).iloc[:-hz])
    # Lag features look backwards only.
    assert np.isnan(ds["t_wvht_lag24"].iloc[0])
    assert ds["t_wvht_lag1"].iloc[5] == wv.iloc[4]


def test_swell_window_flag():
    hourly = {s: to_hourly(synthetic(dir_deg=200.0)) for s in ["46267", "46087", "46088", "46041"]}
    ds = build_dataset(hourly)
    assert ds["y_inwindow_6h"].dropna().eq(0).all()
