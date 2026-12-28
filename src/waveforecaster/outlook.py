"""15-day outlook: translate the ECMWF ocean wave model into buoy readings.

Buoys only "see" about two days ahead. For longer range we take the ECMWF WAM
wave forecast (via Open-Meteo) at the entrance of the Strait and learn how its
offshore numbers translate into what each buoy actually reads. The strait
shelters, filters and refracts swell, so the mapping is far from 1:1, which is
why generic forecasts misjudge these spots.

Training data: ECMWF hindcast (Mar 2024 onward) paired with buoy observations.
"""

from __future__ import annotations

import json
import time
from datetime import date

import numpy as np
import pandas as pd
import requests
import xgboost as xgb
from sklearn.metrics import mean_absolute_error

from .config import OUTLOOK_POINTS, REPO_ROOT

API = "https://marine-api.open-meteo.com/v1/marine"
POINT = (48.5, -125.0)  # open water at the western entrance of the Strait
MODEL = "ecmwf_wam025"
VARS = ["wave_height", "wave_period", "wave_direction", "swell_wave_height",
        "swell_wave_period", "swell_wave_direction", "wind_wave_height"]
CACHE_DIR = REPO_ROOT / "data" / "cache"
HINDCAST_START = "2024-03-01"
TEST_START = pd.Timestamp("2026-01-01", tz="UTC")
QUANTILES = [0.1, 0.5, 0.9]


def _cache(point) -> "Path":
    return CACHE_DIR / f"ecmwf_hindcast_{point[0]}_{point[1]}.json"


def _get(params: dict, point=POINT) -> pd.DataFrame:
    base = dict(latitude=point[0], longitude=point[1], hourly=",".join(VARS),
                timezone="GMT", models=MODEL)
    for attempt in range(4):  # the free API is sometimes slow from CI runners
        try:
            resp = requests.get(API, params={**base, **params}, timeout=180)
            resp.raise_for_status()
            break
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(10 * (attempt + 1))
    h = resp.json()["hourly"]
    df = pd.DataFrame(h)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    return df.set_index("time").dropna(how="all")


def hindcast(refresh: bool = False, point=POINT) -> pd.DataFrame:
    """ECMWF WAM history at `point`, cached. A refresh only fetches the days since the cache."""
    cache = _cache(point)
    old = None
    if cache.exists():
        old = pd.DataFrame(json.loads(cache.read_text()))
        old["time"] = pd.to_datetime(old["time"], utc=True)
        old = old.set_index("time")
        if not refresh:
            return old
    start = HINDCAST_START if old is None else (old.index.max() - pd.Timedelta(days=3)).date().isoformat()
    new = _get(dict(start_date=start, end_date=date.today().isoformat()), point)
    df = new if old is None else pd.concat([old[old.index < new.index.min()], new])
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(df.reset_index().to_json(orient="records", date_format="iso"))
    return df


def forecast(point=POINT) -> pd.DataFrame:
    """Latest run: yesterday through ~15 days ahead."""
    return _get(dict(past_days=1, forecast_days=16), point)


def features(om: pd.DataFrame) -> pd.DataFrame:
    om = om[VARS].apply(pd.to_numeric, errors="coerce").astype(float)
    f = pd.DataFrame(index=om.index)
    for c in ["wave_height", "wave_period", "swell_wave_height", "swell_wave_period",
              "wind_wave_height"]:
        f[c] = om[c]
    for c in ["wave_direction", "swell_wave_direction"]:
        f[c + "_sin"] = np.sin(np.deg2rad(om[c]))
        f[c + "_cos"] = np.cos(np.deg2rad(om[c]))
    f["wave_height_6h_mean"] = om["wave_height"].rolling(6, min_periods=1).mean()
    f["wave_height_change6"] = om["wave_height"] - om["wave_height"].shift(6)
    f["doy_sin"] = np.sin(2 * np.pi * f.index.dayofyear / 365.25)
    f["doy_cos"] = np.cos(2 * np.pi * f.index.dayofyear / 365.25)
    return f


def _direction(h: pd.DataFrame) -> pd.Series:
    return np.rad2deg(np.arctan2(h["wave_dir_deg_sin"], h["wave_dir_deg_cos"])) % 360


def train(station: str, buoy_hourly: pd.DataFrame, models_dir, om: pd.DataFrame | None = None) -> dict:
    """Fit the ECMWF -> buoy mapping and per-spot "waves?" classifiers; returns test metrics."""
    from .spots import spots_for

    om = hindcast() if om is None else om
    X = features(om)
    data = X.join(buoy_hourly[["wave_height_m", "dominant_period_s"]].assign(
        wave_dir=_direction(buoy_hourly)), how="inner")
    data = data.dropna(subset=["wave_height_m", "wave_height"])
    tr, te = data[data.index < TEST_START], data[data.index >= TEST_START]
    cols = list(X.columns)

    hmodel = xgb.XGBRegressor(objective="reg:quantileerror", quantile_alpha=np.array(QUANTILES),
                              n_estimators=500, learning_rate=0.03, max_depth=4,
                              subsample=0.8, colsample_bytree=0.8, n_jobs=-1)
    hmodel.fit(tr[cols], tr["wave_height_m"])
    pdata = data.dropna(subset=["dominant_period_s"])
    pmodel = xgb.XGBRegressor(objective="reg:absoluteerror", n_estimators=300,
                              learning_rate=0.05, max_depth=4, n_jobs=-1)
    pmodel.fit(pdata.loc[pdata.index < TEST_START, cols],
               pdata.loc[pdata.index < TEST_START, "dominant_period_s"])

    q = np.sort(hmodel.predict(te[cols]), axis=1)
    y = te["wave_height_m"].to_numpy()
    # Baseline: raw offshore model height scaled by the training-period ratio.
    ratio = float(tr["wave_height_m"].mean() / tr["wave_height"].mean())
    raw = te["wave_height"].to_numpy() * ratio
    metrics = {
        "n_train": len(tr), "n_test": len(te),
        "mae_outlook": round(float(mean_absolute_error(y, q[:, 1])), 3),
        "mae_scaled_raw_model": round(float(mean_absolute_error(y, raw)), 3),
        "mae_unscaled_raw_model": round(float(mean_absolute_error(y, te["wave_height"])), 3),
        "corr_outlook": round(float(np.corrcoef(y, q[:, 1])[0, 1]), 3),
        "interval_80_coverage": round(float(((y >= q[:, 0]) & (y <= q[:, 2])).mean()), 3),
        "note": "Mapping skill on ECMWF analysis (hindcast). Real forecasts add ECMWF's own "
                "error, which grows with lead time.",
    }
    # Per-spot classifiers: P(spot has waves) straight from the ECMWF numbers. Thresholding
    # the median height instead over-calls waves where the mapping regresses to the mean.
    models_dir.mkdir(parents=True, exist_ok=True)
    cdata = data.dropna(subset=["dominant_period_s", "wave_dir"])
    ctr, cte = cdata[cdata.index < TEST_START], cdata[cdata.index >= TEST_START]
    for spot in spots_for(station):
        def label(d):
            return spot.has_waves(d["wave_height_m"], d["dominant_period_s"], d["wave_dir"]).astype(int)
        clf = xgb.XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=4,
                                subsample=0.8, colsample_bytree=0.8, n_jobs=-1)
        clf.fit(ctr[cols], label(ctr))
        prob = clf.predict_proba(cte[cols])[:, 1]
        yte = label(cte)
        metrics[f"{spot.key}_base_rate"] = round(float(yte.mean()), 3)
        metrics[f"{spot.key}_mean_prob"] = round(float(prob.mean()), 3)
        metrics[f"{spot.key}_accuracy"] = round(float(((prob > 0.5) == yte).mean()), 3)
        clf.save_model(models_dir / f"outlook_waves_{spot.key}.json")
        if spot.good_chance_outlook is not None:
            def good(d):
                return spot.is_good(d["wave_height_m"], d["dominant_period_s"], d["wave_dir"]).astype(int)
            gclf = xgb.XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=4,
                                     subsample=0.8, colsample_bytree=0.8, n_jobs=-1)
            gclf.fit(ctr[cols], good(ctr))
            called, gte = gclf.predict_proba(cte[cols])[:, 1] >= spot.good_chance_outlook, good(cte)
            metrics[f"{spot.key}_good_caught"] = round(float(called[gte == 1].mean()), 3)
            metrics[f"{spot.key}_good_right"] = round(float(gte[called].mean()), 3)
            gclf.save_model(models_dir / f"outlook_good_{spot.key}.json")
    hmodel.save_model(models_dir / "outlook_wvht.json")
    pmodel.save_model(models_dir / "outlook_period.json")
    (models_dir / "outlook_features.json").write_text(json.dumps(cols))
    return metrics


def predict(station: str, models_dir, om: pd.DataFrame) -> pd.DataFrame:
    cols = json.loads((models_dir / "outlook_features.json").read_text())
    X = features(om)[cols].dropna(subset=["wave_height"])
    h, p = xgb.XGBRegressor(), xgb.XGBRegressor()
    h.load_model(models_dir / "outlook_wvht.json")
    p.load_model(models_dir / "outlook_period.json")
    q = np.sort(np.clip(h.predict(X), 0, None), axis=1)
    out = pd.DataFrame({"lo": q[:, 0], "mid": q[:, 1], "hi": q[:, 2],
                        "period": p.predict(X)}, index=X.index)
    from .spots import spots_for

    for spot in spots_for(station):
        for name, col in (("waves", f"p_{spot.key}"), ("good", f"g_{spot.key}")):
            path = models_dir / f"outlook_{name}_{spot.key}.json"
            if path.exists() and (name == "waves" or spot.good_chance_outlook is not None):
                clf = xgb.XGBClassifier()
                clf.load_model(path)
                out[col] = clf.predict_proba(X)[:, 1]
    return out
