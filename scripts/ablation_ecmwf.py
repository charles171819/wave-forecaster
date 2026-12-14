"""Ablation: buoy-only model vs buoy + ECMWF offshore sea state, same test period.

Usage: python scripts/ablation_ecmwf.py [buoy]   (default 46267)

Trains both on ERA5-era history before 2025 and tests on 2025 onward, feeding the
ECMWF model ECMWF WAM data (what the live forecast gets), with and without extra
noise that mimics real 1-2 day forecast error. Prints MAE overall and on big days.
"""

import json
import sys

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error as mae

from waveforecaster import outlook, seastate
from waveforecaster import train as T
from waveforecaster.config import OUTLOOK_POINTS
from waveforecaster.features import build_dataset, feature_columns


def main(target: str = "46267") -> dict:
    df = build_dataset(target_station=target)
    base = feature_columns(df)
    point = OUTLOOK_POINTS[target]
    era_raw, wam_raw = seastate.era5(point), outlook.hindcast(point=point)
    era5 = seastate.features(era_raw)
    wam = seastate.features(seastate.calibrate(wam_raw, seastate.fit_calibration(wam_raw, era_raw, T.TEST_START)))
    rng = np.random.default_rng(0)
    out = {}
    for hz in [6, 12, 24, 48]:
        y_col = f"y_wvht_{hz}h"
        d = seastate.join(df, era5, hz).dropna(subset=[y_col, "t_wvht"])
        tr, te = d[d.index < T.TEST_START], d[d.index >= T.TEST_START].copy()
        live = seastate.join(te[[]], wam, hz)
        te = te[live["ec_fut_h"].notna()]
        te[seastate.EC_COLS] = live.loc[te.index, seastate.EC_COLS]
        vs = tr.index.max() - pd.Timedelta(days=T.VALID_DAYS)
        fit, val = tr[tr.index < vs], tr[tr.index >= vs]
        y, now = te[y_col].to_numpy(), te["t_wvht"].to_numpy()
        big = y >= T.BIG_M.get(target, 1.0)
        preds = {}
        for name, feats in [("buoy_only", base), ("with_ecmwf", base + seastate.EC_COLS)]:
            m = xgb.XGBRegressor(objective="reg:quantileerror", quantile_alpha=np.array(T.QUANTILES), **T.PARAMS)
            m.fit(fit[feats], fit[y_col], eval_set=[(val[feats], val[y_col])], verbose=False)
            pred = lambda X: np.sort(np.clip(m.predict(X), 0, None), axis=1)[:, 1]  # noqa: E731
            preds[name] = pred(te[feats])
            if name == "with_ecmwf":
                noisy = te[feats].copy()
                sd = 0.05 + 0.002 * hz  # forecast error grows with lead time
                for c in ["ec_fut_h", "ec_fut_h_max12"]:
                    noisy[c] = noisy[c] * np.exp(rng.normal(0, sd, len(noisy)))
                preds["with_ecmwf_noisy"] = pred(noisy)
        preds["persistence"] = now
        out[f"{hz}h"] = {"n": len(y), "n_big": int(big.sum()),
                         "mae": {k: round(mae(y, v), 3) for k, v in preds.items()},
                         "mae_big": {k: round(mae(y[big], v[big]), 3) for k, v in preds.items()}}
        print(hz, json.dumps(out[f"{hz}h"]), flush=True)
    return out


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "46267")
