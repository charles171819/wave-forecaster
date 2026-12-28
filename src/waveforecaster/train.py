"""Train and evaluate wave-height forecasts for each horizon.

The model is a quantile regressor: for each hour it predicts the 10th, 50th and
90th percentile of future wave height, which gives an uncertainty range and a
probability that waves clear a spot's minimum size. Compares the median forecast against two simple baselines on a held-out test
period the model never sees during training:

  * persistence: "in h hours the waves will be the same as now"
  * climatology: "the average wave height for this hour of day and month"

Writes models/<station>/*.json, reports/metrics_<station>.json and reports/*.png.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, roc_auc_score

from .config import REPO_ROOT
from .spots import SPOTS, spots_for
from .config import TARGET_STATION, TARGETS
from .features import HORIZONS, REPORT_HORIZONS, build_dataset, feature_columns

TEST_START = pd.Timestamp("2025-01-01", tz="UTC")
VALID_DAYS = 180  # last part of the training period, used for early stopping
MODELS_DIR = REPO_ROOT / "models"
REPORTS_DIR = REPO_ROOT / "reports"

QUANTILES = [0.1, 0.5, 0.9]

PARAMS = dict(
    n_estimators=1000,
    learning_rate=0.05,
    max_depth=6,
    min_child_weight=5,
    subsample=0.8,
    colsample_bytree=0.8,
    early_stopping_rounds=50,
    tree_method="hist",
    n_jobs=-1,
)


def rmse(a, b) -> float:
    return float(np.sqrt(mean_squared_error(a, b)))


def trend_accuracy(now, actual, pred, min_change=0.1) -> float:
    """How often we call 'getting bigger' vs 'getting smaller' correctly,
    counting only hours where the real change was at least `min_change` m."""
    real = actual - now
    mask = np.abs(real) >= min_change
    return float((np.sign(pred[mask] - now[mask]) == np.sign(real[mask])).mean())


def climatology(train: pd.DataFrame, target: str, index: pd.DatetimeIndex) -> np.ndarray:
    table = train.groupby([train.index.month, train.index.hour])[target].mean()
    keys = list(zip(index.month, index.hour))
    return table.reindex(keys).to_numpy()


BIG_M = {"46267": 1.0, "46087": 2.4, "46041": 3.0, "46211": 3.0, "46224": 1.5, "46258": 1.5, "46254": 1.2}  # "big day" threshold per buoy


def run(df: pd.DataFrame | None = None, save: bool = True, target: str = TARGET_STATION) -> dict:
    df = build_dataset(target_station=target) if df is None else df
    models_dir = MODELS_DIR / target
    spots = spots_for(target)
    feats = feature_columns(df)
    # Offshore sea state: ERA5 history to train on; ECMWF WAM (what the live forecast
    # gets) replaces it in the test period wherever it exists.
    from . import outlook, seastate
    from .config import OUTLOOK_POINTS

    point = OUTLOOK_POINTS[target]
    era = seastate.era5(point)
    wam = outlook.hindcast(point=point)
    ec_cal = seastate.fit_calibration(wam, era, TEST_START)
    ec_train = seastate.features(era)
    ec_live = seastate.features(seastate.calibrate(wam, ec_cal))
    feats_all = feats + seastate.EC_COLS
    results: dict = {"station": target, "test_start": str(TEST_START.date()), "test_end": str(df.index.max().date()),
                     "horizons": {}}
    preds_for_plot = {}

    for hz in HORIZONS:
        y_col = f"y_wvht_{hz}h"
        data = seastate.join(df, ec_train, hz).dropna(subset=[y_col, "t_wvht"])
        live = seastate.join(data[[]], ec_live, hz)
        is_test = data.index >= TEST_START
        for c in seastate.EC_COLS:
            data.loc[is_test, c] = live.loc[is_test, c].fillna(data.loc[is_test, c])
        train, test = data[data.index < TEST_START], data[data.index >= TEST_START]
        valid_start = train.index.max() - pd.Timedelta(days=VALID_DAYS)
        fit, valid = train[train.index < valid_start], train[train.index >= valid_start]

        model = xgb.XGBRegressor(
            objective="reg:quantileerror", quantile_alpha=np.array(QUANTILES), **PARAMS
        )
        model.fit(fit[feats_all], fit[y_col], eval_set=[(valid[feats_all], valid[y_col])], verbose=False)

        y = test[y_col].to_numpy()
        now = test["t_wvht"].to_numpy()
        q = np.sort(np.clip(model.predict(test[feats_all]), 0, None), axis=1)  # fix any crossing
        pred = q[:, 1]
        clim = climatology(train, y_col, test.index)

        mae_m, mae_p, mae_c = (mean_absolute_error(y, p) for p in (pred, now, clim))
        r = {
            "n_train": len(fit), "n_test": len(test), "best_iteration": int(model.best_iteration),
            "mae_model": round(mae_m, 3), "mae_persistence": round(mae_p, 3),
            "mae_climatology": round(mae_c, 3),
            "rmse_model": round(rmse(y, pred), 3), "rmse_persistence": round(rmse(y, now), 3),
            "mae_improvement_vs_persistence_pct": round(100 * (1 - mae_m / mae_p), 1),
            "trend_accuracy_model": round(trend_accuracy(now, y, pred), 3),
            "trend_accuracy_persistence_note": "persistence cannot call a trend",
            # Share of real outcomes inside the 10-90% range (ideal: 0.80).
            "interval_80_coverage": round(float(((y >= q[:, 0]) & (y <= q[:, 2])).mean()), 3),
            "interval_80_mean_width_m": round(float((q[:, 2] - q[:, 0]).mean()), 3),
        }
        big = y >= BIG_M.get(target, 1.0)  # bigger days, the ones surfers care about most
        r["big_threshold_m"] = BIG_M.get(target, 1.0)
        r["n_test_big"] = int(big.sum())
        r["mae_model_big"] = round(mean_absolute_error(y[big], pred[big]), 3)
        r["mae_persistence_big"] = round(mean_absolute_error(y[big], now[big]), 3)

        # Per-spot "will there be waves?" classifiers, labelled by each spot's rules.
        pdata = data.dropna(subset=[f"y_period_{hz}h", f"y_dir_{hz}h"])
        ptrain, ptest = pdata[pdata.index < TEST_START], pdata[pdata.index >= TEST_START]
        spot_models, good_models = {}, {}
        for spot in spots:
            def label(d):
                return spot.has_waves(d[y_col], d[f"y_period_{hz}h"], d[f"y_dir_{hz}h"]).astype(int)
            ytr, yte = label(ptrain), label(ptest)
            clf = xgb.XGBClassifier(n_estimators=200, learning_rate=0.08, max_depth=5,
                                    tree_method="hist", n_jobs=-1)
            clf.fit(ptrain[feats_all], ytr)
            prob = clf.predict_proba(ptest[feats_all])[:, 1]
            # Baseline: "same as now" (does the spot have waves at forecast time?)
            now_lab = spot.has_waves(ptest["t_wvht"], ptest["t_dominant_period_s"],
                                     np.rad2deg(np.arctan2(ptest["t_wave_dir_deg_sin"],
                                                           ptest["t_wave_dir_deg_cos"])))
            r[f"{spot.key}_base_rate"] = round(float(yte.mean()), 3)
            r[f"{spot.key}_auc"] = round(float(roc_auc_score(yte, prob)), 3) if len(np.unique(yte)) > 1 else None
            r[f"{spot.key}_brier"] = round(float(np.mean((prob - yte) ** 2)), 4)
            r[f"{spot.key}_accuracy"] = round(float(((prob > 0.5) == yte).mean()), 3)
            r[f"{spot.key}_accuracy_persistence"] = round(float((now_lab == yte).mean()), 3)
            spot_models[spot.key] = clf
            if spot.good_chance is not None:
                def good(d):
                    return spot.is_good(d[y_col], d[f"y_period_{hz}h"], d[f"y_dir_{hz}h"]).astype(int)
                gclf = xgb.XGBClassifier(n_estimators=200, learning_rate=0.08, max_depth=5,
                                         tree_method="hist", n_jobs=-1)
                gclf.fit(ptrain[feats_all], good(ptrain))
                gprob, gte = gclf.predict_proba(ptest[feats_all])[:, 1], good(ptest)
                called = gprob >= spot.good_chance
                r[f"{spot.key}_good_auc"] = round(float(roc_auc_score(gte, gprob)), 3) if len(np.unique(gte)) > 1 else None
                r[f"{spot.key}_good_caught"] = round(float(called[gte == 1].mean()), 3)
                r[f"{spot.key}_good_right"] = round(float(gte[called].mean()), 3)
                good_models[spot.key] = gclf

        # Dominant period forecast (median), shown in the forecast output.
        per_model = xgb.XGBRegressor(objective="reg:absoluteerror", n_estimators=200,
                                     learning_rate=0.05, max_depth=5, n_jobs=-1)
        per_model.fit(ptrain[feats_all], ptrain[f"y_period_{hz}h"])

        results["horizons"][f"{hz}h"] = r
        preds_for_plot[hz] = (test.index, y, q, now)
        print(f"[{target}] {hz:>2}h  MAE model {mae_m:.3f}  persistence {mae_p:.3f}  climatology {mae_c:.3f}"
              f"  -> {r['mae_improvement_vs_persistence_pct']}% better | trend acc "
              f"{r['trend_accuracy_model']:.0%} | big days MAE "
              f"{r['mae_model_big']} vs {r['mae_persistence_big']} | 80% band coverage "
              f"{r['interval_80_coverage']} | "
              + " ".join(f"{k}: acc {r[k + '_accuracy']} vs {r[k + '_accuracy_persistence']}"
                         for k in spot_models))

        if save:
            models_dir.mkdir(parents=True, exist_ok=True)
            model.save_model(models_dir / f"xgb_wvht_{hz}h.json")
            per_model.save_model(models_dir / f"xgb_period_{hz}h.json")
            for key, clf in spot_models.items():
                clf.save_model(models_dir / f"xgb_waves_{key}_{hz}h.json")
            for key, clf in good_models.items():
                clf.save_model(models_dir / f"xgb_good_{key}_{hz}h.json")
            if hz == 24:
                imp = pd.Series(model.feature_importances_, index=feats_all).sort_values(ascending=False)
                results["top_features_24h"] = imp.head(10).round(4).to_dict()

    if save:
        REPORTS_DIR.mkdir(exist_ok=True)
        (REPORTS_DIR / f"metrics_{target}.json").write_text(json.dumps(results, indent=2))
        (models_dir / "features.json").write_text(json.dumps(feats_all, indent=2))
        (models_dir / "ec_calibration.json").write_text(json.dumps(ec_cal))
        if target == TARGET_STATION:
            _plots(results, preds_for_plot)
    return results


def _plots(results: dict, preds: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    hz_labels = [f"{h}h" for h in REPORT_HORIZONS]
    m = [results["horizons"][h]["mae_model"] for h in hz_labels]
    p = [results["horizons"][h]["mae_persistence"] for h in hz_labels]
    c = [results["horizons"][h]["mae_climatology"] for h in hz_labels]
    x = np.arange(len(hz_labels))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(x - 0.27, p, 0.27, label="Persistence", color="#b0b7c3")
    ax.bar(x, c, 0.27, label="Climatology", color="#d9c7a7")
    ax.bar(x + 0.27, m, 0.27, label="XGBoost", color="#1f6feb")
    ax.set_xticks(x, [f"{h} ahead" for h in hz_labels])
    ax.set_ylabel("Mean absolute error (m)")
    ax.set_title("Wave height forecast error, buoy 46267 (test set)")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "mae_by_horizon.png", dpi=150)
    plt.close(fig)

    idx, y, q, now = preds[24]
    s = pd.DataFrame({"actual": y, "lo": q[:, 0], "pred": q[:, 1], "hi": q[:, 2]},
                     index=idx).asfreq("1h")  # gaps break the line
    window = s.loc["2025-11-15":"2025-12-15"]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(window.index, window["actual"], color="#222", lw=1.3, label="Observed")
    ax.fill_between(window.index, window["lo"], window["hi"], color="#1f6feb", alpha=0.15,
                    lw=0, label="80% range")
    ax.plot(window.index, window["pred"], color="#1f6feb", lw=1.3, label="Forecast made 24 h earlier")
    ax.set_ylabel("Wave height (m)")
    ax.set_title("24-hour-ahead forecast vs observed, buoy 46267")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "forecast_vs_observed_24h.png", dpi=150)
    plt.close(fig)


def main() -> None:
    from . import outlook
    from .features import load_all_observations, to_hourly

    from .config import OUTLOOK_POINTS

    for target in TARGETS:
        om = outlook.hindcast(point=OUTLOOK_POINTS[target])
        results = run(target=target)
        # 15-day outlook: learn ECMWF offshore forecast -> this buoy's reading.
        results["outlook"] = outlook.train(target, to_hourly(load_all_observations(target)),
                                           MODELS_DIR / target, om)
        print(f"[{target}] outlook", results["outlook"])
        (REPORTS_DIR / f"metrics_{target}.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
