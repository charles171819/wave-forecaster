"""Train and evaluate wave-height forecasts for each horizon.

Compares an XGBoost model against two simple baselines on a held-out test
period the model never sees during training:

  * persistence: "in h hours the waves will be the same as now"
  * climatology: "the average wave height for this hour of day and month"

Writes models/xgb_wvht_{h}h.json, reports/metrics.json and reports/*.png.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, roc_auc_score

from .config import REPO_ROOT
from .features import HORIZONS, build_dataset, feature_columns

TEST_START = pd.Timestamp("2025-01-01", tz="UTC")
VALID_DAYS = 180  # last part of the training period, used for early stopping
MODELS_DIR = REPO_ROOT / "models"
REPORTS_DIR = REPO_ROOT / "reports"

PARAMS = dict(
    n_estimators=2000,
    learning_rate=0.03,
    max_depth=6,
    min_child_weight=5,
    subsample=0.8,
    colsample_bytree=0.8,
    early_stopping_rounds=100,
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


def run(df: pd.DataFrame | None = None, save: bool = True) -> dict:
    df = build_dataset() if df is None else df
    feats = feature_columns(df)
    results: dict = {"test_start": str(TEST_START.date()), "test_end": str(df.index.max().date()),
                     "horizons": {}}
    preds_for_plot = {}

    for hz in HORIZONS:
        y_col = f"y_wvht_{hz}h"
        data = df.dropna(subset=[y_col, "t_wvht"])
        train, test = data[data.index < TEST_START], data[data.index >= TEST_START]
        valid_start = train.index.max() - pd.Timedelta(days=VALID_DAYS)
        fit, valid = train[train.index < valid_start], train[train.index >= valid_start]

        model = xgb.XGBRegressor(objective="reg:absoluteerror", **PARAMS)
        model.fit(fit[feats], fit[y_col], eval_set=[(valid[feats], valid[y_col])], verbose=False)

        y = test[y_col].to_numpy()
        now = test["t_wvht"].to_numpy()
        pred = np.clip(model.predict(test[feats]), 0, None)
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
        }
        big = y >= 1.0  # bigger days, the ones surfers care about most
        r["n_test_big"] = int(big.sum())
        r["mae_model_big"] = round(mean_absolute_error(y[big], pred[big]), 3)
        r["mae_persistence_big"] = round(mean_absolute_error(y[big], now[big]), 3)

        # Will the swell be in the spot's 270°+ window?
        w_col = f"y_inwindow_{hz}h"
        wdata = data.dropna(subset=[w_col])
        wtrain, wtest = wdata[wdata.index < TEST_START], wdata[wdata.index >= TEST_START]
        clf = xgb.XGBClassifier(n_estimators=400, learning_rate=0.05, max_depth=5, n_jobs=-1)
        clf.fit(wtrain[feats], wtrain[w_col].astype(int))
        prob = clf.predict_proba(wtest[feats])[:, 1]
        r["window_auc"] = round(float(roc_auc_score(wtest[w_col], prob)), 3)
        r["window_accuracy"] = round(float(((prob > 0.5) == wtest[w_col]).mean()), 3)
        r["window_base_rate"] = round(float(wtest[w_col].mean()), 3)

        results["horizons"][f"{hz}h"] = r
        preds_for_plot[hz] = (test.index, y, pred, now)
        print(f"{hz:>2}h  MAE model {mae_m:.3f}  persistence {mae_p:.3f}  climatology {mae_c:.3f}"
              f"  -> {r['mae_improvement_vs_persistence_pct']}% better | trend acc "
              f"{r['trend_accuracy_model']:.0%} | window AUC {r['window_auc']} | big days MAE "
              f"{r['mae_model_big']} vs {r['mae_persistence_big']}")

        if save:
            MODELS_DIR.mkdir(exist_ok=True)
            model.save_model(MODELS_DIR / f"xgb_wvht_{hz}h.json")
            clf.save_model(MODELS_DIR / f"xgb_inwindow_{hz}h.json")
            if hz == 24:
                imp = pd.Series(model.feature_importances_, index=feats).sort_values(ascending=False)
                results["top_features_24h"] = imp.head(10).round(4).to_dict()

    if save:
        REPORTS_DIR.mkdir(exist_ok=True)
        (REPORTS_DIR / "metrics.json").write_text(json.dumps(results, indent=2))
        (MODELS_DIR / "features.json").write_text(json.dumps(feats, indent=2))
        _plots(results, preds_for_plot)
    return results


def _plots(results: dict, preds: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    hz_labels = list(results["horizons"])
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

    idx, y, pred, now = preds[24]
    s = pd.DataFrame({"actual": y, "pred": pred}, index=idx).asfreq("1h")  # gaps break the line
    window = s.loc["2025-11-15":"2025-12-15"]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(window.index, window["actual"], color="#222", lw=1.3, label="Observed")
    ax.plot(window.index, window["pred"], color="#1f6feb", lw=1.3, label="Forecast made 24 h earlier")
    ax.set_ylabel("Wave height (m)")
    ax.set_title("24-hour-ahead forecast vs observed, buoy 46267")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "forecast_vs_observed_24h.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    run()
