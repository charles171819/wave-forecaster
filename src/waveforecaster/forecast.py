"""Make the live forecast: wave height, "waves or flat" per spot, and tide notes.

    python -m waveforecaster.forecast   # writes site/forecast.json

Uses the trained models in models/ (run `python -m waveforecaster.train` first)
and the realtime data collected in data/raw/.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import xgboost as xgb

from . import tides
from .config import REPO_ROOT, STATIONS, TARGET_STATION
from .features import HORIZONS, build_dataset, to_hourly
from .spots import SPOTS, size_label, tide_note
from .storage import load_station

log = logging.getLogger("waveforecaster.forecast")
MODELS_DIR = REPO_ROOT / "models"
SITE_DIR = REPO_ROOT / "site"
LOCAL_TZ = "America/Los_Angeles"
WAVES_P, MAYBE_P = 0.5, 0.3  # probability cut-offs for "Waves" and "Maybe"
M_TO_FT = 3.28084


def _load(name: str, kind=xgb.XGBRegressor):
    m = kind()
    m.load_model(MODELS_DIR / name)
    return m


def latest_features() -> pd.Series:
    """Feature row for the most recent hour with a wave reading at the target."""
    hourly = {s: to_hourly(load_station(s)) for s in STATIONS}
    ds = build_dataset(hourly)
    feats = json.loads((MODELS_DIR / "features.json").read_text())
    ds = ds.dropna(subset=["t_wvht"])
    row = ds.iloc[-1]
    return row.reindex(feats), row.name, hourly[TARGET_STATION]


def predict(row: pd.Series) -> pd.DataFrame:
    X = row.to_frame().T.astype(float)
    out = []
    for hz in HORIZONS:
        q = np.sort(np.clip(_load(f"xgb_wvht_{hz}h.json").predict(X)[0], 0, None))
        rec = {"h": hz, "lo": q[0], "mid": q[1], "hi": q[2],
               "period": float(_load(f"xgb_period_{hz}h.json").predict(X)[0])}
        for key in SPOTS:
            clf = _load(f"xgb_waves_{key}_{hz}h.json", xgb.XGBClassifier)
            rec[f"p_{key}"] = float(clf.predict_proba(X)[0, 1])
        out.append(rec)
    return pd.DataFrame(out)


def status(p: float) -> str:
    return "waves" if p >= WAVES_P else "maybe" if p >= MAYBE_P else "flat"


def build(now_hour: pd.Timestamp, row: pd.Series, target_hourly: pd.DataFrame) -> dict:
    preds = predict(row)
    # Hour 0 = what the buoy reads now; interpolate between model horizons.
    obs_h, obs_p = float(row["t_wvht"]), float(row.get("t_dominant_period_s", np.nan))
    obs_dir = float(np.rad2deg(np.arctan2(row["t_wave_dir_deg_sin"], row["t_wave_dir_deg_cos"])) % 360)
    now_waves = {k: bool(s.has_waves(obs_h, obs_p, obs_dir)) for k, s in SPOTS.items()}
    zero = {"h": 0, "lo": obs_h, "mid": obs_h, "hi": obs_h, "period": obs_p,
            **{f"p_{k}": float(v) for k, v in now_waves.items()}}
    grid = pd.concat([pd.DataFrame([zero]), preds]).set_index("h")
    grid = grid.reindex(range(0, max(HORIZONS) + 1)).interpolate()
    grid.index = [now_hour + pd.Timedelta(hours=h) for h in grid.index]

    try:
        tide = tides.hourly(now_hour, hours=len(grid) + 2).reindex(grid.index)
        hilo = tides.high_low(now_hour, hours=len(grid) + 2)
    except Exception:  # noqa: BLE001 - forecast still useful without tides
        log.exception("tide fetch failed")
        tide, hilo = pd.Series(np.nan, index=grid.index), pd.DataFrame()

    hours = []
    for t, g in grid.iterrows():
        rec = {"time_utc": t.strftime("%Y-%m-%dT%H:%MZ"),
               "wave_m": round(g["mid"], 2), "wave_lo_m": round(g["lo"], 2),
               "wave_hi_m": round(g["hi"], 2), "period_s": round(g["period"], 1),
               "tide_m": None if np.isnan(tide.get(t, np.nan)) else round(tide[t], 2),
               "spots": {}}
        for key, spot in SPOTS.items():
            p = float(np.clip(g[f"p_{key}"], 0, 1))
            rec["spots"][key] = {
                "p_waves": round(p, 2), "status": status(p),
                "size": size_label(g["mid"], spot),
                "note": tide_note(spot, g["mid"], rec["tide_m"]) if p >= MAYBE_P else None,
            }
        hours.append(rec)

    recent = target_hourly["wave_height_m"].loc[now_hour - pd.Timedelta(hours=48):now_hour].dropna()

    return {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ"),
        "observed_utc": now_hour.strftime("%Y-%m-%dT%H:%MZ"),
        "buoy": {"station": TARGET_STATION, "wave_m": round(obs_h, 2),
                 "wave_ft": round(obs_h * M_TO_FT, 1), "period_s": obs_p,
                 "direction_deg": round(obs_dir)},
        "spots": {k: {"name": s.name, "kind": s.kind, "notes": s.notes,
                      "min_ft": round(s.min_height_m * M_TO_FT), "good_ft": round(s.good_height_m * M_TO_FT),
                      "min_period_s": s.min_period_s}
                  for k, s in SPOTS.items()},
        "hours": hours,
        "observed": [{"time_utc": t.strftime("%Y-%m-%dT%H:%MZ"), "wave_m": round(v, 2)}
                     for t, v in recent.items()],
        "tides": [{"time_utc": r.time_utc.strftime("%Y-%m-%dT%H:%MZ"), "height_m": r.height_m,
                   "type": r.type} for r in hilo.itertuples()] if not hilo.empty else [],
        "metrics": json.loads((REPO_ROOT / "reports" / "metrics.json").read_text())["horizons"],
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    row, now_hour, target_hourly = latest_features()
    data = build(now_hour, row, target_hourly)
    SITE_DIR.mkdir(exist_ok=True)
    (SITE_DIR / "forecast.json").write_text(json.dumps(data, indent=1))
    for key in SPOTS:
        nxt = [h for h in data["hours"] if h["spots"][key]["status"] == "waves"]
        log.info("%s: %s", key, f"waves from {nxt[0]['time_utc']}" if nxt else "flat next 48 h")


if __name__ == "__main__":
    main()
