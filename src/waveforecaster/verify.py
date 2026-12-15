"""Keep every live forecast and score it against what the buoy actually read.

Each hourly run saves its buoy-model forecast at a few lead times to
data/forecasts/<buoy>/<YYYY-MM>.csv. Once enough have verified, the recent
average error per lead time is used to correct the next forecasts (a running
bias correction on top of the weekly retrain).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import REPO_ROOT

DIR = REPO_ROOT / "data" / "forecasts"
LEADS = [6, 12, 24, 48]
COLS = ["issued_utc", "valid_utc", "lead_h", "wave_m", "wave_lo_m", "wave_hi_m"]
SCORE_DAYS = 30
MIN_N = 72          # verified forecasts per lead before a correction is used
SHRINK = 100        # pull the correction toward zero while samples are few


def rows_from(buoy: dict) -> list[dict]:
    """Archive rows (one per lead time) from one buoy's forecast output."""
    issued = pd.Timestamp(buoy["observed_utc"])
    by_time = {pd.Timestamp(h["time_utc"]): h for h in buoy["hours"]}
    out = []
    for lead in LEADS:
        h = by_time.get(issued + pd.Timedelta(hours=lead))
        if h:
            out.append({"issued_utc": issued.strftime("%Y-%m-%dT%H:%MZ"), "valid_utc": h["time_utc"],
                        "lead_h": lead, "wave_m": h["wave_m"], "wave_lo_m": h["wave_lo_m"],
                        "wave_hi_m": h["wave_hi_m"]})
    return out


def archive(station: str, rows: list[dict]) -> None:
    if not rows:
        return
    new = pd.DataFrame(rows, columns=COLS)
    for month, g in new.groupby(new["issued_utc"].str[:7]):
        path = DIR / station / f"{month}.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        old = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=COLS)
        both = pd.concat([old, g]).drop_duplicates(["issued_utc", "lead_h"], keep="last")
        both.sort_values(["issued_utc", "lead_h"]).to_csv(path, index=False)


def load(station: str, days: int = SCORE_DAYS + 3) -> pd.DataFrame:
    files = sorted((DIR / station).glob("*.csv"))[-3:]
    if not files:
        return pd.DataFrame(columns=COLS)
    df = pd.concat(pd.read_csv(f) for f in files)
    for c in ("issued_utc", "valid_utc"):
        df[c] = pd.to_datetime(df[c], utc=True)
    return df[df["issued_utc"] >= pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=days)]


def verified(station: str, observed: pd.Series) -> pd.DataFrame:
    """Archived forecasts whose time has come, with the buoy reading then and at issue."""
    df = load(station)
    if df.empty:
        return df.assign(obs=[], obs_at_issue=[])
    df["obs"] = observed.reindex(df["valid_utc"]).to_numpy()
    df["obs_at_issue"] = observed.reindex(df["issued_utc"]).to_numpy()
    return df.dropna(subset=["obs", "obs_at_issue"])


def score(v: pd.DataFrame) -> dict:
    """Live accuracy per lead: model vs 'stays the same', plus the average bias."""
    out = {}
    for lead, g in v.groupby("lead_h"):
        err = g["wave_m"] - g["obs"]
        out[f"{int(lead)}h"] = {
            "n": int(len(g)),
            "mae_model": round(float(err.abs().mean()), 3),
            "mae_persistence": round(float((g["obs_at_issue"] - g["obs"]).abs().mean()), 3),
            "bias_m": round(float(err.mean()), 3),
            "in_range": round(float(((g["obs"] >= g["wave_lo_m"]) & (g["obs"] <= g["wave_hi_m"])).mean()), 3),
        }
    return out


def correction(sc: dict) -> dict[int, float]:
    """Metres to subtract from the forecast at each lead (0 until enough data)."""
    out = {0: 0.0}
    for lead in LEADS:
        s = sc.get(f"{lead}h")
        out[lead] = 0.0 if not s or s["n"] < MIN_N else s["bias_m"] * s["n"] / (s["n"] + SHRINK)
    return out


def correction_at(corr: dict[int, float], h: float) -> float:
    ks = sorted(corr)
    return float(np.interp(h, ks, [corr[k] for k in ks]))


def past_forecasts(v_all: pd.DataFrame, lead: int = 24, hours: int = 48) -> list[dict]:
    """Forecasts made `lead` hours before each of the last `hours` hours, for the chart."""
    if v_all.empty:
        return []
    g = v_all[(v_all["lead_h"] == lead)
              & (v_all["valid_utc"] >= pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=hours))]
    return [{"time_utc": t.strftime("%Y-%m-%dT%H:%MZ"), "wave_m": round(float(w), 2)}
            for t, w in zip(g["valid_utc"], g["wave_m"])]
