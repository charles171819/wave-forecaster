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

from . import outlook, seastate, tides, verify, wind
from .config import OUTLOOK_POINTS, REPO_ROOT, STATIONS, TARGET_STATION, TARGETS, TIDE_STATIONS
from .features import HORIZONS, build_dataset, to_hourly
from .spots import SPOTS, energy_kj, is_offshore, period_note, size_label, spot_notes, spots_for, tide_note
from .storage import load_station

log = logging.getLogger("waveforecaster.forecast")
MODELS_DIR = REPO_ROOT / "models"
SITE_DIR = REPO_ROOT / "site"
LOCAL_TZ = "America/Los_Angeles"
WAVES_P, MAYBE_P = 0.5, 0.3  # probability cut-offs for "Waves" and "Maybe"
M_TO_FT = 3.28084


def _load(station: str, name: str, kind=xgb.XGBRegressor):
    m = kind()
    m.load_model(MODELS_DIR / station / name)
    return m


def latest_features(hourly: dict, station: str):
    """Feature row for the most recent hour with a wave reading at the target."""
    ds = build_dataset(hourly, target_station=station)
    feats = json.loads((MODELS_DIR / station / "features.json").read_text())
    ds = ds.dropna(subset=["t_wvht"])
    row = ds.iloc[-1]
    return row.reindex(feats), row, row.name


def predict(station: str, row: pd.Series, ec: pd.DataFrame | None = None,
            now_hour: pd.Timestamp | None = None) -> pd.DataFrame:
    """Quantile heights, period and per-spot wave chances for each horizon.

    `ec` holds ECMWF sea-state features (seastate.features) used for "now" and "now + hz"."""
    out = []
    for hz in HORIZONS:
        r = row.copy()
        if now_hour is not None:
            for c, v in seastate.row(ec, now_hour, hz).items():
                if c in r.index:
                    r[c] = v
        X = r.to_frame().T.astype(float)
        q = np.sort(np.clip(_load(station, f"xgb_wvht_{hz}h.json").predict(X)[0], 0, None))
        rec = {"h": hz, "lo": q[0], "mid": q[1], "hi": q[2],
               "period": float(_load(station, f"xgb_period_{hz}h.json").predict(X)[0])}
        for key in (s.key for s in spots_for(station)):
            clf = _load(station, f"xgb_waves_{key}_{hz}h.json", xgb.XGBClassifier)
            rec[f"p_{key}"] = float(clf.predict_proba(X)[0, 1])
            if SPOTS[key].good_chance is not None:
                clf = _load(station, f"xgb_good_{key}_{hz}h.json", xgb.XGBClassifier)
                rec[f"g_{key}"] = float(clf.predict_proba(X)[0, 1])
        out.append(rec)
    return pd.DataFrame(out)


def too_big(spot, height_m: float, period_s: float, size: str) -> str:
    if spot.max_energy_kj and not np.isnan(period_s) and energy_kj(height_m, period_s) > spot.max_energy_kj:
        return "too big"
    return size


RANK = {"good": 4, "small": 3, "maybe": 2, "poor": 1, "flat": 0}


def tier(st: str, size: str, wind_kt: float | None = None, wind_dir: float | None = None,
         spot=None, height_m: float | None = None, gust_kt: float | None = None,
         leftover_chop: bool = False) -> str:
    """One label per hour/day for the quick view: good, small, maybe, poor or flat."""
    if (st == "flat" and spot is not None and spot.chop_is_poor and height_m is not None
            and height_m >= spot.min_height_m):
        return "poor"  # open coast: big but short-period = messy wind swell, not flat
    # Over 10 kt sustained is bad from any direction except offshore (Charlie, Dec 13).
    # Wind-sensitive spots set a lower limit.
    limits = (spot.max_wind_kt, spot.max_gust_kt) if spot is not None else (wind.STRONG_KT, wind.STRONG_GUST_KT)
    strong_not_offshore = (wind_kt is not None and wind_kt >= limits[0]
                           and not (spot is not None and is_offshore(spot, wind_dir)))
    windy = leftover_chop or strong_not_offshore or wind.strong_onshore(wind_kt, wind_dir, gust_kt, *limits)
    if st == "maybe" and (windy or size == "too big"):
        return "poor"
    if st != "waves":
        return st
    if size == "too big" or windy:
        return "poor"
    return "small" if size == "small" else "good"


STALE_AFTER_H = 6   # hours without a wave reading before we stop trusting the buoy model

HIGH_TIDE_BEST = {"crescent", "westport"}   # Charlie: both are best around high tide


def swell_dir(h: dict, key: str) -> int | None:
    """The swell direction this spot is rated on: its own where it has one, else the station's."""
    return h["spots"][key].get("swell_dir_deg", h.get("swell_dir_deg"))


def _held(hs: list[dict], key: str) -> tuple[int, dict]:
    """Best level reached by two hours in a row (or the single hour if only one), and when."""
    ranks = [RANK[h["spots"][key]["tier"]] for h in hs]
    held = [min(a, b) for a, b in zip(ranks, ranks[1:])] or ranks
    best = max(held)
    return best, hs[held.index(best)]


def count_earlier_today(days: list[dict], buoy: dict, key: str) -> None:
    """Rate today by the whole day, so a great morning still shows as good in the evening.

    What the rest of the day looks like stays in "left_tier", for anything that looks ahead."""
    def daylight(rows):
        return [(t, h) for h in rows
                if 7 <= (t := pd.Timestamp(h["time_utc"]).tz_convert(LOCAL_TZ)).hour <= 17]
    past = daylight(buoy.get("hours_past", []))
    if not past:
        return
    today = past[0][0].date()
    day = next((d for d in days if d["date"] == str(today)), None)
    if day is None:
        return
    ahead = [h for t, h in daylight(buoy["hours"]) if t.date() == today]
    best, h = _held([h for _, h in past] + ahead, key)
    name = {v: k for k, v in RANK.items()}
    left = name[_held(ahead, key)[0]] if ahead else "flat"  # daylight is over
    day.update(tier=name[best], wave_ft=round(h["wave_m"] * M_TO_FT), period_s=round(h["period_s"]),
               p_waves=h["spots"][key].get("p_waves"), swell_dir_deg=swell_dir(h, key),
               source="buoy model")
    if left != day["tier"]:
        day["left_tier"] = left


def spot_days(buoy: dict, key: str) -> list[dict]:
    """Best tier per local day from the hourly ratings (model ~2 days, outlook hours to day 7),
    then the daily outlook for days beyond that.

    A day's tier must hold for at least 2 daylight hours in a row, so one
    in-between hour doesn't paint the whole day green."""
    by_day: dict = {}
    model_days = set()
    for src, rows in (("buoy model", buoy["hours"]), ("outlook", buoy.get("hours_ext", []))):
        for h in rows:
            t = pd.Timestamp(h["time_utc"]).tz_convert(LOCAL_TZ)
            d = str(t.date())
            if not 7 <= t.hour <= 17:
                continue
            # a day the buoy model covers in daylight uses only the model's hours
            if src == "buoy model":
                model_days.add(d)
            elif d in model_days:
                continue
            by_day.setdefault(d, []).append(h)
    days: dict = {}
    for d, hs in by_day.items():
        best_rank, h = _held(hs, key)
        tr = next(k for k, v in RANK.items() if v == best_rank)
        # chance of waves: best probability held for 2 daylight hours in a row
        ps = [h["spots"][key].get("p_waves") for h in hs]
        ps = [p for p in ps if p is not None]
        p_day = max([min(a, b) for a, b in zip(ps, ps[1:])] or ps) if ps else None
        days[d] = {"date": d, "tier": tr, "wave_ft": round(h["wave_m"] * M_TO_FT),
                   "period_s": round(h["period_s"]),
                   "p_waves": None if p_day is None else round(p_day, 2),
                   "swell_dir_deg": swell_dir(h, key),
                   "source": "outlook" if d not in model_days or h.get("src") == "outlook" else "buoy model"}
    for o in buoy.get("outlook", []):
        if o["date"] in days:
            continue
        sp = o["spots"][key]
        t = tier(sp["status"], sp["size"], spot=SPOTS[key], height_m=o["wave_m"])
        if t != "flat" and SPOTS[key].wrong_coast_swell(o.get("coast_dir_deg")):
            t = "poor"
        days[o["date"]] = {"date": o["date"], "tier": t,
                           "wave_ft": round(o["wave_m"] * M_TO_FT), "period_s": round(o["period_s"]),
                           "source": "outlook"}
    out = [days[d] for d in sorted(days)]
    count_earlier_today(out, buoy, key)
    return out


def status(p: float) -> str:
    return "waves" if p >= WAVES_P else "maybe" if p >= MAYBE_P else "flat"


def by_chance(st: str, size: str, g: float | None, cutoff: float | None) -> tuple[str, str]:
    """Status and size from the chance of a good hour, where the spot has a cut-off for it.

    The median size is a cautious guess that rarely reaches "good" on the days that turn out good."""
    if cutoff is None or g is None or np.isnan(g):
        return st, size
    if g >= cutoff:
        return "waves", size if size == "big" else "good size"
    return st, "small" if size in ("good size", "big") else size


def wind_at(winds: pd.DataFrame | None, t: pd.Timestamp) -> tuple:
    """Wind speed, direction and gusts at hour `t`."""
    w = winds.loc[t] if winds is not None and t in winds.index else None
    kt = None if w is None else float(w["wind_kt"])
    direction = None if w is None or pd.isna(w["wind_dir_deg"]) else float(w["wind_dir_deg"])
    gust = None if w is None or pd.isna(w["gust_kt"]) else float(w["gust_kt"])
    return kt, direction, gust


def hour_records(grid: pd.DataFrame, spots, tide, winds, tide_range, spot_winds=None,
                 outlook_rows: bool = False) -> list[dict]:
    """One record per hour: waves, wind, tide and each spot's rating.

    `spot_winds` maps a spot key to its own wind, for spots far from the station's wind point."""
    hours = []
    for t, g in grid.iterrows():
        tide_m = None if tide is None or np.isnan(tide.get(t, np.nan)) else round(float(tide[t]), 2)
        shared = wind_at(winds, t)
        t_range = (tide_range or {}).get(t.tz_convert(LOCAL_TZ).date())
        rec = {"time_utc": t.strftime("%Y-%m-%dT%H:%MZ"),
               "wave_m": round(g["mid"], 2), "wave_lo_m": round(g["lo"], 2),
               "wave_hi_m": round(g["hi"], 2), "period_s": round(g["period"], 1),
               "tide_m": tide_m, "wind_kt": shared[0], "gust_kt": shared[2], "wind_dir_deg": shared[1],
               "spots": {}}
        for spot in spots:
            own = spot.key in (spot_winds or {})
            spot_wind = spot_winds[spot.key] if own else winds
            wind_kt, wind_dir, gust_kt = wind_at(spot_wind, t)
            limits = (spot.max_wind_kt, spot.max_gust_kt)
            leftover = (wind.leftover_chop(spot_wind, t, *limits)
                        and not wind.strong_onshore(wind_kt, wind_dir, gust_kt, *limits))
            p = float(np.clip(g[f"p_{spot.key}"], 0, 1))
            st, size = by_chance(status(p), size_label(g["mid"], spot, g["period"]), g.get(f"g_{spot.key}"),
                                 spot.good_chance_outlook if outlook_rows else spot.good_chance)
            # Strong east wind blowing out of the strait kills the swell: downgrade a level.
            if wind.strong_east(wind_kt, wind_dir):
                st = {"waves": "maybe", "maybe": "flat"}.get(st, st)
            rec["spots"][spot.key] = {
                "p_waves": round(p, 2), "status": st,
                # If waves are likely but the median size is under the threshold, call it small.
                "size": too_big(spot, g["mid"], g["period"],
                                "small" if size == "flat" and st == "waves" else size),
                "note": "; ".join(n for n in (tide_note(spot, g["mid"], tide_m),
                                              period_note(g["period"]),
                                              wind.wind_note(wind_kt, wind_dir, gust_kt, *limits),
                                              "still choppy from earlier onshore wind" if leftover else None,
                                              *spot_notes(spot, g["mid"], g["period"], t_range,
                                                          wind_kt, wind_dir, tide_m)) if n) or None
                        if p >= MAYBE_P else None,
            }
            sp = rec["spots"][spot.key]
            if own:
                sp.update(wind_kt=wind_kt, gust_kt=gust_kt, wind_dir_deg=wind_dir)
            sp["tier"] = tier(sp["status"], sp["size"], wind_kt, wind_dir, spot, rec["wave_m"],
                              gust_kt, leftover)
        hours.append(rec)
    return hours


def earlier_today(obs: pd.DataFrame, now_hour: pd.Timestamp, spots, tide, winds, tide_range,
                  spot_winds=None) -> list[dict]:
    """Hourly records for today's hours before `now_hour`, rated from what the buoy measured."""
    start = pd.Timestamp.now(tz=LOCAL_TZ).normalize().tz_convert("UTC") + pd.Timedelta(hours=5)
    period = obs["dominant_period_s"].rolling(3, min_periods=1).median()
    direction = np.rad2deg(np.arctan2(obs["wave_dir_deg_sin"], obs["wave_dir_deg_cos"])) % 360
    seen = pd.DataFrame({"mid": obs["wave_height_m"], "period": period, "dir": direction})
    seen = seen[(seen.index >= start) & (seen.index < now_hour)].dropna()
    if seen.empty:
        return []
    grid = seen.assign(lo=seen["mid"], hi=seen["mid"],
                       **{f"p_{s.key}": s.has_waves(seen["mid"], seen["period"], seen["dir"]).astype(float)
                          for s in spots})
    recs = hour_records(grid, spots, tide, winds, tide_range, spot_winds)
    for r, d in zip(recs, seen["dir"]):
        r["swell_dir_deg"] = int(round(d)) % 360
    return recs


def buoy_forecast(station: str, hourly: dict, tide: pd.Series | None,
                  winds: pd.DataFrame | None = None, om: pd.DataFrame | None = None,
                  tide_range: dict | None = None, spot_winds: dict | None = None) -> dict:
    feats_row, row, now_hour = latest_features(hourly, station)
    spots = spots_for(station)
    cal_path = MODELS_DIR / station / "ec_calibration.json"
    cal = json.loads(cal_path.read_text()) if cal_path.exists() else None
    ec = seastate.features(seastate.calibrate(om, cal)) if om is not None else None
    preds = predict(station, feats_row, ec, now_hour)
    # Hour 0 = what the buoy reads now; interpolate between model horizons.
    obs_h = float(row["t_wvht"])
    # Dominant period flips between wind-sea and swell peaks reading to reading;
    # use the median of the last 3 hours so "now" doesn't flicker.
    recent_p = hourly[station]["dominant_period_s"].loc[:now_hour].dropna().tail(3)
    obs_p = float(recent_p.median()) if len(recent_p) else float(row.get("t_dominant_period_s", np.nan))
    obs_dir = float(np.rad2deg(np.arctan2(row["t_wave_dir_deg_sin"], row["t_wave_dir_deg_cos"])) % 360)
    zero = {"h": 0, "lo": obs_h, "mid": obs_h, "hi": obs_h, "period": obs_p,
            **{f"p_{s.key}": float(s.has_waves(obs_h, obs_p, obs_dir)) for s in spots},
            **{f"g_{s.key}": float(s.is_good(obs_h, obs_p, obs_dir)) for s in spots if s.good_chance is not None}}
    grid = pd.concat([pd.DataFrame([zero]), preds]).set_index("h")
    grid = grid.reindex(range(0, max(HORIZONS) + 1)).interpolate()
    grid.index = [now_hour + pd.Timedelta(hours=h) for h in grid.index]

    # Live verification: save the raw forecast, score past ones, and once enough
    # have verified, remove the recent average error (running bias correction).
    raw = [{"issued_utc": now_hour.strftime("%Y-%m-%dT%H:%MZ"),
            "valid_utc": (now_hour + pd.Timedelta(hours=lead)).strftime("%Y-%m-%dT%H:%MZ"),
            "lead_h": lead, "wave_m": round(float(grid.iloc[lead]["mid"]), 3),
            "wave_lo_m": round(float(grid.iloc[lead]["lo"]), 3), "wave_hi_m": round(float(grid.iloc[lead]["hi"]), 3)}
           for lead in verify.LEADS if lead < len(grid)]
    v = verify.verified(station, hourly[station]["wave_height_m"])
    scorecard = verify.score(v)
    corr = verify.correction(scorecard)
    shift = np.array([verify.correction_at(corr, h) for h in range(len(grid))])
    for c in ("lo", "mid", "hi"):
        grid[c] = np.clip(grid[c].to_numpy() - shift, 0, None)

    hours = hour_records(grid, spots, tide, winds, tide_range, spot_winds)

    daily = daily_outlook(station, spots, om) if om is not None else []
    hours_ext = outlook_hours(station, om, grid.index.max(), spots, tide, winds, tide_range, spot_winds)

    # If the buoy's wave sensor has gone quiet, its last reading is stale: forecast every hour
    # from the ECMWF-based outlook instead, and don't archive stale model runs for verification.
    cur = pd.Timestamp.now(tz="UTC").floor("h")
    stale = now_hour < cur - pd.Timedelta(hours=STALE_AFTER_H)
    if stale and om is not None:
        allh = outlook_hours(station, om, cur - pd.Timedelta(hours=1), spots, tide, winds, tide_range, spot_winds)
        if allh:
            cut = cur + pd.Timedelta(hours=max(HORIZONS))
            hours = [h for h in allh if pd.Timestamp(h["time_utc"]) <= cut]
            hours_ext = [h for h in allh if pd.Timestamp(h["time_utc"]) > cut]
            raw = []

    past = [] if stale else earlier_today(hourly[station], now_hour, spots, tide, winds, tide_range, spot_winds)

    recent = hourly[station]["wave_height_m"].loc[now_hour - pd.Timedelta(hours=48):now_hour].dropna()
    metrics = json.loads((REPO_ROOT / "reports" / f"metrics_{station}.json").read_text())["horizons"]
    return {
        "station": station, "name": STATIONS[station],
        "stale": bool(stale),  # wave sensor silent: hours come from the outlook
        "observed_utc": now_hour.strftime("%Y-%m-%dT%H:%MZ"),
        "now": {"wave_m": round(obs_h, 2), "wave_ft": round(obs_h * M_TO_FT, 1),
                "period_s": None if np.isnan(obs_p) else obs_p, "direction_deg": round(obs_dir)},
        "hours": hours,
        "hours_past": past,  # today so far, as measured
        # Hourly beyond the 48 h buoy model, from the ECMWF-based outlook (days 3-7).
        "hours_ext": hours_ext,
        "observed": [{"time_utc": t.strftime("%Y-%m-%dT%H:%MZ"), "wave_m": round(v, 2)}
                     for t, v in recent.items()],
        "thresholds_ft": sorted({round(s.min_height_m * M_TO_FT) for s in spots}
                                | {round(s.good_height_m * M_TO_FT) for s in spots}),
        "metrics_24h": metrics["24h"],
        "scorecard": scorecard,  # live accuracy, last 30 days
        "bias_correction_m": {f"{k}h": round(x, 3) for k, x in corr.items() if k},
        "past_24h": verify.past_forecasts(v),
        "_archive": raw,
        "outlook": daily,
    }


EXT_DAYS = 7


def outlook_hours(station: str, om: pd.DataFrame | None, after: pd.Timestamp, spots, tide,
                  winds, tide_range, spot_winds=None) -> list[dict]:
    """Hourly records after the buoy model ends, out to EXT_DAYS local days, from the outlook."""
    if om is None:
        return []
    try:
        pred = outlook.predict(station, MODELS_DIR / station, om).astype(float)
    except Exception:  # noqa: BLE001 - page still works without it
        log.exception("outlook hours failed for %s", station)
        return []
    end = (pd.Timestamp.now(tz=LOCAL_TZ).normalize() + pd.Timedelta(days=EXT_DAYS)).tz_convert("UTC")
    grid = pred[(pred.index > after) & (pred.index < end)]
    for s in spots:  # outlook may lack a classifier: fall back to the rule on the median
        if f"p_{s.key}" not in grid:
            grid[f"p_{s.key}"] = s.has_waves(grid["mid"], grid["period"], 300).astype(float)
    recs = hour_records(grid, spots, tide, winds, tide_range, spot_winds, outlook_rows=True)
    for r in recs:
        r["src"] = "outlook"
    return recs


def daily_outlook(station: str, spots, om: pd.DataFrame) -> list[dict]:
    """Per local day: best daylight buoy reading from the ECMWF-based outlook."""
    pred = outlook.predict(station, MODELS_DIR / station, om).astype(float)
    pred.index = pred.index.tz_convert(LOCAL_TZ)
    day = pred.between_time("07:00", "17:00")  # roughly daylight in winter
    today = pd.Timestamp.now(tz=LOCAL_TZ).date()
    out = []
    for d, g in day.groupby(day.index.date):
        if d < today:
            continue
        best = g.loc[g["mid"].idxmax()]
        coast = pd.to_numeric(om["wave_direction"], errors="coerce").get(best.name.tz_convert("UTC"))
        rec = {"date": str(d), "coast_dir_deg": None if pd.isna(coast) else int(round(coast)) % 360,
               "wave_m": round(float(best["mid"]), 2),
               "wave_lo_m": round(float(best["lo"]), 2), "wave_hi_m": round(float(best["hi"]), 2),
               "period_s": round(float(best["period"]), 1),
               "best_hour_local": best.name.strftime("%-I %p").lower(), "spots": {}}
        for s in spots:
            pcol = f"p_{s.key}"
            if pcol in g:
                p = float(g[pcol].max())  # best chance of waves during daylight
                st = status(p)
            else:  # fallback: rule on the median / upper estimate
                likely = bool(s.has_waves(best["mid"], best["period"], 300))
                possible = bool(s.has_waves(best["hi"], best["period"], 300))
                st = "waves" if likely else "maybe" if possible else "flat"
            size = size_label(best["mid"], s, best["period"])
            if f"g_{s.key}" in g:  # two hours in a row, like the hourly days
                best_g = float(g[f"g_{s.key}"].rolling(2, min_periods=1).min().max())
                st, size = by_chance(st, size, best_g, s.good_chance_outlook)
            rec["spots"][s.key] = {"status": st,
                                   "size": too_big(s, best["mid"], best["period"],
                                                   "small" if st == "waves" and size == "flat" else size),
                                   "note": "; ".join(n for n in (period_note(best["period"]),
                                       *spot_notes(s, best["mid"], best["period"])) if n) or None}
        out.append(rec)
    return out


# ECMWF's swell direction reads this many degrees south of what buoy 46041 measures, by forecast point
# (median for Oct-Mar swell since March 2024; it is within a few degrees of that every winter).
COAST_TURN = {(48.5, -125.0): 14, (47.4, -124.8): 8}


def coast_direction(om: pd.DataFrame | None, measured: pd.DataFrame | None = None,
                    turn: float = 0) -> pd.Series | None:
    """Hourly swell direction out on the coast: what the coast buoy measured where there is a reading,
    then ECMWF turned by its usual error, blended from the last few hours' actual error.

    On Oct 2025-Dec 2026 this misses by 9 deg at 3 h and 11 at 24 h, against 18 for plain ECMWF."""
    if om is None or "wave_direction" not in om:
        return None
    ec = pd.to_numeric(om["wave_direction"], errors="coerce")
    ec.index = pd.to_datetime(ec.index, utc=True)
    ec = ec.dropna()
    out = ec + turn
    if measured is not None and len(ec):
        m = measured[(measured["dominant_period_s"] >= 9) & measured["wave_dir_deg_sin"].notna()]  # swell only
        seen = np.rad2deg(np.arctan2(m["wave_dir_deg_sin"], m["wave_dir_deg_cos"])).reindex(ec.index)
        off = ((seen - ec + 180) % 360 - 180).rolling("6h", min_periods=1).median()
        if off.notna().any():
            last = off.last_valid_index()
            age = np.clip((ec.index - last) / pd.Timedelta(hours=1), 0, None)
            past = off.where(ec.index <= last).fillna(turn)
            latest = float(off[last])
            out = ec + np.where(ec.index <= last, past, turn + np.exp(-age / 12) * (latest - turn))
    return out % 360


def add_swell_dir(buoy: dict, om: pd.DataFrame | None, measured: pd.DataFrame | None = None,
                  turn: float = 0) -> None:
    """Swell direction (deg, coming from) for every hour: the buoy's reading for the current hour,
    the direction out on the coast after that (the buoy-height model doesn't predict direction)."""
    d = coast_direction(om, measured, turn)
    for o in buoy.get("outlook", []):
        if o.get("coast_dir_deg") is not None:
            o["coast_dir_deg"] = round(o["coast_dir_deg"] + turn) % 360

    def coast(h):
        if d is None or not len(d):
            return None
        t = pd.Timestamp(h["time_utc"])
        j = d.index.get_indexer([t], method="nearest")[0]
        return int(round(float(d.iloc[j]))) % 360 if abs(d.index[j] - t) <= pd.Timedelta(hours=2) else None

    now_dir = None if buoy.get("stale") else (buoy.get("now") or {}).get("direction_deg")
    for i, h in enumerate(buoy["hours"] + buoy.get("hours_ext", [])):
        h["swell_dir_deg"] = now_dir if i == 0 and now_dir is not None else coast(h)
    for h in buoy.get("hours_past", []) + buoy["hours"] + buoy.get("hours_ext", []):
        for key, sp in h["spots"].items():
            if SPOTS[key].coast_dir_range is None or (v := coast(h)) is None:
                continue
            sp["swell_dir_deg"] = v
            if sp["tier"] != "flat" and SPOTS[key].wrong_coast_swell(v):
                sp["tier"] = "poor"
                sp["note"] = "; ".join(filter(None, [f"swell from {v}° on the coast misses this spot",
                                                     sp.get("note")]))


def build() -> dict:
    hourly = {s: to_hourly(load_station(s)) for s in STATIONS}
    start = pd.Timestamp.now(tz="UTC").floor("h") - pd.Timedelta(hours=12)
    tides_by, hilo_by, range_by = {}, {}, {}
    # Tide curve from local midnight today, so the day view can draw the whole day.
    start = min(start, pd.Timestamp.now(tz=LOCAL_TZ).normalize().tz_convert("UTC"))
    for target, tstation in TIDE_STATIONS.items():
        try:
            tides_by[target] = tides.hourly(start, hours=24 * (EXT_DAYS + 1), station=tstation)
            hl = tides.high_low(start - pd.Timedelta(hours=12), hours=12 + 24 * (EXT_DAYS + 1), station=tstation)
            day = hl["time_utc"].dt.tz_convert(LOCAL_TZ).dt.date
            range_by[target] = hl.groupby(day)["height_m"].agg(lambda x: x.max() - x.min()).to_dict()
            hilo_by[target] = hl[hl["time_utc"] >= start]
        except Exception:  # noqa: BLE001 - forecast still useful without tides
            log.exception("tide fetch failed for %s", tstation)
    om_by = {}
    for point in set(OUTLOOK_POINTS.values()):
        try:
            om_by[point] = outlook.forecast(point)
        except Exception:  # noqa: BLE001
            log.exception("ECMWF outlook fetch failed for %s", point)
    buoys = {}
    for station in TARGETS:
        try:
            winds = wind.hourly(station)
        except Exception:  # noqa: BLE001
            log.exception("wind fetch failed for %s", station)
            winds = None
        spot_winds = {}
        for spot in spots_for(station):
            if spot.key in wind.POINTS:
                try:
                    spot_winds[spot.key] = wind.hourly(spot.key)
                except Exception:  # noqa: BLE001 - no wind shown beats another place's wind
                    log.exception("wind fetch failed for %s", spot.key)
                    spot_winds[spot.key] = None
        buoys[station] = buoy_forecast(station, hourly, tides_by.get(station), winds,
                                       om_by.get(OUTLOOK_POINTS[station]), range_by.get(station), spot_winds)
        point = OUTLOOK_POINTS[station]
        add_swell_dir(buoys[station], om_by.get(point),
                      hourly.get("46041") if point in COAST_TURN else None, COAST_TURN.get(point, 0))
        for spot in spots_for(station):
            buoys[station].setdefault("days", {})[spot.key] = spot_days(buoys[station], spot.key)
        tc = tides_by.get(station)
        # Hourly tide heights (m) for the tide graph: [start time, values...].
        buoys[station]["tide_curve"] = None if tc is None else {
            "start_utc": tc.index[0].strftime("%Y-%m-%dT%H:%MZ"),
            "height_m": [None if pd.isna(v) else round(float(v), 2) for v in tc.to_numpy()]}
        hl = hilo_by.get(station)
        buoys[station]["tides"] = [] if hl is None else [
            {"time_utc": r.time_utc.strftime("%Y-%m-%dT%H:%MZ"), "height_m": r.height_m, "type": r.type}
            for r in hl.itertuples()]
    return {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ"),
        "order": TARGETS,
        "buoys": buoys,
        "spots": {k: {"name": s.name, "station": s.station, "kind": s.kind, "notes": s.notes,
                      "min_ft": round(s.min_height_m * M_TO_FT),
                      "good_ft": round(s.good_height_m * M_TO_FT),
                      "min_period_s": s.min_period_s,
                      "good_by_chance": s.good_chance is not None,
                      "high_tide_best": k in HIGH_TIDE_BEST,
                      "dir_range": list(s.swell_dir_range) if s.swell_dir_range else None}
                  for k, s in SPOTS.items()},
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    data = build()
    for station, b in data["buoys"].items():
        verify.archive(station, b.pop("_archive", []))
    SITE_DIR.mkdir(exist_ok=True)
    (SITE_DIR / "forecast.json").write_text(json.dumps(data, indent=1))
    for key, spot in SPOTS.items():
        hours = data["buoys"][spot.station]["hours"]
        nxt = [h for h in hours if h["spots"][key]["status"] == "waves"]
        log.info("%s: %s", key, f"waves from {nxt[0]['time_utc']}" if nxt else "flat next 48 h")


if __name__ == "__main__":
    main()
