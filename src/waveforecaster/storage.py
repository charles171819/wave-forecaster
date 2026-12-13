"""Store observations as monthly CSV files: data/raw/<station>/<YYYY-MM>.csv.

Why CSV in git instead of a database file? The GitHub Action commits new data
every hour. Plain-text CSVs produce small, readable diffs and the full history
stays versioned. `build_sqlite` turns them into a SQLite database for analysis.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

from .config import DB_PATH, RAW_DIR
from .ndbc import OUTPUT_COLUMNS

TIME_FORMAT = "%Y-%m-%dT%H:%M:%SZ"


def _read_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["time_utc"] = pd.to_datetime(df["time_utc"], utc=True)
    return df


def merge_observations(station: str, new: pd.DataFrame, raw_dir: Path = RAW_DIR) -> int:
    """Merge new rows into the station's monthly files. Returns rows added.

    Existing rows win for timestamps already stored, except where the stored
    value is missing and the new feed now has it (NDBC sometimes back-fills).
    """
    if new.empty:
        return 0
    station_dir = raw_dir / station
    station_dir.mkdir(parents=True, exist_ok=True)
    added = 0

    for month, chunk in new.groupby(new["time_utc"].dt.strftime("%Y-%m")):
        path = station_dir / f"{month}.csv"
        if path.exists():
            old = _read_csv(path)
            added += int((~chunk["time_utc"].isin(old["time_utc"])).sum())
            merged = (
                pd.concat([old, chunk])
                .groupby("time_utc", as_index=False)
                .first()  # first non-null value per column, preferring stored rows
            )
        else:
            added += len(chunk)
            merged = chunk
        merged = merged[OUTPUT_COLUMNS].sort_values("time_utc")
        merged.to_csv(path, index=False, date_format=TIME_FORMAT, float_format="%g")
    return added


def load_station(station: str, raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Load every stored observation for a station, oldest first."""
    files = sorted((raw_dir / station).glob("*.csv"))
    if not files:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)
    df = pd.concat([_read_csv(f) for f in files], ignore_index=True)
    return df.sort_values("time_utc").reset_index(drop=True)


def build_sqlite(stations: list[str], raw_dir: Path = RAW_DIR, db_path: Path = DB_PATH) -> Path:
    """Rebuild a SQLite database (one `observations` table) from the CSVs."""
    frames = []
    for station in stations:
        df = load_station(station, raw_dir)
        df.insert(0, "station", station)
        frames.append(df)
    all_obs = pd.concat(frames, ignore_index=True)
    all_obs["time_utc"] = all_obs["time_utc"].dt.strftime(TIME_FORMAT)

    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        all_obs.to_sql("observations", conn, if_exists="replace", index=False)
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_obs ON observations (station, time_utc)"
        )
    return db_path
