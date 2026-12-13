from pathlib import Path

import numpy as np
import pandas as pd

from waveforecaster.ndbc import parse_realtime
from waveforecaster.storage import build_sqlite, load_station, merge_observations

FIXTURES = Path(__file__).parent / "fixtures"


def sample() -> pd.DataFrame:
    return parse_realtime((FIXTURES / "46267_sample.txt").read_text())


def test_merge_is_idempotent(tmp_path):
    df = sample()
    assert merge_observations("46267", df, tmp_path) == len(df)
    assert merge_observations("46267", df, tmp_path) == 0
    assert len(load_station("46267", tmp_path)) == len(df)


def test_merge_backfills_missing_values(tmp_path):
    df = sample()
    gappy = df.copy()
    gappy.loc[gappy.index[-1], "wave_height_m"] = np.nan
    merge_observations("46267", gappy, tmp_path)
    merge_observations("46267", df, tmp_path)
    stored = load_station("46267", tmp_path)
    assert stored["wave_height_m"].iloc[-1] == df["wave_height_m"].iloc[-1]


def test_build_sqlite(tmp_path):
    merge_observations("46267", sample(), tmp_path)
    db = build_sqlite(["46267"], tmp_path, tmp_path / "test.sqlite")
    import sqlite3

    with sqlite3.connect(db) as conn:
        (n,) = conn.execute("SELECT COUNT(*) FROM observations").fetchone()
    assert n == len(sample())
