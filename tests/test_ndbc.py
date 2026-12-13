from pathlib import Path

import pandas as pd

from waveforecaster.ndbc import OUTPUT_COLUMNS, parse_realtime

FIXTURES = Path(__file__).parent / "fixtures"


def test_parse_realtime_columns_and_order():
    df = parse_realtime((FIXTURES / "46267_sample.txt").read_text())
    assert list(df.columns) == OUTPUT_COLUMNS
    assert len(df) == 38  # 40 lines minus 2 header lines
    assert df["time_utc"].is_monotonic_increasing
    assert str(df["time_utc"].dt.tz) == "UTC"


def test_parse_realtime_values_and_missing():
    df = parse_realtime((FIXTURES / "46267_sample.txt").read_text())
    newest = df.iloc[-1]
    assert newest["time_utc"] == pd.Timestamp("2026-12-13 06:00", tz="UTC")
    assert newest["wave_height_m"] == 0.4
    assert newest["dominant_period_s"] == 12
    assert pd.isna(newest["wind_speed_ms"])  # "MM" -> NaN


def test_parse_empty_feed():
    text = "#YY  MM DD hh mm WVHT\n#yr  mo dy hr mn m\n"
    assert parse_realtime(text).empty
