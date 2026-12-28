import numpy as np
import pandas as pd

from waveforecaster.features import HORIZONS, build_dataset, to_hourly


def synthetic(start="2024-01-01", hours=200, step="30min", dir_deg=300.0):
    t = pd.date_range(start, periods=hours * 2, freq=step, tz="UTC")
    n = len(t)
    return pd.DataFrame({
        "time_utc": t,
        "wave_height_m": 1 + 0.5 * np.sin(np.arange(n) / 10),
        "dominant_period_s": 10.0, "average_period_s": 5.0,
        "wind_speed_ms": 5.0, "wind_gust_ms": 7.0, "pressure_hpa": 1015.0,
        "wave_dir_deg": dir_deg, "wind_dir_deg": 270.0,
    })


def test_hourly_direction_averaging_wraps():
    df = synthetic(hours=2)
    df["wave_dir_deg"] = [350, 10, 350, 10]
    h = to_hourly(df)
    deg = np.rad2deg(np.arctan2(h["wave_dir_deg_sin"], h["wave_dir_deg_cos"])) % 360
    assert np.allclose(np.minimum(deg, 360 - deg), 0, atol=1e-6)


def test_targets_are_future_values_and_no_leakage():
    hourly = {s: to_hourly(synthetic()) for s in ["46267", "46087", "46088", "46041"]}
    ds = build_dataset(hourly)
    wv = hourly["46267"]["wave_height_m"]
    for hz in HORIZONS:
        assert np.allclose(ds[f"y_wvht_{hz}h"].iloc[:-hz], wv.shift(-hz).iloc[:-hz])
    # Lag features look backwards only.
    assert np.isnan(ds["t_wvht_lag24"].iloc[0])
    assert ds["t_wvht_lag1"].iloc[5] == wv.iloc[4]


def test_spot_rules():
    from waveforecaster.spots import SPOTS

    elwha, crescent = SPOTS["elwha"], SPOTS["crescent"]
    # Big but short-period wind chop: flat at both.
    assert not crescent.has_waves(1.0, 6.0, 300) and not elwha.has_waves(1.0, 6.0, 300)
    # Real swell from the west-northwest: waves at both.
    assert crescent.has_waves(0.8, 12.0, 300) and elwha.has_waves(0.8, 12.0, 300)
    # Swell from the east: the point break needs 270°+.
    assert crescent.has_waves(0.8, 12.0, 300) and not elwha.has_waves(0.8, 12.0, 80)
    # Too small.
    assert not crescent.has_waves(0.4, 12.0)


def test_tide_note_close_out():
    from waveforecaster.spots import SPOTS, tide_note

    c = SPOTS["crescent"]
    assert "close out" in tide_note(c, 1.6, 2.0)
    assert "biggest" in tide_note(c, 0.8, 2.0)
    assert tide_note(c, 1.6, 0.5) is None
    assert tide_note(SPOTS["elwha"], 1.6, 2.0) is None


def test_long_period_note():
    from waveforecaster.spots import period_note

    assert period_note(16) and period_note(12) is None


def test_wind_note():
    from waveforecaster.wind import wind_note

    assert wind_note(5, 90) is None
    assert "east" in wind_note(12, 90)
    assert "chop" in wind_note(15, 280)


def test_gusty_onshore_and_leftover_chop():
    import pandas as pd

    from waveforecaster.wind import leftover_chop, strong_onshore

    assert strong_onshore(9, 280, gust_kt=13) and not strong_onshore(9, 280, gust_kt=10)
    t = pd.Timestamp("2026-12-13T20:00Z")
    winds = pd.DataFrame({"wind_kt": [16, 6], "gust_kt": [22, 8], "wind_dir_deg": [290, 290]},
                         index=[t - pd.Timedelta(hours=3), t])
    assert leftover_chop(winds, t)


def test_alerts_dedupe_and_upgrade():
    from waveforecaster.alerts import new_alerts

    g = [{"spot": "elwha", "date": "2026-12-19", "confirmed": True}]
    assert new_alerts(g, {}) == g
    assert new_alerts(g, {"elwha|2026-12-19": "heads-up"}) == g
    assert new_alerts(g, {"elwha|2026-12-19": "confirmed"}) == []


def test_verify_score_and_correction():
    import pandas as pd

    from waveforecaster import verify

    t = pd.date_range("2026-12-01", periods=100, freq="h", tz="UTC")
    v = pd.DataFrame({"issued_utc": t, "valid_utc": t + pd.Timedelta(hours=24), "lead_h": 24,
                      "wave_m": 1.2, "wave_lo_m": 0.8, "wave_hi_m": 1.6, "obs": 1.0, "obs_at_issue": 0.7})
    sc = verify.score(v)["24h"]
    assert sc["n"] == 100 and abs(sc["bias_m"] - 0.2) < 1e-9 and sc["mae_persistence"] == 0.3
    corr = verify.correction({"24h": sc})
    assert 0 < corr[24] < 0.2 and corr[6] == 0.0  # shrunk; no data at 6 h
    assert verify.correction({"24h": dict(sc, n=10)})[24] == 0.0  # too few


def test_twin_rivers_works_on_the_dec_27_swell():
    from waveforecaster.spots import SPOTS, size_label
    twin = SPOTS["twin"]
    assert twin.has_waves(0.65, 13.0, 300) and size_label(0.65, twin, 13.0) == "good size"
    assert not twin.has_waves(1.0, 14.0, 240)
