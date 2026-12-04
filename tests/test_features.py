import numpy as np
import pandas as pd

from src.features.build_features import FEATURES, TARGET, build_features


def _make_hourly_master(n_hours: int = 200) -> pd.DataFrame:
    times = pd.date_range("2025-01-01", periods=n_hours, freq="h")
    return pd.DataFrame(
        {
            "demand": np.arange(n_hours, dtype=float),
            "hour": times.hour,
            "dow": times.day_of_week,
            "month": times.month,
            "is_weekend": (times.day_of_week >= 5).astype(int),
            "is_holiday": [i % 48 == 0 for i in range(n_hours)],
            "temperature_2m_mean": np.full(n_hours, 28.0),
            "relative_humidity_2m_mean": np.full(n_hours, 75.0),
            "shortwave_radiation_mean": np.full(n_hours, 200.0),
        },
        index=times,
    )


def test_build_features_computes_lags_rolling_and_drops_warmup():
    df = _make_hourly_master(200)

    result = build_features(df)

    assert len(result) == 200 - 168
    assert result[FEATURES + [TARGET]].isna().sum().sum() == 0

    first_row = result.iloc[0]
    assert first_row["demand"] == 168.0
    assert first_row["lag_24"] == 144.0
    assert first_row["lag_48"] == 120.0
    assert first_row["lag_168"] == 0.0
    assert first_row["roll_24"] == np.mean(np.arange(144, 168))
    assert first_row["roll_168"] == np.mean(np.arange(0, 168))
    assert first_row["is_holiday_int"] in (0, 1)


def test_build_features_sorts_chronologically_and_prevents_leakage():
    df = _make_hourly_master(180)
    shuffled = df.sample(frac=1.0, random_state=42)

    res_base = build_features(shuffled, dropna=False)

    df_modified = df.copy()
    df_modified.iloc[-1, df_modified.columns.get_loc("demand")] = 99999.0
    res_mod = build_features(df_modified, dropna=False)

    assert res_base.index.is_monotonic_increasing
    assert res_base["roll_24"].iloc[-1] == res_mod["roll_24"].iloc[-1]
    assert res_base["roll_168"].iloc[-1] == res_mod["roll_168"].iloc[-1]
    assert res_base["lag_24"].iloc[-1] == res_mod["lag_24"].iloc[-1]
