from __future__ import annotations

import pandas as pd

FEATURES: list[str] = [
    "hour",
    "dow",
    "month",
    "is_weekend",
    "is_holiday_int",
    "lag_24",
    "lag_48",
    "lag_168",
    "roll_24",
    "roll_168",
    "temperature_2m_mean",
    "relative_humidity_2m_mean",
    "shortwave_radiation_mean",
]
TARGET: str = "demand"


def build_features(df: pd.DataFrame, dropna: bool = True) -> pd.DataFrame:
    """Apply leak-free lag, rolling, and calendar feature engineering."""
    dfm = df.copy()
    if "time" in dfm.columns:
        dfm["time"] = pd.to_datetime(dfm["time"])
        dfm = dfm.set_index("time")
    dfm = dfm.sort_index()

    dfm["lag_24"] = dfm["demand"].shift(24)
    dfm["lag_48"] = dfm["demand"].shift(48)
    dfm["lag_168"] = dfm["demand"].shift(168)
    dfm["roll_24"] = dfm["demand"].shift(1).rolling(24).mean()
    dfm["roll_168"] = dfm["demand"].shift(1).rolling(168).mean()
    dfm["is_holiday_int"] = dfm["is_holiday"].astype(int)

    if dropna:
        dfm = dfm.dropna(subset=FEATURES + [TARGET]).copy()

    return dfm
