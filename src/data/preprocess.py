from __future__ import annotations

import numpy as np
import pandas as pd

CITIES = ["manila", "cavite", "laguna", "batangas", "rizal", "clark"]
WEATHER_VARS = [
    "temperature_2m",
    "relative_humidity_2m",
    "cloud_cover",
    "precipitation",
    "shortwave_radiation",
]

def clean_demand(raw_demand: pd.DataFrame) -> pd.DataFrame:
    """Reshape wide NGCP demand (DATE + hours 1..24) to long hourly timestamps (00:00..23:00)."""
    df_demand = raw_demand.drop(columns=["Unnamed: 25", "Spot Peak"], errors="ignore").copy()
    df_demand["DATE"] = pd.to_datetime(df_demand["DATE"])

    df_demand = df_demand.melt(id_vars=["DATE"], var_name="hour", value_name="demand")
    df_demand["hour"] = df_demand["hour"].astype(int)
    df_demand["time"] = df_demand["DATE"] + pd.to_timedelta(df_demand["hour"] - 1, unit="h")

    return (
        df_demand[["time", "demand"]]
        .sort_values("time")
        .reset_index(drop=True)
    )


def clean_weather(raw_weather: pd.DataFrame) -> pd.DataFrame:
    """Parse weather timestamps and sort chronologically."""
    df_weather = raw_weather.copy()
    df_weather["time"] = pd.to_datetime(df_weather["time"], format="%m/%d/%Y %H:%M")
    return df_weather.sort_values("time").reset_index(drop=True)


def clean_holidays(
    raw_holidays: pd.DataFrame, start_year: int = 2013, end_year: int = 2025
) -> pd.DataFrame:
    """Normalize holiday dates, filter to [start_year, end_year], and combine same-day names."""
    df_holidays = raw_holidays.copy()
    df_holidays["date"] = pd.to_datetime(df_holidays["date"]).dt.normalize()
    return (
        df_holidays[df_holidays["date"].dt.year.between(start_year, end_year)]
        .groupby("date", as_index=False)["holiday"]
        .agg(" / ".join)
    )


def build_master_dataset(
    df_demand: pd.DataFrame,
    df_weather: pd.DataFrame,
    df_holidays: pd.DataFrame,
    cities: list[str] = CITIES,
    weather_vars: list[str] = WEATHER_VARS,
) -> pd.DataFrame:
    """Join cleaned demand, weather, and holidays, add calendar/regional features and outage_flag."""
    df = df_demand.merge(df_weather, on="time", how="inner", validate="one_to_one")

    df["date"] = df["time"].dt.normalize()
    df["hour"] = df["time"].dt.hour
    df["dow"] = df["time"].dt.dayofweek
    df["month"] = df["time"].dt.month
    df["year"] = df["time"].dt.year
    df["is_weekend"] = (df["dow"] >= 5).astype(int)

    df = df.merge(df_holidays, on="date", how="left", validate="many_to_one")
    df["is_holiday"] = df["holiday"].notna()
    df["day_type"] = np.where(
        df["is_holiday"], "Holiday", np.where(df["is_weekend"] == 1, "Weekend", "Weekday")
    )

    for var in weather_vars:
        city_cols = [f"{var}_{c}" for c in cities]
        df[f"{var}_mean"] = df[city_cols].mean(axis=1)

    ref_median = df.groupby(["year", "dow", "hour"])["demand"].transform("median")
    df["outage_flag"] = ((df["demand"] / ref_median) < 0.60) & (~df["is_holiday"])

    return df.set_index("time").sort_index()
