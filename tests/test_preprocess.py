import pandas as pd

from src.data.preprocess import (
    build_master_dataset,
    clean_demand,
    clean_holidays,
    clean_weather,
)


def test_clean_demand_reshapes_and_shifts_hours():
    raw = pd.DataFrame(
        {
            "DATE": ["2024-01-01"],
            1: [8000.0],
            2: [7900.0],
            24: [8500.0],
            "Unnamed: 25": [None],
            "Spot Peak": [9000.0],
        }
    )

    result = clean_demand(raw)

    assert list(result.columns) == ["time", "demand"]
    assert len(result) == 3
    assert result["time"].iloc[0] == pd.Timestamp("2024-01-01 00:00:00")
    assert result["time"].iloc[1] == pd.Timestamp("2024-01-01 01:00:00")
    assert result["time"].iloc[2] == pd.Timestamp("2024-01-01 23:00:00")
    assert result["demand"].tolist() == [8000.0, 7900.0, 8500.0]


def test_clean_weather_parses_and_sorts_timestamps():
    raw = pd.DataFrame(
        {
            "time": ["01/01/2024 02:00", "01/01/2024 00:00"],
            "temperature_2m_manila": [27.0, 25.0],
        }
    )

    result = clean_weather(raw)

    assert pd.api.types.is_datetime64_any_dtype(result["time"])
    assert result["time"].tolist() == [
        pd.Timestamp("2024-01-01 00:00:00"),
        pd.Timestamp("2024-01-01 02:00:00"),
    ]
    assert result["temperature_2m_manila"].tolist() == [25.0, 27.0]


def test_clean_holidays_filters_years_and_combines_same_day():
    raw = pd.DataFrame(
        {
            "date": ["2012-12-31", "2024-01-01", "2024-01-01", "2026-01-01"],
            "holiday": ["Old", "New Year", "Special Day", "Future"],
        }
    )

    result = clean_holidays(raw, start_year=2013, end_year=2025)

    assert len(result) == 1
    assert result["date"].iloc[0] == pd.Timestamp("2024-01-01")
    assert result["holiday"].iloc[0] == "New Year / Special Day"


def test_build_master_dataset_joins_aggregates_and_flags_outages():
    times = pd.to_datetime(
        [
            "2024-01-01 00:00:00",  # Monday (Holiday)
            "2024-01-08 00:00:00",  # Monday (Weekday, normal)
            "2024-01-15 00:00:00",  # Monday (Weekday, outage < 60% of median)
        ]
    )
    df_demand = pd.DataFrame({"time": times, "demand": [9000.0, 10000.0, 4000.0]})
    df_weather = pd.DataFrame(
        {
            "time": times,
            "temperature_2m_manila": [26.0, 27.0, 28.0],
            "temperature_2m_cavite": [24.0, 25.0, 26.0],
        }
    )
    df_holidays = pd.DataFrame(
        {"date": [pd.Timestamp("2024-01-01")], "holiday": ["New Year"]}
    )

    master = build_master_dataset(
        df_demand,
        df_weather,
        df_holidays,
        cities=["manila", "cavite"],
        weather_vars=["temperature_2m"],
    )

    assert len(master) == 3
    assert master["temperature_2m_mean"].tolist() == [25.0, 26.0, 27.0]
    assert master["day_type"].tolist() == ["Holiday", "Weekday", "Weekday"]
    assert master["outage_flag"].tolist() == [False, False, True]
