from __future__ import annotations

import io

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.dummy import DummyRegressor

from src.app import app as app_module

# Filter Gradio's Windows ProactorEventLoop socket warnings triggered on `src.app.app` import.
pytestmark = pytest.mark.filterwarnings(
    "ignore::ResourceWarning",
    "ignore::pytest.PytestUnraisableExceptionWarning",
)
from src.data.iemop_client import (
    compute_monitoring_metrics,
    load_recent_actuals,
    parse_iemop_rtd_csv,
    upsert_actuals,
    upsert_predictions,
)
from urllib.error import HTTPError

from src.data import weather_client
from src.data.weather_client import (
    OPEN_METEO_ARCHIVE_URL,
    OPEN_METEO_FORECAST_URL,
    fetch_luzon_weather_forecast,
    get_next_24h_date_window,
    parse_open_meteo_response,
)
from src.features.build_features import FEATURES, TARGET
from src.serving.inference import predict_next_24h


def _make_dummy_bundle(path) -> None:
    X = np.zeros((10, len(FEATURES)))
    y = np.full(10, 9500.0)
    pt = DummyRegressor(strategy="constant", constant=9500.0).fit(X, y)
    p10 = DummyRegressor(strategy="constant", constant=9200.0).fit(X, y)
    p50 = DummyRegressor(strategy="constant", constant=9500.0).fit(X, y)
    p90 = DummyRegressor(strategy="constant", constant=9800.0).fit(X, y)
    joblib.dump(
        {
            "point_model": pt,
            "quantile_models": {"P10": p10, "P50": p50, "P90": p90},
            "features": FEATURES,
            "target": TARGET,
            "split_date": "2025-01-01",
        },
        path,
    )


def test_parse_open_meteo_response_averages_six_cities():
    times = ["2026-12-06T00:00", "2026-12-06T01:00"]
    payload = [
        {
            "hourly": {
                "time": times,
                "temperature_2m": [26.0 + i, 27.0 + i],
                "relative_humidity_2m": [80.0, 78.0],
                "shortwave_radiation": [0.0, 100.0],
            }
        }
        for i in range(6)
    ]

    df = parse_open_meteo_response(payload)

    assert len(df) == 2
    assert df["temperature_2m_mean"].tolist() == [28.5, 29.5]
    assert df["relative_humidity_2m_mean"].tolist() == [80.0, 78.0]
    assert df["shortwave_radiation_mean"].tolist() == [0.0, 100.0]


def test_get_next_24h_date_window_from_csv_history():
    # Full day ending at 23:00 -> next 24h falls cleanly on the single next calendar day
    full_day_hist = pd.DataFrame({"time": pd.date_range("2026-11-28 00:00:00", "2026-12-04 23:00:00", freq="h")})
    assert get_next_24h_date_window(full_day_hist) == ("2026-12-05", "2026-12-05")

    # Partial day ending at 14:00 -> next 24h spans 2026-12-04 15:00 through 2026-12-05 14:00
    partial_hist = pd.DataFrame({"time": pd.date_range("2026-11-28 00:00:00", "2026-12-04 14:00:00", freq="h")})
    assert get_next_24h_date_window(partial_hist) == ("2026-12-04", "2026-12-05")


def test_fetch_luzon_weather_uses_date_window_and_archive_fallback(monkeypatch):
    calls: list[tuple[str, dict]] = []
    sample_payload = [
        {
            "hourly": {
                "time": ["2025-05-10T00:00", "2025-05-10T01:00"],
                "temperature_2m": [30.0, 31.0],
                "relative_humidity_2m": [70.0, 68.0],
                "shortwave_radiation": [0.0, 120.0],
            }
        }
        for _ in range(6)
    ]

    def fake_fetch(base_url: str, query_params: dict, timeout: int):
        calls.append((base_url, dict(query_params)))
        if base_url == OPEN_METEO_FORECAST_URL and query_params.get("start_date") == "2025-05-10":
            raise HTTPError(base_url, 400, "Out of forecast range", hdrs=None, fp=None)
        return sample_payload

    monkeypatch.setattr(weather_client, "_fetch_open_meteo_json", fake_fetch)

    df = fetch_luzon_weather_forecast(start_date="2025-05-10", end_date="2025-05-10")
    assert len(df) == 2
    assert len(calls) == 2
    assert calls[0][0] == OPEN_METEO_FORECAST_URL
    assert calls[0][1]["start_date"] == "2025-05-10"
    assert calls[0][1]["end_date"] == "2025-05-10"
    assert "forecast_days" not in calls[0][1]
    assert calls[1][0] == OPEN_METEO_ARCHIVE_URL


def test_parse_iemop_rtd_csv_filters_luzon_and_aggregates_hourly():
    csv_text = (
        "RUN_TIME,REGION_NAME,DEMAND\n"
        "2026-12-06 00:05:00,LUZON,9000\n"
        "2026-12-06 00:10:00,LUZON,9200\n"
        "2026-12-06 00:05:00,VISAYAS,2000\n"
        "2026-12-06 01:00:00,LUZON,8800\n"
    )
    hourly = parse_iemop_rtd_csv(io.StringIO(csv_text))

    assert len(hourly) == 2
    assert hourly["demand_mw"].tolist() == [9100.0, 8800.0]


def test_sqlite_monitoring_store_and_metrics(tmp_path):
    db_path = tmp_path / "monitoring.db"
    times = pd.date_range("2026-12-01 00:00:00", periods=4, freq="h")

    actuals = pd.DataFrame({"time": times, "demand_mw": [9000.0, 9200.0, 9400.0, 9600.0]})
    preds = pd.DataFrame(
        {
            "time": times,
            "predicted_demand_mw": [9090.0, 9200.0, 9400.0, 9504.0],
            "p10_mw": [8800.0, 9000.0, 9200.0, 9300.0],
            "p50_mw": [9090.0, 9200.0, 9400.0, 9504.0],
            "p90_mw": [9300.0, 9400.0, 9600.0, 9700.0],
        }
    )

    assert upsert_actuals(actuals, db_path=db_path) == 4
    assert upsert_predictions(preds, db_path=db_path) == 4
    assert len(load_recent_actuals(hours=2, db_path=db_path)) == 2

    metrics = compute_monitoring_metrics(days=30, db_path=db_path)
    assert metrics["n_matched"] == 4
    assert metrics["mape_pct"] == 0.5
    assert metrics["p10_p90_coverage_pct"] == 100.0


def test_predict_next_24h_recursive_forecast(tmp_path):
    model_path = tmp_path / "model.joblib"
    _make_dummy_bundle(model_path)

    hist_times = pd.date_range("2026-11-29 00:00:00", periods=168, freq="h")
    history_df = pd.DataFrame({"time": hist_times, "demand_mw": np.full(168, 9000.0)})

    weather_times = pd.date_range("2026-12-06 00:00:00", periods=24, freq="h")
    weather_df = pd.DataFrame(
        {
            "time": weather_times,
            "temperature_2m_mean": np.full(24, 29.0),
            "relative_humidity_2m_mean": np.full(24, 75.0),
            "shortwave_radiation_mean": np.full(24, 300.0),
        }
    )

    forecasts = predict_next_24h(
        history_df,
        weather_df,
        holiday_dates=set(),
        model_path=model_path,
    )

    assert len(forecasts) == 24
    assert forecasts[0]["time"] == "2026-12-06 00:00:00"
    assert forecasts[-1]["time"] == "2026-12-06 23:00:00"
    assert forecasts[0]["predicted_demand_mw"] == 9500.0


def test_live_api_endpoints(tmp_path, monkeypatch):
    db_path = tmp_path / "monitoring.db"
    hist_times = pd.date_range("2026-11-29 00:00:00", periods=168, freq="h")
    weather_times = pd.date_range("2026-12-06 00:00:00", periods=24, freq="h")

    upsert_actuals(
        pd.DataFrame({"time": hist_times, "demand_mw": np.full(168, 9000.0)}),
        db_path=db_path,
    )
    model_path = tmp_path / "model.joblib"
    _make_dummy_bundle(model_path)

    monkeypatch.setattr(app_module, "load_recent_actuals", lambda hours=168: load_recent_actuals(hours=hours, db_path=db_path))
    monkeypatch.setattr(app_module, "compute_monitoring_metrics", lambda days=30: compute_monitoring_metrics(days=days, db_path=db_path))
    monkeypatch.setattr(app_module, "upsert_actuals", lambda df, source="iemop_csv": upsert_actuals(df, db_path=db_path, source=source))
    monkeypatch.setattr(app_module, "upsert_predictions", lambda df: upsert_predictions(df, db_path=db_path))
    captured_weather_args: dict[str, str | None] = {}

    def fake_weather(forecast_days=2, start_date=None, end_date=None):
        captured_weather_args["start_date"] = start_date
        captured_weather_args["end_date"] = end_date
        return pd.DataFrame(
            {
                "time": weather_times,
                "temperature_2m_mean": np.full(24, 29.0),
                "relative_humidity_2m_mean": np.full(24, 75.0),
                "shortwave_radiation_mean": np.full(24, 300.0),
            }
        )

    monkeypatch.setattr(app_module, "fetch_luzon_weather_forecast", fake_weather)
    monkeypatch.setattr(
        app_module,
        "predict_next_24h",
        lambda h_df, w_df: predict_next_24h(h_df, w_df, holiday_dates=set(), model_path=model_path),
    )

    client = TestClient(app_module.app)

    r_metrics = client.get("/live/metrics")
    assert r_metrics.status_code == 200
    assert r_metrics.json()["n_matched"] == 0

    r_fc = client.post("/live/forecast-24h")
    assert r_fc.status_code == 200
    assert r_fc.json()["count"] == 24
    assert r_fc.json()["weather_window"] == {"start_date": "2026-12-06", "end_date": "2026-12-06"}
    assert captured_weather_args == {"start_date": "2026-12-06", "end_date": "2026-12-06"}

    csv_bytes = b"RUN_TIME,REGION_NAME,DEMAND\n2026-12-06 00:00:00,LUZON,9450\n"
    r_up = client.post("/live/upload-iemop", files={"file": ("rtd.csv", csv_bytes, "text/csv")})
    assert r_up.status_code == 200
    assert r_up.json()["rows_ingested"] == 1
    assert r_up.json()["metrics"]["n_matched"] == 1
