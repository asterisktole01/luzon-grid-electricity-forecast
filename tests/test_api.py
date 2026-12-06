"""Unit and integration tests for the Luzon Grid Electricity Demand Forecast FastAPI app."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from src.app.app import app
from src.features.build_features import FEATURES

# Gradio's internal Windows ProactorEventLoop leaves transient sockets on import;
# filter those third-party ResourceWarnings so strict `-W error` stays green.
pytestmark = pytest.mark.filterwarnings(
    "ignore::ResourceWarning",
    "ignore::pytest.PytestUnraisableExceptionWarning",
)

# Reusable FastAPI test client (calls endpoints in-memory without starting a live server).
client = TestClient(app)


def _sample_record(hour: int = 14) -> dict[str, int | float]:
    """Return a realistic single-hour Luzon Grid feature dictionary for API tests."""
    return {
        "hour": hour,
        "dow": 2,
        "month": 5,
        "is_weekend": 0,
        "is_holiday_int": 0,
        "lag_24": 12450.0,
        "lag_48": 12300.0,
        "lag_168": 12100.0,
        "roll_24": 10800.0,
        "roll_168": 10550.0,
        "temperature_2m_mean": 33.2,
        "relative_humidity_2m_mean": 62.5,
        "shortwave_radiation_mean": 680.0,
    }


def test_health_check_returns_model_metadata():
    """GET / should return 200 OK with loaded model metadata and all 13 feature names."""
    response = client.get("/")
    assert response.status_code == 200

    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["n_features"] == len(FEATURES)
    assert body["features"] == FEATURES


def test_predict_single_record():
    """POST /predict with a single DemandFeatures object should return valid point & quantile forecasts."""
    response = client.post("/predict", json=_sample_record())
    assert response.status_code == 200

    body = response.json()
    assert body["count"] == 1
    assert len(body["predictions"]) == 1

    pred = body["predictions"][0]
    expected_keys = {
        "predicted_demand_mw",
        "p10_mw",
        "p50_mw",
        "p90_mw",
        "uncertainty_band_mw",
        "peak_alert",
    }
    assert set(pred.keys()) == expected_keys

    # Quantiles should be ordered (P10 <= P50 <= P90) and band width should match P90 - P10.
    assert pred["predicted_demand_mw"] > 0.0
    assert pred["p10_mw"] <= pred["p50_mw"] <= pred["p90_mw"]
    assert pred["uncertainty_band_mw"] == round(pred["p90_mw"] - pred["p10_mw"], 2)
    assert isinstance(pred["peak_alert"], bool)


def test_predict_batch_24_hours():
    """POST /predict with a 24-hour PredictRequest batch should return 24 ordered forecasts."""
    batch_payload = {"records": [_sample_record(hour=h) for h in range(24)]}
    response = client.post("/predict", json=batch_payload)
    assert response.status_code == 200

    body = response.json()
    assert body["count"] == 24
    assert len(body["predictions"]) == 24
    assert all(item["predicted_demand_mw"] > 0.0 for item in body["predictions"])


def test_predict_rejects_invalid_and_missing_fields():
    """POST /predict should return 422 Unprocessable Entity for schema violations."""
    # 1. Hour outside valid 0..23 range
    invalid_hour = {**_sample_record(), "hour": 25}
    assert client.post("/predict", json=invalid_hour).status_code == 422

    # 2. Negative historical demand lag
    negative_lag = {**_sample_record(), "lag_24": -500.0}
    assert client.post("/predict", json=negative_lag).status_code == 422

    # 3. Missing required feature column
    missing_feature = _sample_record()
    missing_feature.pop("temperature_2m_mean")
    assert client.post("/predict", json=missing_feature).status_code == 422

    # 4. Empty batch payload (min_length=1 violated)
    assert client.post("/predict", json={"records": []}).status_code == 422


def test_gradio_ui_is_mounted():
    """GET /ui should serve the mounted Gradio web interface (200 OK)."""
    response = client.get("/ui", follow_redirects=True)
    assert response.status_code == 200


# === UI HELPER TESTS (src/app/ui.py) ===
def test_classify_load_tier_boundaries():
    """Load tiers should switch exactly at the ELEVATED and PEAK thresholds."""
    from src.app.ui import ELEVATED_THRESHOLD_MW, PEAK_THRESHOLD_MW, classify_load

    assert classify_load(ELEVATED_THRESHOLD_MW - 0.01)[0] == "NORMAL"
    assert classify_load(ELEVATED_THRESHOLD_MW)[0] == "ELEVATED"
    assert classify_load(PEAK_THRESHOLD_MW - 0.01)[0] == "ELEVATED"
    assert classify_load(PEAK_THRESHOLD_MW)[0] == "PEAK"


def test_render_monitoring_html_and_chart():
    """Monitoring UI helpers should render both empty and populated states cleanly."""
    from matplotlib.figure import Figure

    from src.app.ui import build_monitoring_chart, render_monitoring_html

    empty_metrics = {"n_matched": 0, "records": []}
    assert "No matched forecast" in render_monitoring_html(empty_metrics)
    assert isinstance(build_monitoring_chart(empty_metrics), Figure)

    populated_metrics = {
        "n_matched": 2,
        "mape_pct": 1.14,
        "peak_mape_pct": 3.17,
        "mae_mw": 113.0,
        "p10_p90_coverage_pct": 75.0,
        "records": [
            {
                "time": "2026-12-05 00:00:00",
                "actual_mw": 9000.0,
                "predicted_demand_mw": 9100.0,
                "p10_mw": 8900.0,
                "p50_mw": 9100.0,
                "p90_mw": 9300.0,
            },
            {
                "time": "2026-12-05 01:00:00",
                "actual_mw": 8800.0,
                "predicted_demand_mw": 8750.0,
                "p10_mw": 8600.0,
                "p50_mw": 8750.0,
                "p90_mw": 8950.0,
            },
        ],
    }
    html_out = render_monitoring_html(populated_metrics)
    for label in ("Rolling MAPE", "Peak MAPE", "MAE", "P10–P90 Coverage"):
        assert label in html_out
    assert isinstance(build_monitoring_chart(populated_metrics), Figure)
