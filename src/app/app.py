from __future__ import annotations

import gradio as gr
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, ConfigDict, Field

from src.app.ui import UI_CSS, build_gradio_ui, build_theme
from src.data.iemop_client import (
    compute_monitoring_metrics,
    load_recent_actuals,
    parse_iemop_rtd_csv,
    upsert_actuals,
    upsert_predictions,
)
from src.data.weather_client import fetch_luzon_weather_forecast, get_next_24h_date_window
from src.serving.inference import load_model_bundle, predict_demand, predict_next_24h

# === FASTAPI APPLICATION ===
app = FastAPI(
    title="Luzon Grid Electricity Demand Forecast API",
    version="0.1.0",
    description=(
        "Predicts hourly Luzon Grid electricity demand (MW) with point forecasts, "
        "P10/P50/P90 quantile uncertainty bounds, and peak-load alerts."
    ),
)


# === PYDANTIC REQUEST & RESPONSE SCHEMAS ===
class DemandFeatures(BaseModel):
    """Input schema validating the 13 engineered features required by the model."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "hour": 14,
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
        }
    )

    # Calendar & holiday features
    hour: int = Field(..., ge=0, le=23, description="Hour of day (0-23)")
    dow: int = Field(..., ge=0, le=6, description="Day of week (0=Monday, 6=Sunday)")
    month: int = Field(..., ge=1, le=12, description="Calendar month (1-12)")
    is_weekend: int = Field(..., ge=0, le=1, description="1 if Saturday/Sunday, else 0")
    is_holiday_int: int = Field(..., ge=0, le=1, description="1 if Philippine holiday, else 0")

    # Historical demand lag & rolling features (MW)
    lag_24: float = Field(..., ge=0.0, description="Demand 24 hours ago (MW)")
    lag_48: float = Field(..., ge=0.0, description="Demand 48 hours ago (MW)")
    lag_168: float = Field(..., ge=0.0, description="Demand 168 hours (1 week) ago (MW)")
    roll_24: float = Field(..., ge=0.0, description="24-hour rolling mean demand (MW)")
    roll_168: float = Field(..., ge=0.0, description="168-hour rolling mean demand (MW)")

    # Aggregated Luzon weather features
    temperature_2m_mean: float = Field(
        ..., ge=-10.0, le=60.0, description="Mean 2m air temperature across Luzon cities (°C)"
    )
    relative_humidity_2m_mean: float = Field(
        ..., ge=0.0, le=100.0, description="Mean relative humidity across Luzon cities (%)"
    )
    shortwave_radiation_mean: float = Field(
        ..., ge=0.0, description="Mean shortwave solar radiation (W/m²)"
    )


class PredictRequest(BaseModel):
    """Batch request wrapper accepting one or more hourly feature records."""

    records: list[DemandFeatures] = Field(
        ..., min_length=1, description="List of hourly feature records to forecast"
    )


class PredictionItem(BaseModel):
    """Forecast output for a single hourly record."""

    predicted_demand_mw: float = Field(..., description="Point demand forecast (MW)")
    p10_mw: float = Field(..., description="10th percentile lower bound (MW)")
    p50_mw: float = Field(..., description="50th percentile median forecast (MW)")
    p90_mw: float = Field(..., description="90th percentile upper bound (MW)")
    uncertainty_band_mw: float = Field(..., description="80% interval width: p90_mw - p10_mw (MW)")
    peak_alert: bool = Field(..., description="True when predicted demand reaches peak-load threshold")


class PredictResponse(BaseModel):
    """API response containing forecast count and ordered hourly predictions."""

    count: int = Field(..., description="Number of forecasted hourly records")
    predictions: list[PredictionItem] = Field(..., description="Ordered list of hourly forecasts")


class HealthResponse(BaseModel):
    """API health check response with loaded model metadata."""

    status: str
    model_loaded: bool
    n_features: int
    features: list[str]
    split_date: str | None = None


# === ENDPOINTS ===
@app.get("/", response_model=HealthResponse, tags=["Health"])
def health_check() -> HealthResponse:
    """Verify the service is running and the trained model bundle is loaded."""
    try:
        bundle = load_model_bundle()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    features = list(bundle["features"])
    return HealthResponse(
        status="ok",
        model_loaded=True,
        n_features=len(features),
        features=features,
        split_date=bundle.get("split_date"),
    )


@app.post("/predict", response_model=PredictResponse, tags=["Forecast"])
def predict(payload: PredictRequest | DemandFeatures) -> PredictResponse:
    """Forecast Luzon Grid electricity demand for a single hour or a batch of hours.

    Accepts either:
    - A single `DemandFeatures` JSON object, OR
    - A `PredictRequest` object (`{"records": [...]}`) for batch / 24-hour forecasting.
    """
    if isinstance(payload, DemandFeatures):
        records = [payload.model_dump()]
    else:
        records = [item.model_dump() for item in payload.records]

    try:
        raw_predictions = predict_demand(records)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    predictions = [PredictionItem(**item) for item in raw_predictions]
    return PredictResponse(count=len(predictions), predictions=predictions)


@app.get("/live/metrics", tags=["Live Monitoring"])
def get_live_metrics(days: int = 30) -> dict:
    """Return rolling model performance metrics comparing logged forecasts vs. IEMOP actuals."""
    return compute_monitoring_metrics(days=days)


@app.post("/live/upload-iemop", tags=["Live Monitoring"])
async def upload_iemop_csv(file: UploadFile = File(...)) -> dict:
    """Ingest an IEMOP RTD Regional Summary CSV into the local monitoring store."""
    try:
        hourly_df = parse_iemop_rtd_csv(file.file)
        rows_saved = upsert_actuals(hourly_df, source="iemop_csv")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "rows_ingested": rows_saved,
        "start": hourly_df["time"].min().strftime("%Y-%m-%d %H:%M:%S"),
        "end": hourly_df["time"].max().strftime("%Y-%m-%d %H:%M:%S"),
        "metrics": compute_monitoring_metrics(days=30),
    }


@app.post("/live/forecast-24h", tags=["Live Monitoring"])
def forecast_next_24h() -> dict:
    """Generate and log a 24h Luzon demand forecast using recent actuals and Open-Meteo weather."""
    history_df = load_recent_actuals(hours=168)
    if len(history_df) < 168:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Need at least 168 hourly actuals in monitoring.db (found {len(history_df)}). "
                "Upload an IEMOP RTD CSV via POST /live/upload-iemop first."
            ),
        )
    start_date, end_date = get_next_24h_date_window(history_df)
    try:
        weather_df = fetch_luzon_weather_forecast(start_date=start_date, end_date=end_date)
        forecasts = predict_next_24h(history_df, weather_df)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Forecast generation failed: {exc}") from exc

    upsert_predictions(pd.DataFrame(forecasts))
    peak_item = max(forecasts, key=lambda x: x["predicted_demand_mw"])
    return {
        "count": len(forecasts),
        "weather_window": {"start_date": start_date, "end_date": end_date},
        "peak_hour": peak_item["time"],
        "peak_demand_mw": peak_item["predicted_demand_mw"],
        "forecasts": forecasts,
    }


# === MOUNT GRADIO WEB UI AT /ui ===
# Serves the interactive Gradio interface alongside the FastAPI REST endpoints
# in the same process/container (matching the reference repo pattern).
# In Gradio 6, the theme and custom CSS are supplied at mount time.
gradio_ui = build_gradio_ui()
app = gr.mount_gradio_app(app, gradio_ui, path="/ui", theme=build_theme(), css=UI_CSS)
