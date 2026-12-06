from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.features.build_features import FEATURES

# === MODEL LOADING CONFIGURATION ===
# IMPORTANT: This path can be overridden via the MODEL_PATH env var during Docker builds.
# In development: uses the local joblib bundle saved by `python -m src.models.train`
# In production: uses the model bundle copied into the container at build time
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "luzon_demand_gbm.joblib"
DEFAULT_HOLIDAYS_PATH = PROJECT_ROOT / "data" / "raw" / "holidays_ph_2013_2026.csv"

# Grid load threshold (MW) above which a predicted hour is flagged as a peak-load alert.
# Luzon Grid historical peak demand approaches ~13,000-14,000 MW during hot dry-season afternoons.
PEAK_ALERT_THRESHOLD_MW: float = 13000.0


def resolve_model_path(model_path: str | Path | None = None) -> Path:
    """Resolve which model bundle file to load.

    Priority order:
    1. Explicit `model_path` argument passed by the caller (e.g., unit tests).
    2. `MODEL_PATH` environment variable (useful inside Docker / cloud deployments).
    3. `DEFAULT_MODEL_PATH` (`models/luzon_demand_gbm.joblib` in the project root).
    """
    if model_path is not None:
        return Path(model_path).resolve()
    env_path = os.getenv("MODEL_PATH")
    if env_path:
        return Path(env_path).resolve()
    return DEFAULT_MODEL_PATH.resolve()


@lru_cache(maxsize=4)
def _load_cached_bundle(resolved_path: str) -> dict[str, Any]:
    """Load and cache the serialized model bundle from disk.

    Caching with `lru_cache` ensures the `.joblib` file is read from disk only once
    per process instead of reloading on every API prediction request.
    """
    path = Path(resolved_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Model bundle not found at '{path}'. "
            "Run `uv run python -m src.models.train` to train and save the model first."
        )

    bundle = joblib.load(path)

    # Verify the bundle contains the expected keys saved by `src/models/train.py`.
    required_keys = {"point_model", "quantile_models", "features"}
    missing_keys = required_keys - set(bundle.keys())
    if missing_keys:
        raise ValueError(
            f"Model bundle at '{path}' is missing required keys: {sorted(missing_keys)}"
        )

    return bundle


def load_model_bundle(model_path: str | Path | None = None) -> dict[str, Any]:
    """Return the cached model bundle dictionary containing point & quantile models.

    Args:
        model_path: Optional override path to a `.joblib` bundle. When omitted,
            uses `MODEL_PATH` env var or `models/luzon_demand_gbm.joblib`.

    Returns:
        Dictionary with keys: `point_model`, `quantile_models` (`P10`, `P50`, `P90`),
        `features`, `target`, and `split_date`.
    """
    resolved = resolve_model_path(model_path)
    return _load_cached_bundle(str(resolved))


def _prepare_feature_frame(
    records: dict[str, Any] | list[dict[str, Any]],
    expected_features: list[str],
) -> pd.DataFrame:
    """Convert raw input record(s) into a DataFrame with exact training column order.

    Enforcing the exact feature list saved in the model bundle prevents silent
    column-order mismatches (training-serving skew).
    """
    rows = [records] if isinstance(records, dict) else list(records)
    if not rows:
        raise ValueError("Input `records` must contain at least one feature dictionary.")

    df = pd.DataFrame(rows)

    missing_cols = [col for col in expected_features if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required feature column(s): {missing_cols}")

    # Select and order columns strictly according to training feature order.
    return df[expected_features].copy()


def predict_demand(
    records: dict[str, Any] | list[dict[str, Any]],
    model_path: str | Path | None = None,
    peak_threshold_mw: float = PEAK_ALERT_THRESHOLD_MW,
) -> list[dict[str, Any]]:
    """Run point and quantile (P10/P50/P90) electricity demand inference.

    Args:
        records: A single dictionary or list of dictionaries containing the 13
            engineered features defined in `src.features.build_features.FEATURES`.
        model_path: Optional override path to the serialized `.joblib` model bundle.
        peak_threshold_mw: Demand level (MW) at or above which `peak_alert` is `True`.

    Returns:
        List of JSON-serializable prediction dictionaries (one per input record) with:
        - `predicted_demand_mw`: Point forecast in megawatts (MW).
        - `p10_mw`: 10th percentile lower bound (MW).
        - `p50_mw`: 50th percentile median forecast (MW).
        - `p90_mw`: 90th percentile upper bound (MW).
        - `uncertainty_band_mw`: Width of the 80% prediction interval (`p90_mw - p10_mw`).
        - `peak_alert`: Boolean flag indicating near-peak grid load (`>= peak_threshold_mw`).
    """
    bundle = load_model_bundle(model_path=model_path)
    expected_features: list[str] = list(bundle.get("features", FEATURES))

    X = _prepare_feature_frame(records, expected_features)

    # Generate point forecast and P10 / P50 / P90 quantile forecasts.
    point_preds = bundle["point_model"].predict(X)
    quantile_models = bundle["quantile_models"]
    p10_preds = quantile_models["P10"].predict(X)
    p50_preds = quantile_models["P50"].predict(X)
    p90_preds = quantile_models["P90"].predict(X)

    results: list[dict[str, Any]] = []
    for pt, p10, p50, p90 in zip(point_preds, p10_preds, p50_preds, p90_preds):
        pt_val = float(pt)
        p10_val = float(p10)
        p50_val = float(p50)
        p90_val = float(p90)
        results.append(
            {
                "predicted_demand_mw": round(pt_val, 2),
                "p10_mw": round(p10_val, 2),
                "p50_mw": round(p50_val, 2),
                "p90_mw": round(p90_val, 2),
                "uncertainty_band_mw": round(p90_val - p10_val, 2),
                "peak_alert": bool(pt_val >= peak_threshold_mw),
            }
        )

    return results


def _load_holiday_dates(holidays_path: Path = DEFAULT_HOLIDAYS_PATH) -> set[pd.Timestamp]:
    """Load normalized Philippine holiday dates if the CSV exists."""
    if not holidays_path.exists():
        return set()
    df_h = pd.read_csv(holidays_path)
    return set(pd.to_datetime(df_h["date"]).dt.normalize())


def predict_next_24h(
    history_df: pd.DataFrame,
    weather_forecast_df: pd.DataFrame,
    holiday_dates: set[pd.Timestamp] | None = None,
    model_path: str | Path | None = None,
    peak_threshold_mw: float = PEAK_ALERT_THRESHOLD_MW,
) -> list[dict[str, Any]]:
    """Recursively forecast the next 24 hours using recent demand history and weather."""
    hist = history_df.copy()
    hist["time"] = pd.to_datetime(hist["time"])
    hist = hist.sort_values("time").reset_index(drop=True)
    if len(hist) < 168:
        raise ValueError(
            f"At least 168 hours of demand history are required for 24h forecasting (got {len(hist)})."
        )

    weather = weather_forecast_df.copy()
    weather["time"] = pd.to_datetime(weather["time"])
    weather = weather.sort_values("time").set_index("time")
    if weather.empty:
        raise ValueError("Weather forecast DataFrame is empty.")

    holidays_set = holiday_dates if holiday_dates is not None else _load_holiday_dates()

    last_time = hist["time"].iloc[-1]
    future_times = pd.date_range(last_time + pd.Timedelta(hours=1), periods=24, freq="h")
    demand_buffer: list[float] = hist["demand_mw"].tail(168).astype(float).tolist()

    forecasts: list[dict[str, Any]] = []
    for ts in future_times:
        if ts in weather.index:
            w_row = weather.loc[ts]
            if isinstance(w_row, pd.DataFrame):
                w_row = w_row.iloc[0]
        else:
            # Fallback to nearest available forecast timestamp
            nearest_idx = weather.index.get_indexer([ts], method="nearest")[0]
            w_row = weather.iloc[nearest_idx]

        dow = int(ts.day_of_week)
        record = {
            "hour": int(ts.hour),
            "dow": dow,
            "month": int(ts.month),
            "is_weekend": int(dow >= 5),
            "is_holiday_int": int(ts.normalize() in holidays_set),
            "lag_24": float(demand_buffer[-24]),
            "lag_48": float(demand_buffer[-48]),
            "lag_168": float(demand_buffer[-168]),
            "roll_24": float(sum(demand_buffer[-24:]) / 24.0),
            "roll_168": float(sum(demand_buffer[-168:]) / 168.0),
            "temperature_2m_mean": float(w_row["temperature_2m_mean"]),
            "relative_humidity_2m_mean": float(w_row["relative_humidity_2m_mean"]),
            "shortwave_radiation_mean": float(w_row["shortwave_radiation_mean"]),
        }
        pred = predict_demand(record, model_path=model_path, peak_threshold_mw=peak_threshold_mw)[0]
        demand_buffer.append(pred["predicted_demand_mw"])
        forecasts.append({"time": ts.strftime("%Y-%m-%d %H:%M:%S"), **pred})

    return forecasts
