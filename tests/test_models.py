import numpy as np
import pandas as pd
import pytest

from src.models.evaluate import (
    evaluate_predictions,
    financial_exposure,
    mape,
    peak_mape,
    pinball_loss,
)
from src.models.train import save_splits, split_temporal, train_and_log


def _make_synthetic_master(n_hours: int = 500) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    times = pd.date_range("2024-12-20", periods=n_hours, freq="h")
    demand = 8000.0 + 1000.0 * np.sin(2 * np.pi * times.hour / 24.0) + rng.normal(0, 50, n_hours)
    return pd.DataFrame(
        {
            "demand": demand,
            "hour": times.hour,
            "dow": times.day_of_week,
            "month": times.month,
            "is_weekend": (times.day_of_week >= 5).astype(int),
            "is_holiday": [False] * n_hours,
            "outage_flag": [i == n_hours - 1 for i in range(n_hours)],
            "temperature_2m_mean": np.full(n_hours, 28.0),
            "relative_humidity_2m_mean": np.full(n_hours, 75.0),
            "shortwave_radiation_mean": np.full(n_hours, 200.0),
        },
        index=times,
    )


def test_evaluate_metrics_and_financial_exposure():
    y_true = np.array([100.0, 200.0, 400.0, 1000.0])
    y_pred = np.array([110.0, 180.0, 400.0, 900.0])
    y_base = np.array([120.0, 220.0, 440.0, 1100.0])

    assert round(mape(y_true, y_pred), 2) == 7.50
    assert round(peak_mape(y_true, y_pred, top_frac=0.25), 2) == 10.00
    assert pinball_loss(y_true, y_pred, q=0.5) >= 0.0

    metrics = evaluate_predictions(y_true, y_pred)
    assert set(metrics.keys()) == {"mape_pct", "peak_mape_pct", "mae_mw"}

    exp = financial_exposure(y_true, y_pred, y_base, price_php_kwh=10.0)
    assert exp["savings_vs_baseline_php_m"] > 0.0


def test_split_temporal_and_save_splits(tmp_path):
    df = _make_synthetic_master(500)
    train, test, test_eval = split_temporal(df, split_date="2025-01-01")

    assert train.index.max() < pd.Timestamp("2025-01-01")
    assert test.index.min() >= pd.Timestamp("2025-01-01")
    assert len(test_eval) == len(test) - 1  # 1 outage row excluded

    train_p, test_p = save_splits(train, test, out_dir=tmp_path)
    assert train_p.exists() and test_p.exists()
    assert len(pd.read_parquet(train_p)) == len(train)
    assert len(pd.read_parquet(test_p)) == len(test)

# Suppress warnings for this test
@pytest.mark.filterwarnings(
    "ignore:The ``noload`` loader strategy is deprecated:sqlalchemy.exc.SADeprecationWarning",
    "ignore:.*Any type hint is inferred as AnyType.*:UserWarning",
    "ignore::pytest.PytestUnraisableExceptionWarning",
)
def test_train_and_log_end_to_end(tmp_path):
    df_master = _make_synthetic_master(500)
    splits_dir = tmp_path / "splits"
    model_path = tmp_path / "models" / "model.joblib"
    tracking_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"

    result = train_and_log(
        df_master=df_master,
        splits_dir=splits_dir,
        model_path=model_path,
        tracking_uri=tracking_uri,
        experiment_name="test-luzon-forecast",
        split_date="2025-01-01",
        max_iter=20,
        q_max_iter=20,
    )

    assert model_path.exists()
    assert (splits_dir / "train_features.parquet").exists()
    assert (splits_dir / "test_features.parquet").exists()
    assert result["gbm_metrics"]["mape_pct"] >= 0.0
    assert set(result["quantile_losses"].keys()) == {"P10", "P50", "P90"}
