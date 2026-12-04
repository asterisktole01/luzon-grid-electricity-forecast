from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from src.features.build_features import FEATURES, TARGET, build_features
from src.models.evaluate import evaluate_predictions, financial_exposure, pinball_loss

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MASTER_PATH = PROJECT_ROOT / "data" / "processed" / "master_dataset.csv"
DEFAULT_SPLITS_DIR = PROJECT_ROOT / "data" / "processed"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "luzon_demand_gbm.joblib"
DEFAULT_TRACKING_URI = f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}"

QUANTILES: dict[str, float] = {"P10": 0.10, "P50": 0.50, "P90": 0.90}


def split_temporal(
    df_features: pd.DataFrame, split_date: str = "2025-01-01"
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split feature-engineered time series strictly by timestamp into train, test, and clean test_eval."""
    split_ts = pd.Timestamp(split_date)
    train = df_features.loc[df_features.index < split_ts].copy()
    test = df_features.loc[df_features.index >= split_ts].copy()
    if "outage_flag" in test.columns:
        test_eval = test[~test["outage_flag"].astype(bool)].copy()
    else:
        test_eval = test.copy()
    return train, test, test_eval


def save_splits(
    train: pd.DataFrame, test: pd.DataFrame, out_dir: Path = DEFAULT_SPLITS_DIR
) -> tuple[Path, Path]:
    """Persist train and test feature splits as Parquet files for CI and reproducibility."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "train_features.parquet"
    test_path = out_dir / "test_features.parquet"
    train.to_parquet(train_path)
    test.to_parquet(test_path)
    return train_path, test_path


def train_and_log(
    df_master: pd.DataFrame | None = None,
    master_path: Path = DEFAULT_MASTER_PATH,
    splits_dir: Path | None = DEFAULT_SPLITS_DIR,
    model_path: Path = DEFAULT_MODEL_PATH,
    tracking_uri: str = DEFAULT_TRACKING_URI,
    experiment_name: str = "luzon-demand-forecast",
    split_date: str = "2025-01-01",
    max_iter: int = 400,
    q_max_iter: int = 300,
    learning_rate: float = 0.08,
    random_state: int = 42,
) -> dict[str, Any]:
    """Run feature engineering, temporal split, model training, MLflow logging, and artifact saving."""
    if df_master is None:
        df_master = pd.read_csv(master_path, parse_dates=["time"], index_col="time")

    dfm = build_features(df_master, dropna=True)
    train, test, test_eval = split_temporal(dfm, split_date=split_date)

    if splits_dir is not None:
        save_splits(train, test, out_dir=splits_dir)

    X_train, y_train = train[FEATURES], train[TARGET].to_numpy()
    X_test, y_test = test_eval[FEATURES], test_eval[TARGET].to_numpy()

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(run_name="hist_gbm_point_and_quantiles") as run:
        mlflow.log_params(
            {
                "split_date": split_date,
                "n_features": len(FEATURES),
                "train_rows": len(train),
                "test_eval_rows": len(test_eval),
                "max_iter": max_iter,
                "q_max_iter": q_max_iter,
                "learning_rate": learning_rate,
                "random_state": random_state,
            }
        )

        # Baselines
        base_168 = evaluate_predictions(y_test, test_eval["lag_168"].to_numpy())
        base_24 = evaluate_predictions(y_test, test_eval["lag_24"].to_numpy())
        mlflow.log_metrics(
            {
                "baseline_lag168_mape_pct": base_168["mape_pct"],
                "baseline_lag168_peak_mape_pct": base_168["peak_mape_pct"],
                "baseline_lag24_mape_pct": base_24["mape_pct"],
            }
        )

        # Point model
        point_model = HistGradientBoostingRegressor(
            max_iter=max_iter,
            learning_rate=learning_rate,
            early_stopping=True,
            random_state=random_state,
        )
        point_model.fit(X_train, y_train)
        pred_gbm = point_model.predict(X_test)
        gbm_metrics = evaluate_predictions(y_test, pred_gbm)
        exposure = financial_exposure(
            y_test, pred_gbm, test_eval["lag_168"].to_numpy()
        )
        mlflow.log_metrics(
            {
                **gbm_metrics,
                "savings_vs_baseline_php_m": exposure["savings_vs_baseline_php_m"],
            }
        )

        # Quantile models
        quantile_models: dict[str, HistGradientBoostingRegressor] = {}
        quantile_losses: dict[str, float] = {}
        for name, q in QUANTILES.items():
            qm = HistGradientBoostingRegressor(
                loss="quantile",
                quantile=q,
                max_iter=q_max_iter,
                learning_rate=learning_rate,
                random_state=random_state,
            )
            qm.fit(X_train, y_train)
            q_pred = qm.predict(X_test)
            loss_val = round(pinball_loss(y_test, q_pred, q), 2)
            quantile_models[name] = qm
            quantile_losses[name] = loss_val
            mlflow.log_metric(f"{name.lower()}_pinball_loss_mw", loss_val)

        # Save local bundle & log to MLflow
        model_path = Path(model_path)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        bundle = {
            "point_model": point_model,
            "quantile_models": quantile_models,
            "features": FEATURES,
            "target": TARGET,
            "split_date": split_date,
        }
        joblib.dump(bundle, model_path)
        mlflow.log_artifact(str(model_path))
        mlflow.sklearn.log_model(
            point_model,
            name="point_model",
            skops_trusted_types=[
                "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor"
            ],
        )

        return {
            "run_id": run.info.run_id,
            "model_path": str(model_path),
            "baseline_lag168": base_168,
            "gbm_metrics": gbm_metrics,
            "quantile_losses": quantile_losses,
            "exposure": exposure,
        }


if __name__ == "__main__":
    summary = train_and_log()
    print("Training complete:")
    print(f"  MLflow run_id : {summary['run_id']}")
    print(f"  Model saved   : {summary['model_path']}")
    print(f"  GBM metrics   : {summary['gbm_metrics']}")
    print(f"  Lag-168 base  : {summary['baseline_lag168']}")
    print(f"  Quantile loss : {summary['quantile_losses']}")
    print(f"  PHP savings   : {summary['exposure']['savings_vs_baseline_php_m']}M")
