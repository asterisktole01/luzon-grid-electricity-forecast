from __future__ import annotations

import numpy as np


def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Percentage Error (%)."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs((y_t - y_p) / y_t)) * 100.0)


def peak_mape(y_true: np.ndarray, y_pred: np.ndarray, top_frac: float = 0.05) -> float:
    """MAPE (%) evaluated on the top `top_frac` highest-demand hours."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    n = max(1, int(len(y_t) * top_frac))
    idx = np.argsort(y_t)[-n:]
    return mape(y_t[idx], y_p[idx])


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Error (MW)."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(y_t - y_p)))


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, q: float) -> float:
    """Quantile pinball loss (MW) for quantile `q` in (0, 1)."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    err = y_t - y_p
    return float(np.mean(np.maximum(q * err, (q - 1.0) * err)))


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute standard point-forecast metrics."""
    return {
        "mape_pct": round(mape(y_true, y_pred), 2),
        "peak_mape_pct": round(peak_mape(y_true, y_pred), 2),
        "mae_mw": round(mae(y_true, y_pred), 1),
    }


def financial_exposure(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_base: np.ndarray,
    price_php_kwh: float = 9.47,
) -> dict[str, float]:
    """Simulate PHP exposure (millions) of forecast errors vs. baseline."""
    y_t = np.asarray(y_true, dtype=float)
    err_model_mwh = float(np.sum(np.abs(y_t - np.asarray(y_pred, dtype=float))))
    err_base_mwh = float(np.sum(np.abs(y_t - np.asarray(y_base, dtype=float))))

    factor = 1000.0 * price_php_kwh / 1e6  # MWh -> kWh * PHP/kWh -> PHP Millions
    exp_model = err_model_mwh * factor
    exp_base = err_base_mwh * factor
    return {
        "model_error_mwh": round(err_model_mwh, 2),
        "baseline_error_mwh": round(err_base_mwh, 2),
        "model_exposure_php_m": round(exp_model, 2),
        "baseline_exposure_php_m": round(exp_base, 2),
        "savings_vs_baseline_php_m": round(exp_base - exp_model, 2),
    }
