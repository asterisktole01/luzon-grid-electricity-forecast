# Continuous Training & Model Maintenance Recommendations (2026+ Production)

This document outlines how to keep the Luzon Grid electricity demand forecasting model accurate as new 2026+ demand data arrives from **IEMOP**, without waiting for a full year of historical data.

---

## Why Retraining Matters

The current `HistGradientBoostingRegressor` (point + `P10`/`P50`/`P90` quantile models) uses strong short-term autoregressive features (`lag_24`, `lag_48`, `lag_168`, `roll_24`, `roll_168`), which naturally anchor short-term forecasts to gradual load growth. However, over months and seasons, **concept drift** can degrade accuracy due to:
* Structural demand growth and shifting industrial/commercial load profiles
* Extreme weather regimes (El Niño / La Niña, hotter dry-season peaks)
* Growing rooftop solar capacity changing midday load curves
* New or movable Philippine holidays not present in the static holiday CSV

---

## 4-Step Continuous Training Loop

### 1. Accumulate a Clean 2026+ Dataset (IEMOP + Open-Meteo)
* **Hourly Demand (`actuals`):** Every IEMOP RTD Regional Summary CSV ingested via [iemop_client.py](file:///e:/Data%20Science/luzon-grid-electricity-forecast/src/data/iemop_client.py) is already filtered to Luzon, aggregated to hourly MW, and stored in `data/live/monitoring.db`.
* **Observed Weather:** Pair those 2026+ timestamps with historical hourly weather from Open-Meteo using [weather_client.py](file:///e:/Data%20Science/luzon-grid-electricity-forecast/src/data/weather_client.py) (which supports both recent `/v1/forecast` dates and older `/v1/archive` dates).
* **Holidays:** Maintain an updated Philippine holiday CSV for 2026+ (including movable holidays such as Holy Week, Eid, and special non-working days).
* **Outage / Typhoon Flagging:** Continue flagging anomalous grid-outage or typhoon demand drops so extreme one-off events do not distort tree splits during training.

### 2. Monitor Live Metrics as Retraining Triggers
Use the rolling metrics already computed in [iemop_client.py](file:///e:/Data%20Science/luzon-grid-electricity-forecast/src/data/iemop_client.py) (`compute_monitoring_metrics`) and displayed in the **Live Demand & Performance** tab:
* **Scheduled cadence:** Retrain monthly or quarterly as new IEMOP months accumulate.
* **Drift-triggered retraining:** Trigger an early retrain if 30-day rolling metrics breach any of these thresholds:
  * **Rolling MAPE > 3.5%**
  * **Peak MAPE > 4.5%**
  * **P10–P90 Coverage** drifts far from the 80% target (e.g., `< 65%` or `> 95%`)

### 3. Expanding-Window Retraining with Recent Weighting
* Append the newly assembled 2026+ rows (IEMOP demand + Open-Meteo weather + holidays) onto `data/processed/master_dataset.csv`.
* Re-run [train.py](file:///e:/Data%20Science/luzon-grid-electricity-forecast/src/models/train.py) using an **expanding training window** (e.g., `2013 → 30 days ago`) and evaluate on the most recent 30 days of 2026 actuals as the holdout set.
* **Optional enhancement:** Pass `sample_weight` to `HistGradientBoostingRegressor.fit()` (higher weight on recent years such as 2023–2026) so the model prioritizes post-pandemic grid behavior while retaining 10+ years of seasonal and heat-wave patterns.

### 4. Champion vs. Challenger Promotion via MLflow
* Log every retrained **challenger** run to **MLflow** (`mlflow.db`) with its parameters, MAPE, Peak MAPE, MAE, Pinball Loss, and PHP financial exposure savings.
* Evaluate both the currently deployed **champion** ([luzon_demand_gbm.joblib](file:///e:/Data%20Science/luzon-grid-electricity-forecast/models/luzon_demand_gbm.joblib)) and the new **challenger** on the exact same recent 2026 holdout window.
* **Promotion rule:** Only replace `models/luzon_demand_gbm.joblib` (and rebuild/redeploy the Docker image via CI) when the challenger outperforms the champion on **Peak MAPE** and **Pinball Loss** without regressing overall MAPE.

---

## Future Implementation Checklist
- [ ] Add a script (e.g., `scripts/export_live_to_master.py`) to merge `monitoring.db` actuals + Open-Meteo historical weather + 2026 holidays into `data/processed/master_dataset.csv`.
- [ ] Add optional `sample_weight` (recency weighting) support to `train_and_log()` in [train.py](file:///e:/Data%20Science/luzon-grid-electricity-forecast/src/models/train.py).
- [ ] Add a champion-vs-challenger comparison check before overwriting `models/luzon_demand_gbm.joblib`.
- [ ] Schedule monthly retraining or drift-alert checks via GitHub Actions / cron.
