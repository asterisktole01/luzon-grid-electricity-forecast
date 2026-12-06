# Luzon Grid Hourly Electricity Demand Forecasting (End-to-End ML)

An end-to-end, production-oriented machine learning system for **day-ahead hourly electricity demand forecasting** on the Philippine **Luzon Grid (2013–2025)**, structured around the **CRISP-DM** lifecycle and served via **FastAPI** and **Gradio** with **MLflow** experiment tracking.

### Key Results (2025 Out-of-Sample Test Set, `8,760` Clean Hours)
* **Point Forecast Accuracy:** **2.15% MAPE** (`209.2 MW` MAE) vs. **6.24% MAPE** (`599.2 MW` MAE) for the `Naive lag-168` (same hour last week) baseline — a **65.5% relative error reduction**.
* **Peak-Hour Accuracy (Top 5% Load Hours):** **2.10% Peak MAPE** vs. **6.22%** baseline.
* **Probabilistic Uncertainty (80% Interval):** `P10` = `54.39 MW`, `P50` = `112.23 MW`, `P90` = `57.68 MW` pinball loss.
* **Simulated Financial Impact (@ PHP 9.47/kWh):** **PHP 32,355.77M** in simulated spot-market exposure savings over the 2025 test year compared to `Naive lag-168`.
* **Automated Quality:** **23 passing `pytest` tests** covering data preprocessing, leak-free feature engineering, MLflow training/splitting, live IEMOP + Open-Meteo ingestion, and FastAPI/Gradio serving.

---

## 1. Business Understanding (CRISP-DM Phase 1)

Grid-scale electricity cannot be stored cheaply, so power generation must match consumption at every hour. When demand exceeds forecasts and supply margins tighten, Wholesale Electricity Spot Market (WESM) settlement prices spike sharply.

* **Business Question:** *How much power will the Luzon Grid need tomorrow at each hour, what is the uncertainty range, and when is demand approaching peak-alert levels?*
* **Success Criteria:**
  1. Beat simple operational baselines (`Naive lag-24` and `Naive lag-168`) on strict out-of-sample future data.
  2. Maintain high accuracy during **top 5% peak hours**, where scarcity pricing occurs.
  3. Provide **P10 / P50 / P90** prediction intervals and **peak-load alerts** (`>= 13,000 MW`) via a deployable REST API and interactive UI.

---

## 2. Data Understanding (CRISP-DM Phase 2)

Three raw data sources are combined into a continuous 13-year hourly time series (`2013-01-01 00:00` to `2025-12-31 23:00`, **`113,952` hours**):

| Source | Granularity | Coverage | Key Fields |
| :--- | :--- | :--- | :--- |
| **NGCP Luzon Hourly Load** (`data/raw/Hourly Demand.xlsx`) | Daily wide (`1..24`) | 4,748 days (2013–2025) | Active power demand (MW) |
| **Open-Meteo Weather** (`data/raw/weather_extra_all_cities_2013_2025.csv`) | Hourly | 113,952 hours × 6 cities | Temperature, humidity, cloud cover, precipitation, solar radiation (Manila, Cavite, Laguna, Batangas, Rizal, Clark) |
| **Philippine Holidays** (`data/raw/holidays_ph_2013_2026.csv`) | Daily | 262 unique dates (2013–2025) | Holiday date and name |

### Key Exploratory Findings
* **Growth & Structural Break:** Demand grows steadily over 2013–2025 (all-time peak: **13,957.0 MW** on `2024-04-24 14:00`), interrupted by the 2020 COVID-19 lockdown dip.
* **Seasonality & Calendar Effects:** Clear diurnal curves, higher weekday than weekend demand, hotter dry-season peaks, and distinct holiday load drops.
* **Weather Sensitivity:** After detrending annual load growth, daily peak demand correlates positively with 6-city mean max temperature (`r = 0.475`) and solar radiation (`r = 0.384`).

![Distribution and Long-Term Trend](visuals/clean_distribution_and_trend.png)
![Seasonality Profiles](visuals/clean_seasonality.png)

---

## 3. Data Preparation & Feature Engineering (CRISP-DM Phase 3)

Implemented as modular, tested Python packages (`src/data/` and `src/features/`):

* **Timestamp Standardization (`src/data/preprocess.py`):** Reshapes NGCP wide hours (`1..24`, interval-ending) to long format and shifts to interval-starting (`00:00..23:00`) via `DATE + pd.to_timedelta(hour - 1, unit="h")` to align 1:1 with hourly weather records (`0` missing hours, `0` duplicates, `0` nulls).
* **Outage Flagging:** Flags `58` severe non-holiday outage hours (demand `< 60%` of the `(year, day_of_week, hour)` median, e.g., major typhoons) for clean EDA and evaluation without distorting training continuity.
* **Leak-Free Feature Engineering (`src/features/build_features.py`):**
  * **Lags & Rolling Windows (strictly past values):** `lag_24`, `lag_48`, `lag_168`, `roll_24` (`shift(1).rolling(24).mean()`), `roll_168` (`shift(1).rolling(168).mean()`).
  * **Calendar & Holiday:** `hour`, `dow`, `month`, `is_weekend`, `is_holiday_int`.
  * **Regional Weather Means:** `temperature_2m_mean`, `relative_humidity_2m_mean`, `shortwave_radiation_mean`.
* **CI-Ready Splits:** Feature engineering runs on the continuous series *before* splitting so the first week of `2025` retains its `168`-hour lookback, then saves `data/processed/train_features.parquet` and `data/processed/test_features.parquet`.

---

## 4. Modeling (CRISP-DM Phase 4)

Implemented in `src/models/train.py`:

* **Strict Temporal Split:**
  * **Train:** `2013-01-08` to `2024-12-31` (`105,024` hours)
  * **Test:** `2025-01-01` to `2025-12-31` (`8,760` clean hours after excluding `outage_flag`)
* **Models Trained:**
  * **Point Forecast:** `HistGradientBoostingRegressor(max_iter=400, learning_rate=0.08, early_stopping=True, random_state=42)`
  * **Quantile Forecasts (`P10`, `P50`, `P90`):** `HistGradientBoostingRegressor(loss="quantile", max_iter=300, learning_rate=0.08, random_state=42)`
* **Experiment Tracking & Serialization:** Parameters, baseline/model metrics, pinball losses, and artifacts are logged to **MLflow** (`sqlite:///mlflow.db`) and bundled into `models/luzon_demand_gbm.joblib`.

---

## 5. Evaluation (CRISP-DM Phase 5)

Implemented in `src/models/evaluate.py`:

| Model | MAPE % | Peak MAPE % (Top 5%) | MAE (MW) | Beats `Naive lag-168`? |
| :--- | :---: | :---: | :---: | :---: |
| **`HistGradientBoosting`** | **2.15** | **2.10** | **209.2** | **Yes** |
| `Naive lag-24 (yesterday)` | 5.39 | 5.47 | 523.1 | Yes |
| `Naive lag-168 (last week)` | 6.24 | 6.22 | 599.2 | — |
| `Rolling-24 mean` | 10.03 | 11.38 | 954.0 | No |

* **Probabilistic Interval (Pinball Loss):** `P10` = `54.39 MW`, `P50` = `112.23 MW`, `P90` = `57.68 MW`.
* **Simulated Financial Exposure (@ PHP 9.47/kWh):** Reduces total test-year error exposure from **PHP 49,707.03M** (`Naive lag-168`) to **PHP 17,351.27M** (**PHP 32,355.77M** simulated savings).

![14-Day Forecast vs Actual](visuals/clean_14_day_forecast.png)

---

## 6. Deployment, Live Workflow & Engineering (CRISP-DM Phase 6)

* **Inference Layer (`src/serving/inference.py`):** Thread-safe `@lru_cache` model bundle loader (`MODEL_PATH` env override supported) providing single/batch `predict_demand()` and recursive 24-hour `predict_next_24h()` forecasting with `P10`/`P50`/`P90` bounds and `peak_alert` (`>= 13,000 MW`).
* **Live Data & Monitoring (`src/data/iemop_client.py`, `src/data/weather_client.py`):**
  * Parses uploaded **IEMOP RTD Regional Summary CSVs** (filters to Luzon, aggregates 5-minute intervals to hourly MW) and stores actuals & logged forecasts in SQLite (`data/live/monitoring.db`).
  * Automatically derives the next-24h date window from the latest uploaded CSV timestamp and fetches 6-city regional weather from **Open-Meteo** (`/v1/forecast` for live & recent historical dates, with automatic `/v1/archive` fallback for older backtest dates).
  * Continuously computes **Rolling 30-day MAPE, Peak MAPE, MAE, and P10–P90 Coverage** as new actuals arrive.
* **REST API (`src/app/app.py`):**
  * `GET /` — Health check returning model load status, feature list, and `split_date`.
  * `POST /predict` — Validates single-hour (`DemandFeatures`) or batch/24-hour (`{"records": [...]}`) payloads via Pydantic v2.
  * `POST /live/upload-iemop` — Ingests an IEMOP RTD CSV into `monitoring.db` and returns updated monitoring metrics.
  * `POST /live/forecast-24h` — Fetches CSV-aligned Open-Meteo weather, generates & logs a 24-hour forecast, and returns the forecast window and peak hour.
  * `GET /live/metrics` — Returns rolling model performance metrics and matched Predicted vs. Actual records.
* **Interactive Web App (`src/app/ui.py`):** Dark trader-style **Live Demand & Performance** Gradio dashboard mounted directly on FastAPI at `/ui` (see [notebooks/UI_USER_GUIDE.md](notebooks/UI_USER_GUIDE.md)).
* **Docker Containerization (`Dockerfile`, `.dockerignore`):** Single container serves both the FastAPI REST API (`/docs`, `/predict`, `/live/*`) and the Gradio dashboard (`/ui`) on port `8000`.

### How the Live App Works
1. **Upload IEMOP RTD CSVs:** Upload at least 7 days (`168` hours) of IEMOP Regional Summary CSVs and click **Ingest IEMOP Regional Summary CSVs**.
2. **Generate Next 24h Forecast:** Click **Generate Next 24h Forecast (Open-Meteo)**. The app fetches 6-city Luzon weather for the exact 24 hours immediately following your latest CSV timestamp (supporting both **historical backtesting** and **real next-day forecasting**), runs recursive 24-hour inference, and logs the forecast to `monitoring.db`.
3. **Track Live Accuracy:** Once actual demand for that forecasted day is uploaded, the **Continuous Model Performance · Predicted vs. Actual** chart and rolling KPIs update automatically.

![Gradio Forecast UI](visuals/gradio_app.png)

---

## Project Structure

```text
luzon-grid-electricity-forecast/
├── data/
│   ├── raw/                        # NGCP Excel, Open-Meteo CSVs, PH holidays CSV
│   ├── processed/                  # master_dataset.csv, train_features.parquet, test_features.parquet
│   └── live/                       # monitoring.db (SQLite store for IEMOP actuals & logged forecasts)
├── models/
│   └── luzon_demand_gbm.joblib     # Serialized point + P10/P50/P90 quantile bundle
├── notebooks/
│   ├── energy_demand_forecast_clean.ipynb
│   └── UI_USER_GUIDE.md
├── scripts/
│   └── prepare_preprocessed.py     # Builds master_dataset.csv from raw files
├── src/
│   ├── data/                       # load_data.py, preprocess.py, iemop_client.py, weather_client.py
│   ├── features/                   # build_features.py (FEATURES, TARGET, build_features)
│   ├── models/                     # evaluate.py, train.py (MLflow + joblib + parquet splits)
│   ├── serving/                    # inference.py (cached bundle loader, predict_demand, predict_next_24h)
│   └── app/                        # app.py (FastAPI), ui.py (Gradio Live Demand & Performance at /ui)
├── tests/                          # test_preprocess.py, test_features.py, test_models.py, test_api.py, test_live_pipeline.py
├── visuals/                        # EDA & forecast figures
├── Dockerfile                      # Single-container FastAPI + Gradio build
└── pyproject.toml                  # uv / Python >=3.13 project configuration
```

---

## Quickstart

### 1. Install Dependencies
```powershell
uv sync
```

### 2. Run Preprocessing & Training
```powershell
uv run python scripts/prepare_preprocessed.py
uv run python -m src.models.train
```

### 3. View MLflow Experiment Tracking UI
```powershell
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
# Open http://127.0.0.1:5000
```

### 4. Launch FastAPI + Gradio Serving App
```powershell
uv run uvicorn src.app.app:app --reload --port 8000
# API docs : http://127.0.0.1:8000/docs
# Gradio UI: http://127.0.0.1:8000/ui
```

### 5. Run with Docker
```powershell
docker build -t luzon-demand-forecast:latest .
docker run --rm -p 8000:8000 luzon-demand-forecast:latest
# Open http://127.0.0.1:8000/ui or http://127.0.0.1:8000/docs
```

### 6. Run Automated Test Suite
```powershell
uv run pytest -v -W error
```
