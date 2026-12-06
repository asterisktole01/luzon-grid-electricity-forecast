# Luzon Grid · Demand Desk — User Guide

## 1. What This Dashboard Does
The **Luzon Grid · Demand Desk** web app provides **day-ahead 24-hour electricity demand forecasting** and **continuous model performance monitoring** for the Philippine Luzon Grid (in **megawatts, MW**).

Trained on historical NGCP load data (`2013–2024`), 6-city Luzon weather, and Philippine holiday schedules using `HistGradientBoostingRegressor`, the app produces:
* **Next 24-Hour Demand Outlook:** Recursive hourly point forecasts (`MW`) and **P10–P90** uncertainty bands (80% prediction interval) for the 24 hours immediately following your latest uploaded IEMOP data.
* **Grid Load Status Badge:** Quick risk indicator based on the forecasted 24-hour peak:
  * **NORMAL (Green):** `< 11,500 MW`
  * **ELEVATED (Amber):** `11,500 – 12,999 MW`
  * **PEAK (Red):** `≥ 13,000 MW` (near-record / high-stress grid conditions)
* **Continuous Model Performance Tracking:** Automatically matches logged forecasts against newly uploaded IEMOP actuals in SQLite (`data/live/monitoring.db`) and tracks **Rolling 30-day MAPE**, **Peak MAPE**, **MAE**, and **P10–P90 Coverage**.

---

## 2. Description of Controls & Panels

### Left Panel (Controls)
* **Upload IEMOP RTD CSVs (Luzon):** Select one or multiple daily IEMOP RTD Regional Summary `.csv` files. Files are automatically filtered to `LUZON` / `CLUZ` energy (`En`) rows, aggregated from 5-minute intervals to hourly MW, and sorted chronologically.
* **Ingest IEMOP Regional Summary CSVs:** Parses and saves the uploaded files into `monitoring.db`, displays a summary of ingested dates and how many of the required `168` recent hours (7 days) are ready, and refreshes the performance chart.
* **Generate Next 24h Forecast (Open-Meteo):**
  * Reads the latest `168` hours from `monitoring.db`.
  * Automatically determines the next 24-hour date window (`last_time + 1h` to `last_time + 24h`) and fetches 6-city Luzon weather (Manila, Cavite, Laguna, Batangas, Rizal, Clark) from **Open-Meteo**—using live forecasts for upcoming days, recent reanalysis weather for recent past days, or Open-Meteo's archive API for older historical dates.
  * Runs recursive 24-hour forecasting, logs the predictions to `monitoring.db`, and updates both the **24-Hour Outlook** and **Performance** panels.
* **Refresh Monitoring Metrics:** Re-queries `monitoring.db` and refreshes the 30-day rolling KPI cards and Predicted vs. Actual chart.
* **Clear All Recorded Data:** Resets `monitoring.db` (deletes all ingested actuals and logged forecasts) and clears the dashboard panels for a fresh demo.

### Right Panel (Results & Monitoring — Top on Mobile)
* **Next 24h Peak Badge & KPI Cards:** Displays **Peak Forecast (MW)**, **Peak Hour**, **24h Mean (MW)**, **Max Band Width (MW)**, and the exact **Forecast & Open-Meteo Date Window**.
* **Next 24-Hour Luzon Demand Outlook Chart:** Plots the hourly point forecast, shaded `P10–P90` uncertainty band, and the `13,000 MW` Peak Alert threshold line.
* **Rolling Performance KPI Cards & Chart:** Displays **Rolling MAPE (%)**, **Peak MAPE (%)**, **MAE (MW)**, **P10–P90 Coverage (%)**, matched hour count, and the **Predicted vs. Actual (IEMOP)** comparison plot.

---

## 3. Step-by-Step Guide: How to Use the Website

### Open the Dashboard
* Go to `http://127.0.0.1:8000/ui` (or your deployed URL).
* On load, the page automatically displays any existing 30-day monitoring metrics stored in `monitoring.db`.

### Workflow A — Historical Backtest / Live Demo (Show Predicted vs. Actual)
1. **Upload 7+ Days of Past IEMOP CSVs** (for example, `Nov 28 – Dec 4`) and click **Ingest IEMOP Regional Summary CSVs**. Confirm the status box shows `168/168 recent hours ready`.
2. **Generate the Next-Day Forecast:** Click **Generate Next 24h Forecast (Open-Meteo)**. The app fetches **Dec 5** historical weather from Open-Meteo and generates the 24-hour forecast for **Dec 5**.
3. **Upload the Actual Day's CSV:** Upload the **Dec 5** IEMOP CSV and click **Ingest IEMOP Regional Summary CSVs**.
4. **Inspect Performance:** The **Continuous Model Performance · Predicted vs. Actual** chart and rolling KPIs update immediately, comparing your logged Dec 5 forecast against actual IEMOP demand.

### Workflow B — Real Next-Day Operational Forecast
1. **Ingest Today's Latest CSV:** Upload the latest daily IEMOP CSV (you do not need to re-upload previous days unless you cleared the database) and click **Ingest IEMOP Regional Summary CSVs**.
2. **Generate Tomorrow's Forecast:** Click **Generate Next 24h Forecast (Open-Meteo)**. Because the latest timestamp in `monitoring.db` is today, Open-Meteo automatically returns **tomorrow's live weather forecast** and outputs tomorrow's 24-hour Luzon demand outlook.
