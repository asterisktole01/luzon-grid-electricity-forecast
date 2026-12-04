# Luzon Grid · Demand Desk — User Guide

## 1. What This Model Does
The **Luzon Grid Electricity Demand Forecast** dashboard predicts hourly electricity demand (in **megawatts, MW**) for the Luzon Grid.

Trained on historical NGCP load data (`2013–2024`), multi-city Luzon weather, and Philippine holiday schedules using a `HistGradientBoostingRegressor`, the model produces:
* **Point Forecast (MW):** The single best estimate of electricity demand for the target hour.
* **P10 – P90 Uncertainty Band:** A probabilistic range where actual demand is expected to fall 80% of the time (`P10 Low` = lower bound, `P90 High` = upper bound, `Band Width` = `P90 - P10`).
* **Grid Load Status Badge:** A quick risk indicator based on the predicted demand:
  * **NORMAL (Green):** `< 11,500 MW`
  * **ELEVATED (Amber):** `11,500 – 12,999 MW`
  * **PEAK (Red):** `≥ 13,000 MW` (near-record / high-stress grid conditions)

---

## 2. Description of Inputs & Buttons

### Scenario Quick-Buttons
Located at the top of the left panel, these one-click presets fill all 13 inputs and immediately run a forecast:
* **Summer Peak:** Hot dry-season weekday afternoon (May, 2:00 PM, `33.2 °C`, high prior demand).
* **Weekday Normal:** Typical working-day morning (September, 10:00 AM, `29.0 °C`).
* **Night Off-Peak:** Cool weekend early morning (January, 3:00 AM, `24.5 °C`, no solar radiation).
* **Holiday:** Philippine holiday midday load (December, 11:00 AM, `27.0 °C`, lower demand despite weekday).

### Calendar *(open by default)*
* **Hour of Day (`0–23`):** Target hour in 24-hour format (`0` = 12:00 AM, `14` = 2:00 PM). Demand typically peaks in early-to-mid afternoon and dips overnight.
* **Day of Week (`Monday–Sunday`):** Captures weekly business/industrial cycles.
* **Month (`January–December`):** Captures seasonal shifts (e.g., hotter summer months vs. cooler months).
* **Weekend (`checkbox`):** Marks Saturday/Sunday when commercial and office loads drop. *Automatically ticks or unticks whenever you change **Day of Week**.*
* **PH Holiday (`checkbox`):** Marks a Philippine regular or special non-working holiday, which typically lowers daytime demand compared to a normal weekday.

### Demand History (MW) *(collapsible section)*
Recent grid load anchors the model to current demand levels:
* **Yesterday, same hour (`lag_24`):** Actual demand 24 hours before the target hour (MW).
* **2 days ago, same hour (`lag_48`):** Actual demand 48 hours before the target hour (MW).
* **Last week, same hour (`lag_168`):** Actual demand 7 days (168 hours) earlier at the same hour and day of week (MW).
* **24h rolling mean (`roll_24`):** Average hourly demand over the past 24 hours (MW).
* **7-day rolling mean (`roll_168`):** Average hourly demand over the past 168 hours / 7 days (MW).

### Weather (Luzon average) *(collapsible section)*
Aggregated weather conditions across Luzon cities:
* **Temperature (`15.0 – 42.0 °C`):** Mean 2-meter air temperature. Higher temperatures drive up air-conditioning load.
* **Relative Humidity (`20.0 – 100.0 %`):** Mean humidity. High heat combined with humidity increases cooling demand.
* **Solar Radiation (`0 – 1,100 W/m²`):** Mean shortwave solar radiation (`0` at night; higher on clear, sunny afternoons).

### Action Button
* **Run Forecast:** Submits your current 13 input values to the model and updates the **Load Status Badge**, **4 KPI Cards**, and **Forecast Range vs. History Chart**.

---

## 3. Step-by-Step Guide: How to Use the Website

1. **Open the Dashboard**
   * Go to `http://127.0.0.1:8000/ui` (or your deployed URL).
   * On load, the page automatically runs the default **Summer Peak** scenario so you immediately see a live forecast.
2. **Start with a Preset (Optional)**
   * Click any of the four **Scenarios** buttons (`Summer Peak`, `Weekday Normal`, `Night Off-Peak`, or `Holiday`) to load a realistic baseline and auto-run the forecast.
3. **Set the Target Time in *Calendar***
   * Adjust **Hour of Day**, **Day of Week**, and **Month**.
   * Confirm **Weekend** (updates automatically from Day of Week) and tick **PH Holiday** if forecasting a holiday.
4. **Enter Recent Grid Load in *Demand History (MW)***
   * Click **Demand History (MW)** to expand it.
   * Enter the known historical MW values (`lag_24`, `lag_48`, `lag_168`, `roll_24`, `roll_168`).
5. **Set Expected Conditions in *Weather (Luzon average)***
   * Click **Weather (Luzon average)** to expand it.
   * Adjust **Temperature**, **Relative Humidity**, and **Solar Radiation** sliders to match the weather forecast for that hour.
6. **Run and Read the Forecast**
   * Click **Run Forecast**.
   * Check the **Results Panel** (right side on desktop, top on mobile):
     * **Status Badge:** Quickly see if the hour is `NORMAL`, `ELEVATED`, or `PEAK`.
     * **KPI Cards:** Read **Forecast** (point estimate), **P10 Low** (conservative floor), **P90 High** (upside risk ceiling), and **Band Width** (model uncertainty).
     * **Chart:** Compare the forecasted `P10–P90` range against **Last Week (`lag_168`)**, **Yesterday (`lag_24`)**, and the dashed **ELEVATED** / **PEAK** threshold lines.
