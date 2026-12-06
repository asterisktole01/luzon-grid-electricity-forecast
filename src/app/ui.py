"""Trader-style Gradio dashboard for Luzon Grid electricity demand forecasting.

Layout (responsive):
- Desktop: inputs panel on the left (~1/3 width), results panel on the right.
- Mobile (< 768px): panels stack vertically with the results shown on top.

Built only with Gradio Blocks, custom CSS, and matplotlib (no extra dependencies).
"""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any

import gradio as gr
import pandas as pd
from matplotlib.figure import Figure

from src.data.iemop_client import (
    clear_monitoring_db,
    compute_monitoring_metrics,
    load_recent_actuals,
    parse_iemop_rtd_csv,
    upsert_actuals,
    upsert_predictions,
)
from src.data.weather_client import fetch_luzon_weather_forecast, get_next_24h_date_window
from src.serving.inference import PEAK_ALERT_THRESHOLD_MW, predict_demand, predict_next_24h

# === LOAD STATUS THRESHOLDS (UI-only, the API keeps its single `peak_alert` flag) ===
# ELEVATED threshold is a display heuristic; PEAK matches the inference module threshold.
ELEVATED_THRESHOLD_MW: float = 11500.0
PEAK_THRESHOLD_MW: float = PEAK_ALERT_THRESHOLD_MW

# === COLOR PALETTE (dark trading terminal) ===
COLORS: dict[str, str] = {
    "bg": "#0b0e14",
    "panel": "#131722",
    "panel_alt": "#1a1f2e",
    "border": "#2a3142",
    "text": "#e6e9ef",
    "muted": "#8a93a6",
    "accent": "#3b82f6",
    "normal": "#22c55e",
    "elevated": "#f59e0b",
    "peak": "#ef4444",
}

# System font stacks: no web font downloads (works offline and inside Docker).
SANS_FONTS = ["-apple-system", "BlinkMacSystemFont", "Segoe UI", "Roboto", "Helvetica Neue", "Arial", "sans-serif"]
MONO_FONTS = ["ui-monospace", "SFMono-Regular", "Consolas", "Menlo", "Liberation Mono", "monospace"]

DOW_CHOICES = [
    ("Monday", 0), ("Tuesday", 1), ("Wednesday", 2), ("Thursday", 3),
    ("Friday", 4), ("Saturday", 5), ("Sunday", 6),
]
MONTH_CHOICES = [
    ("January", 1), ("February", 2), ("March", 3), ("April", 4), ("May", 5), ("June", 6),
    ("July", 7), ("August", 8), ("September", 9), ("October", 10), ("November", 11), ("December", 12),
]

# === SCENARIO PRESETS ===
# Order of values matches INPUT ORDER used throughout this module:
# hour, dow, month, is_weekend, is_holiday, lag_24, lag_48, lag_168, roll_24, roll_168,
# temperature_2m_mean, relative_humidity_2m_mean, shortwave_radiation_mean
SCENARIOS: dict[str, list[Any]] = {
    "Summer Peak": [14, 2, 5, False, False, 12450.0, 12300.0, 12100.0, 10800.0, 10550.0, 33.2, 62.5, 680.0],
    "Weekday Normal": [10, 1, 9, False, False, 10100.0, 10050.0, 9900.0, 9300.0, 9200.0, 29.0, 78.0, 520.0],
    "Night Off-Peak": [3, 6, 1, True, False, 7600.0, 7800.0, 7500.0, 8900.0, 9100.0, 24.5, 82.0, 0.0],
    "Holiday": [11, 0, 12, False, True, 8200.0, 9500.0, 9700.0, 8600.0, 9300.0, 27.0, 76.0, 450.0],
}
DEFAULT_SCENARIO = "Summer Peak"


# === CUSTOM CSS ===
UI_CSS = f"""
.gradio-container {{ max-width: 1280px !important; margin: 0 auto !important; }}

/* Hero banner */
.hero {{
    background: linear-gradient(135deg, {COLORS['panel_alt']} 0%, {COLORS['bg']} 100%);
    border: 1px solid {COLORS['border']}; border-radius: 14px;
    padding: 28px 28px 22px; margin-bottom: 8px;
}}
.hero .eyebrow {{ color: {COLORS['accent']}; font-size: 12px; letter-spacing: 0.18em; font-weight: 700; }}
.hero h1 {{ color: {COLORS['text']}; font-size: 30px; margin: 6px 0 10px; font-weight: 700; }}
.hero p {{ color: {COLORS['muted']}; font-size: 15px; line-height: 1.55; margin: 0; max-width: 820px; }}
.hero .tags {{ margin-top: 14px; display: flex; flex-wrap: wrap; gap: 8px; }}
.hero .tag {{
    font-family: {', '.join(MONO_FONTS)}; font-size: 12px; color: {COLORS['text']};
    background: {COLORS['panel']}; border: 1px solid {COLORS['border']};
    border-radius: 999px; padding: 4px 10px;
}}

/* Scenario quick-buttons */
.scenario-btn button, button.scenario-btn {{ font-size: 13px !important; }}

/* Status badge */
.badge {{
    display: inline-flex; align-items: center; gap: 8px;
    font-family: {', '.join(MONO_FONTS)}; font-weight: 700; font-size: 13px;
    letter-spacing: 0.08em; padding: 6px 12px; border-radius: 6px; border: 1px solid;
}}
.badge .dot {{ width: 8px; height: 8px; border-radius: 50%; display: inline-block; }}

/* KPI cards */
.kpi-grid {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; margin-top: 14px; }}
.kpi {{
    background: {COLORS['panel_alt']}; border: 1px solid {COLORS['border']};
    border-radius: 10px; padding: 14px 16px;
}}
.kpi .label {{ color: {COLORS['muted']}; font-size: 12px; letter-spacing: 0.06em; text-transform: uppercase; }}
.kpi .value {{
    color: {COLORS['text']}; font-family: {', '.join(MONO_FONTS)};
    font-size: 24px; font-weight: 700; margin-top: 6px; font-variant-numeric: tabular-nums;
}}
.kpi .unit {{ color: {COLORS['muted']}; font-size: 13px; margin-left: 4px; font-weight: 400; }}
.kpi.primary {{ border-color: {COLORS['accent']}; }}
.meta {{ color: {COLORS['muted']}; font-size: 12px; margin-top: 10px; font-family: {', '.join(MONO_FONTS)}; }}

/* Compact scrollable file list for ingestion updates */
.ingest-box {{
    background: {COLORS['panel_alt']}; border: 1px solid {COLORS['border']};
    border-radius: 8px; padding: 10px 12px; font-size: 13px; color: {COLORS['text']};
}}
.ingest-scroll {{
    max-height: 160px; overflow-y: auto; margin-top: 8px; padding-right: 4px;
    border-top: 1px solid {COLORS['border']}; padding-top: 6px;
    font-family: {', '.join(MONO_FONTS)}; font-size: 12px; line-height: 1.6;
}}

/* Responsive: stack panels on mobile with results on top */
@media (max-width: 768px) {{
    #main-row {{ flex-direction: column-reverse !important; }}
    .kpi-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
    .hero {{ padding: 20px 18px 16px; }}
    .hero h1 {{ font-size: 22px; }}
    .hero p {{ font-size: 14px; }}
    .kpi .value {{ font-size: 20px; }}
}}
"""


def build_theme() -> gr.themes.Base:
    """Create an always-dark Gradio theme using system fonts.

    Both light and `_dark` variables are set to the same dark values so the
    dashboard looks identical regardless of the visitor's OS theme setting.
    """
    dark_vars = {
        "body_background_fill": COLORS["bg"],
        "body_text_color": COLORS["text"],
        "body_text_color_subdued": COLORS["muted"],
        "background_fill_primary": COLORS["panel"],
        "background_fill_secondary": COLORS["panel_alt"],
        "block_background_fill": COLORS["panel"],
        "block_border_color": COLORS["border"],
        "block_label_text_color": COLORS["muted"],
        "block_title_text_color": COLORS["text"],
        "border_color_primary": COLORS["border"],
        "input_background_fill": COLORS["panel_alt"],
        "input_border_color": COLORS["border"],
        "button_primary_background_fill": COLORS["accent"],
        "button_primary_background_fill_hover": "#2563eb",
        "button_primary_text_color": "#ffffff",
        "button_secondary_background_fill": COLORS["panel_alt"],
        "button_secondary_background_fill_hover": COLORS["border"],
        "button_secondary_text_color": COLORS["text"],
        "slider_color": COLORS["accent"],
    }
    # Mirror every variable to its `_dark` counterpart.
    all_vars = {**dark_vars, **{f"{key}_dark": value for key, value in dark_vars.items()}}
    return gr.themes.Base(font=SANS_FONTS, font_mono=MONO_FONTS).set(**all_vars)


# === RESULT RENDERING HELPERS ===
def classify_load(demand_mw: float) -> tuple[str, str]:
    """Map a demand forecast (MW) to a load tier label and its accent color.

    Tiers:
    - NORMAL   : demand < ELEVATED_THRESHOLD_MW
    - ELEVATED : ELEVATED_THRESHOLD_MW <= demand < PEAK_THRESHOLD_MW
    - PEAK     : demand >= PEAK_THRESHOLD_MW
    """
    if demand_mw >= PEAK_THRESHOLD_MW:
        return "PEAK", COLORS["peak"]
    if demand_mw >= ELEVATED_THRESHOLD_MW:
        return "ELEVATED", COLORS["elevated"]
    return "NORMAL", COLORS["normal"]


def render_kpi_html(result: dict[str, Any], hour: int) -> str:
    """Render the load status badge and the four KPI cards as an HTML snippet."""
    tier, color = classify_load(result["predicted_demand_mw"])

    def card(label: str, value: float, primary: bool = False) -> str:
        css_class = "kpi primary" if primary else "kpi"
        return (
            f'<div class="{css_class}"><div class="label">{label}</div>'
            f'<div class="value">{value:,.0f}<span class="unit">MW</span></div></div>'
        )

    return (
        f'<div class="badge" style="color:{color};border-color:{color};background:{color}1a;">'
        f'<span class="dot" style="background:{color};"></span>{tier} LOAD</div>'
        '<div class="kpi-grid">'
        f'{card("Forecast", result["predicted_demand_mw"], primary=True)}'
        f'{card("P10 Low", result["p10_mw"])}'
        f'{card("P90 High", result["p90_mw"])}'
        f'{card("Band Width", result["uncertainty_band_mw"])}'
        "</div>"
        f'<div class="meta">HOUR {hour:02d}:00 · ELEVATED ≥ {ELEVATED_THRESHOLD_MW:,.0f} MW · '
        f"PEAK ≥ {PEAK_THRESHOLD_MW:,.0f} MW</div>"
    )


def build_uncertainty_chart(result: dict[str, Any], lag_24: float, lag_168: float) -> Figure:
    """Plot the P10–P90 forecast range against yesterday's and last week's demand.

    Uses `matplotlib.figure.Figure` directly (not pyplot) so figures are garbage
    collected normally and never accumulate in a global pyplot registry.
    """
    tier, color = classify_load(result["predicted_demand_mw"])

    fig = Figure(figsize=(7.5, 3.6), dpi=110)
    fig.patch.set_facecolor(COLORS["panel"])
    ax = fig.add_subplot(111)
    ax.set_facecolor(COLORS["panel"])

    labels = ["Last Week\n(lag_168)", "Yesterday\n(lag_24)", "Forecast\n(P10–P90)"]
    x_pos = [0, 1, 2]

    # Reference bars for historical demand at the same hour.
    ax.bar(x_pos[:2], [lag_168, lag_24], width=0.5, color=COLORS["border"], edgecolor=COLORS["muted"], linewidth=0.8)

    # Forecast point with asymmetric P10–P90 error bar.
    point = result["predicted_demand_mw"]
    ax.errorbar(
        [2], [point],
        yerr=[[max(point - result["p10_mw"], 0.0)], [max(result["p90_mw"] - point, 0.0)]],
        fmt="o", color=color, ecolor=color, elinewidth=3, capsize=10, markersize=10,
    )

    # Load tier threshold lines.
    ax.axhline(ELEVATED_THRESHOLD_MW, color=COLORS["elevated"], linestyle="--", linewidth=1, alpha=0.7)
    ax.axhline(PEAK_THRESHOLD_MW, color=COLORS["peak"], linestyle="--", linewidth=1, alpha=0.7)
    ax.text(2.45, ELEVATED_THRESHOLD_MW, " ELEVATED", color=COLORS["elevated"], fontsize=8, va="center")
    ax.text(2.45, PEAK_THRESHOLD_MW, " PEAK", color=COLORS["peak"], fontsize=8, va="center")

    # Y-axis range padded around all plotted values and thresholds.
    values = [lag_168, lag_24, result["p10_mw"], result["p90_mw"], ELEVATED_THRESHOLD_MW, PEAK_THRESHOLD_MW]
    ax.set_ylim(min(values) * 0.9, max(values) * 1.05)
    ax.set_xlim(-0.5, 2.9)

    # Dark styling.
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, color=COLORS["text"], fontsize=9)
    ax.tick_params(axis="y", colors=COLORS["muted"], labelsize=8)
    ax.set_ylabel("MW", color=COLORS["muted"], fontsize=9)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
    ax.grid(axis="y", color=COLORS["border"], linewidth=0.6, alpha=0.6)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(f"Forecast Range vs History · {tier}", color=COLORS["text"], fontsize=11, loc="left")

    fig.tight_layout()
    return fig


# === GRADIO CALLBACKS ===
def run_forecast(
    hour: int,
    dow: int,
    month: int,
    is_weekend: bool,
    is_holiday: bool,
    lag_24: float,
    lag_48: float,
    lag_168: float,
    roll_24: float,
    roll_168: float,
    temperature_2m_mean: float,
    relative_humidity_2m_mean: float,
    shortwave_radiation_mean: float,
) -> tuple[str, Figure]:
    """Map UI inputs to the 13 model features, run inference, and render results.

    Returns:
        A tuple of (KPI/badge HTML, matplotlib uncertainty chart).
    """
    record = {
        "hour": int(hour),
        "dow": int(dow),
        "month": int(month),
        "is_weekend": int(bool(is_weekend)),
        "is_holiday_int": int(bool(is_holiday)),
        "lag_24": float(lag_24),
        "lag_48": float(lag_48),
        "lag_168": float(lag_168),
        "roll_24": float(roll_24),
        "roll_168": float(roll_168),
        "temperature_2m_mean": float(temperature_2m_mean),
        "relative_humidity_2m_mean": float(relative_humidity_2m_mean),
        "shortwave_radiation_mean": float(shortwave_radiation_mean),
    }
    prediction = predict_demand(record)[0]
    html = render_kpi_html(prediction, hour=int(hour))
    chart = build_uncertainty_chart(prediction, lag_24=float(lag_24), lag_168=float(lag_168))
    return html, chart


def load_scenario(name: str) -> list[Any]:
    """Return the 13 input values for a named scenario preset."""
    return list(SCENARIOS[name])


def weekend_from_dow(dow: int) -> bool:
    """Auto-set the weekend checkbox when the day of week changes (Sat=5, Sun=6)."""
    return int(dow) >= 5


def _dark_figure(figsize: tuple[float, float] = (8.0, 3.6)) -> tuple[Figure, Any]:
    fig = Figure(figsize=figsize, dpi=110)
    fig.patch.set_facecolor(COLORS["panel"])
    ax = fig.add_subplot(111)
    ax.set_facecolor(COLORS["panel"])
    ax.tick_params(colors=COLORS["muted"], labelsize=8)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.grid(axis="y", color=COLORS["border"], linewidth=0.6, alpha=0.6)
    return fig, ax


def render_monitoring_html(metrics: dict[str, Any]) -> str:
    """Render rolling model performance KPI cards."""
    if metrics["n_matched"] == 0:
        return (
            '<div class="meta">No matched forecast vs. actual hours yet. '
            "Upload an IEMOP RTD Regional Summaries CSV and generate a 24h forecast to begin tracking.</div>"
        )
    return (
        '<div class="kpi-grid">'
        f'<div class="kpi primary"><div class="label">Rolling MAPE</div>'
        f'<div class="value">{metrics["mape_pct"]:.2f}<span class="unit">%</span></div></div>'
        f'<div class="kpi"><div class="label">Peak MAPE</div>'
        f'<div class="value">{metrics["peak_mape_pct"]:.2f}<span class="unit">%</span></div></div>'
        f'<div class="kpi"><div class="label">MAE</div>'
        f'<div class="value">{metrics["mae_mw"]:,.0f}<span class="unit">MW</span></div></div>'
        f'<div class="kpi"><div class="label">P10–P90 Coverage</div>'
        f'<div class="value">{metrics["p10_p90_coverage_pct"]:.1f}<span class="unit">%</span></div></div>'
        "</div>"
        f'<div class="meta">Matched hours (last 30d): {metrics["n_matched"]:,}</div>'
    )


def build_monitoring_chart(metrics: dict[str, Any]) -> Figure:
    """Plot logged P50/point forecasts against actual IEMOP demand."""
    fig, ax = _dark_figure()
    records = metrics.get("records", [])
    if not records:
        ax.set_title("Predicted vs. Actual Demand (waiting for matched data)", color=COLORS["muted"], fontsize=10)
        fig.tight_layout()
        return fig

    df_m = pd.DataFrame(records)
    df_m["time"] = pd.to_datetime(df_m["time"])
    ax.plot(df_m["time"], df_m["actual_mw"], color=COLORS["text"], lw=1.4, label="Actual (IEMOP)")
    ax.plot(df_m["time"], df_m["predicted_demand_mw"], color=COLORS["accent"], lw=1.2, label="Forecast")
    ax.fill_between(df_m["time"], df_m["p10_mw"], df_m["p90_mw"], color=COLORS["accent"], alpha=0.2, label="P10–P90")
    ax.set_title("Continuous Model Performance · Predicted vs. Actual", color=COLORS["text"], fontsize=10, loc="left")
    ax.set_ylabel("MW", color=COLORS["muted"], fontsize=9)
    ax.legend(facecolor=COLORS["panel_alt"], edgecolor=COLORS["border"], labelcolor=COLORS["text"], fontsize=8)
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def ingest_iemop_file(file_objs: Any) -> tuple[str, str, Figure]:
    """Ingest one or more uploaded IEMOP RTD CSVs in chronological day order."""
    if not file_objs:
        metrics = compute_monitoring_metrics(days=30)
        msg = '<div class="meta">Please select one or more IEMOP RTD CSV files first.</div>'
        return msg, render_monitoring_html(metrics), build_monitoring_chart(metrics)

    files = file_objs if isinstance(file_objs, (list, tuple)) else [file_objs]
    parsed: list[tuple[pd.Timestamp, pd.Timestamp, str, pd.DataFrame]] = []
    errors: list[str] = []

    for f in files:
        path = f.name if hasattr(f, "name") else f
        filename = html.escape(Path(str(path)).name)
        try:
            hourly_df = parse_iemop_rtd_csv(path)
            parsed.append((hourly_df["time"].min(), hourly_df["time"].max(), filename, hourly_df))
        except Exception as exc:
            errors.append(f"<div>• <code>{filename}</code>: {html.escape(str(exc))}</div>")

    parsed.sort(key=lambda item: item[0])

    rows_html: list[str] = []
    total_rows = 0
    for start_ts, end_ts, filename, hourly_df in parsed:
        rows_saved = upsert_actuals(hourly_df, source="iemop_csv")
        total_rows += rows_saved
        rows_html.append(
            f"<div>• <strong>{start_ts:%Y-%m-%d}</strong> (<code>{filename}</code>) — "
            f"{rows_saved:,} hrs ({start_ts:%H:%M}→{end_ts:%H:%M})</div>"
        )

    blocks: list[str] = []
    if parsed:
        recent_count = len(load_recent_actuals(hours=168))
        span_start = parsed[0][0].strftime("%Y-%m-%d")
        span_end = parsed[-1][1].strftime("%Y-%m-%d")
        blocks.append(
            '<div class="ingest-box">'
            f"<div>Ingested <strong>{total_rows:,} hourly records</strong> across "
            f"<strong>{len(parsed)} file(s)</strong> ({span_start} → {span_end})</div>"
            f'<div class="meta" style="margin-top:4px;">Monitoring DB: {recent_count}/168 recent hours ready</div>'
            f'<div class="ingest-scroll">{"".join(rows_html)}</div>'
            "</div>"
        )
    if errors:
        blocks.append(
            '<div class="ingest-box" style="margin-top:8px;">'
            "<div><strong>Failed files:</strong></div>"
            f'<div class="ingest-scroll">{"".join(errors)}</div>'
            "</div>"
        )

    status = "".join(blocks) if blocks else '<div class="meta">No valid CSV files were ingested.</div>'
    metrics = compute_monitoring_metrics(days=30)
    return status, render_monitoring_html(metrics), build_monitoring_chart(metrics)


def clear_recorded_data() -> tuple[None, str, str, None, str, Figure]:
    """Clear all actuals and forecasts from monitoring.db and reset Live UI panels."""
    clear_monitoring_db()
    metrics = compute_monitoring_metrics(days=30)
    status = '<div class="meta">Cleared all recorded actuals and forecasts from monitoring.db.</div>'
    return None, status, "", None, render_monitoring_html(metrics), build_monitoring_chart(metrics)


def run_live_24h_forecast() -> tuple[str, Figure]:
    """Fetch Open-Meteo 24h weather, run recursive 24h forecast, and log to monitoring.db."""
    history_df = load_recent_actuals(hours=168)
    if len(history_df) < 168:
        fig, ax = _dark_figure()
        ax.set_title("Need at least 168 hourly actuals in monitoring.db", color=COLORS["elevated"], fontsize=10)
        fig.tight_layout()
        return (
            f'<div class="meta">Found {len(history_df)}/168 hours in monitoring.db. '
            "Upload at least 7 days of IEMOP RTD CSV data first.</div>",
            fig,
        )

    start_date, end_date = get_next_24h_date_window(history_df)
    weather_df = fetch_luzon_weather_forecast(start_date=start_date, end_date=end_date)
    forecasts = predict_next_24h(history_df, weather_df)
    upsert_predictions(pd.DataFrame(forecasts))

    df_f = pd.DataFrame(forecasts)
    df_f["time"] = pd.to_datetime(df_f["time"])
    win_start = df_f["time"].min()
    win_end = df_f["time"].max()
    peak_row = df_f.loc[df_f["predicted_demand_mw"].idxmax()]
    tier, color = classify_load(float(peak_row["predicted_demand_mw"]))

    kpi_html = (
        f'<div class="badge" style="color:{color};border-color:{color};background:{color}1a;">'
        f'<span class="dot" style="background:{color};"></span>NEXT 24H PEAK · {tier}</div>'
        '<div class="kpi-grid">'
        f'<div class="kpi primary"><div class="label">Peak Forecast</div>'
        f'<div class="value">{peak_row["predicted_demand_mw"]:,.0f}<span class="unit">MW</span></div></div>'
        f'<div class="kpi"><div class="label">Peak Hour</div>'
        f'<div class="value">{peak_row["time"]:%H:%M}</div></div>'
        f'<div class="kpi"><div class="label">24h Mean</div>'
        f'<div class="value">{df_f["predicted_demand_mw"].mean():,.0f}<span class="unit">MW</span></div></div>'
        f'<div class="kpi"><div class="label">Max Band Width</div>'
        f'<div class="value">{df_f["uncertainty_band_mw"].max():,.0f}<span class="unit">MW</span></div></div>'
        "</div>"
        f'<div class="meta">FORECAST WINDOW {win_start:%Y-%m-%d %H:%M} → {win_end:%Y-%m-%d %H:%M} · '
        f"OPEN-METEO ({start_date} → {end_date})</div>"
    )

    fig, ax = _dark_figure()
    ax.plot(df_f["time"], df_f["predicted_demand_mw"], color=COLORS["accent"], lw=1.8, label="Forecast (MW)")
    ax.fill_between(df_f["time"], df_f["p10_mw"], df_f["p90_mw"], color=COLORS["accent"], alpha=0.2, label="P10–P90")
    ax.axhline(PEAK_THRESHOLD_MW, color=COLORS["peak"], linestyle="--", lw=1.0, alpha=0.7, label="Peak Alert")
    ax.set_title(
        f"Next 24-Hour Luzon Demand Outlook ({win_start:%Y-%m-%d %H:%M} → {win_end:%Y-%m-%d %H:%M})",
        color=COLORS["text"],
        fontsize=10,
        loc="left",
    )
    ax.set_ylabel("MW", color=COLORS["muted"], fontsize=9)
    ax.legend(facecolor=COLORS["panel_alt"], edgecolor=COLORS["border"], labelcolor=COLORS["text"], fontsize=8)
    fig.autofmt_xdate()
    fig.tight_layout()
    return kpi_html, fig


def refresh_monitoring_panel() -> tuple[str, Figure]:
    metrics = compute_monitoring_metrics(days=30)
    return render_monitoring_html(metrics), build_monitoring_chart(metrics)


HERO_HTML = """
<div class="hero">
  <div class="eyebrow">LUZON GRID · DEMAND DESK</div>
  <h1>Hourly Electricity Demand Forecast</h1>
  <p>
    Day-ahead hourly demand forecasting for the Luzon Grid, built on NGCP load data,
    multi-city weather, and Philippine holidays. A gradient-boosted model produces a point
    forecast with P10 / P50 / P90 uncertainty bounds so traders and grid planners can size
    risk around peak hours.
  </p>
  <div class="tags">
    <span class="tag">HistGradientBoosting</span>
    <span class="tag">P10 · P50 · P90</span>
    <span class="tag">Trained 2013–2024</span>
    <span class="tag">13 features</span>
  </div>
</div>
"""


def build_gradio_ui() -> gr.Blocks:
    """Build the trader-style Gradio Blocks dashboard.

    Note: In Gradio 6, `theme` and `css` are passed when mounting/launching.
    Use `UI_CSS` and `build_theme()` with `gr.mount_gradio_app(...)` in `app.py`.
    """
    defaults = SCENARIOS[DEFAULT_SCENARIO]

    with gr.Blocks(title="Luzon Grid · Demand Desk") as demo:
        gr.HTML(HERO_HTML)

        with gr.Tabs():
            with gr.Tab("Scenario Simulator"):
                with gr.Row(elem_id="main-row", equal_height=False):
                    # ---------------- INPUTS PANEL (left on desktop) ----------------
                    with gr.Column(scale=1, min_width=320):
                        gr.Markdown("**Scenarios**")
                        with gr.Row():
                            scenario_buttons = [
                                gr.Button(name, size="sm", variant="secondary", elem_classes="scenario-btn")
                                for name in SCENARIOS
                            ]

                        with gr.Accordion("Calendar", open=True):
                            hour = gr.Slider(0, 23, value=defaults[0], step=1, label="Hour of Day")
                            dow = gr.Dropdown(DOW_CHOICES, value=defaults[1], label="Day of Week")
                            month = gr.Dropdown(MONTH_CHOICES, value=defaults[2], label="Month")
                            with gr.Row():
                                is_weekend = gr.Checkbox(value=defaults[3], label="Weekend")
                                is_holiday = gr.Checkbox(value=defaults[4], label="PH Holiday")

                        with gr.Accordion("Demand History (MW)", open=False):
                            lag_24 = gr.Number(value=defaults[5], label="Yesterday, same hour", info="(lag_24)")
                            lag_48 = gr.Number(value=defaults[6], label="2 days ago, same hour", info="(lag_48)")
                            lag_168 = gr.Number(value=defaults[7], label="Last week, same hour", info="(lag_168)")
                            roll_24 = gr.Number(value=defaults[8], label="Past 24-Hour average", info="(roll_24)")
                            roll_168 = gr.Number(value=defaults[9], label="Past 7-Day average", info="(roll_168)")

                        with gr.Accordion("Weather (Luzon average)", open=False):
                            temperature = gr.Slider(15.0, 42.0, value=defaults[10], step=0.1, label="Temperature (°C)")
                            humidity = gr.Slider(20.0, 100.0, value=defaults[11], step=0.5, label="Relative Humidity (%)")
                            radiation = gr.Slider(0.0, 1100.0, value=defaults[12], step=10.0, label="Solar Radiation (W/m²)")

                        forecast_btn = gr.Button("Run Forecast", variant="primary", size="lg")

                    # ---------------- RESULTS PANEL (right on desktop, top on mobile) ----------------
                    with gr.Column(scale=2, min_width=320):
                        kpi_html = gr.HTML()
                        chart = gr.Plot(show_label=False)

            with gr.Tab("Live Demand & Performance"):
                with gr.Row():
                    with gr.Column(scale=1, min_width=300):
                        iemop_file = gr.File(
                            label="Upload IEMOP RTD CSVs (Luzon)",
                            file_types=[".csv"],
                            file_count="multiple",
                            height=180,
                        )
                        ingest_btn = gr.Button("Ingest IEMOP Regional Summary CSVs", variant="secondary")
                        ingest_status = gr.HTML("")
                        live_24h_btn = gr.Button("Generate Next 24h Forecast (Open-Meteo)", variant="primary")
                        refresh_metrics_btn = gr.Button("Refresh Monitoring Metrics", variant="secondary")
                        clear_db_btn = gr.Button("Clear All Recorded Data", variant="stop")
                    with gr.Column(scale=2, min_width=320):
                        live_24h_html = gr.HTML()
                        live_24h_chart = gr.Plot(show_label=False)
                        monitoring_html = gr.HTML()
                        monitoring_chart = gr.Plot(show_label=False)

        # Shared input order (must match SCENARIOS value order and run_forecast signature).
        inputs = [
            hour, dow, month, is_weekend, is_holiday,
            lag_24, lag_48, lag_168, roll_24, roll_168,
            temperature, humidity, radiation,
        ]
        outputs = [kpi_html, chart]

        # Event wiring
        forecast_btn.click(run_forecast, inputs=inputs, outputs=outputs)
        dow.change(weekend_from_dow, inputs=dow, outputs=is_weekend)
        for button in scenario_buttons:
            # Fill all inputs from the preset, then immediately run the forecast.
            button.click(
                lambda name=button.value: load_scenario(name), inputs=None, outputs=inputs
            ).then(run_forecast, inputs=inputs, outputs=outputs)

        ingest_btn.click(ingest_iemop_file, inputs=iemop_file, outputs=[ingest_status, monitoring_html, monitoring_chart])
        live_24h_btn.click(run_live_24h_forecast, inputs=None, outputs=[live_24h_html, live_24h_chart]).then(
            refresh_monitoring_panel, inputs=None, outputs=[monitoring_html, monitoring_chart]
        )
        refresh_metrics_btn.click(refresh_monitoring_panel, inputs=None, outputs=[monitoring_html, monitoring_chart])
        clear_db_btn.click(
            clear_recorded_data,
            inputs=None,
            outputs=[iemop_file, ingest_status, live_24h_html, live_24h_chart, monitoring_html, monitoring_chart],
        )

        # Render the default scenario and current monitoring state on load.
        demo.load(run_forecast, inputs=inputs, outputs=outputs)
        demo.load(refresh_monitoring_panel, inputs=None, outputs=[monitoring_html, monitoring_chart])

    return demo
