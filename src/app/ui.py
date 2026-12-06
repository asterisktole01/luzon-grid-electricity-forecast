"""Trader-style Gradio dashboard for Luzon Grid live electricity demand forecasting & monitoring.

Layout (responsive):
- Desktop: controls panel on the left (~1/3 width), forecast & monitoring panels on the right.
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
from src.serving.inference import PEAK_ALERT_THRESHOLD_MW, predict_next_24h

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


def _dark_figure(figsize: tuple[float, float] = (8.0, 3.6)) -> tuple[Figure, Any]:
    """Create a dark-themed matplotlib Figure and Axes without touching global pyplot state."""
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
    """Plot logged point forecasts and P10–P90 bands against actual IEMOP demand."""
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


# === GRADIO CALLBACKS ===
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
    """Fetch Open-Meteo 24h weather for the CSV's next day, run recursive forecast, and log to monitoring.db."""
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
    """Load the latest 30-day rolling metrics and render the Predicted vs. Actual panel."""
    metrics = compute_monitoring_metrics(days=30)
    return render_monitoring_html(metrics), build_monitoring_chart(metrics)


HERO_HTML = """
<div class="hero">
  <div class="eyebrow">LUZON GRID · DEMAND DESK</div>
  <h1>Live Hourly Electricity Demand Forecast &amp; Performance</h1>
  <p>
    Day-ahead 24-hour demand forecasting and continuous model monitoring for the Luzon Grid.
    Upload IEMOP RTD Regional Summary CSVs to automatically fetch aligned 6-city Open-Meteo
    weather, generate P10 / P50 / P90 demand forecasts, and track live accuracy against actuals.
  </p>
  <div class="tags">
    <span class="tag">HistGradientBoosting</span>
    <span class="tag">P10 · P50 · P90</span>
    <span class="tag">IEMOP RTD + Open-Meteo</span>
    <span class="tag">Trained 2013–2024</span>
  </div>
</div>
"""


def build_gradio_ui() -> gr.Blocks:
    """Build the trader-style Gradio Blocks dashboard (Live Demand & Performance main page).

    Note: In Gradio 6, `theme` and `css` are passed when mounting/launching.
    Use `UI_CSS` and `build_theme()` with `gr.mount_gradio_app(...)` in `app.py`.
    """
    with gr.Blocks(title="Luzon Grid · Demand Desk") as demo:
        gr.HTML(HERO_HTML)

        with gr.Row(elem_id="main-row", equal_height=False):
            # ---------------- CONTROLS PANEL (left on desktop) ----------------
            with gr.Column(scale=1, min_width=300):
                iemop_file = gr.File(
                    label="Upload IEMOP RTD CSVs (Luzon)",
                    file_types=[".csv"],
                    file_count="multiple",
                    height=180,
                )
                ingest_btn = gr.Button("Ingest IEMOP Regional Summary CSVs", variant="secondary")
                ingest_status = gr.HTML("")
                live_24h_btn = gr.Button("Generate Next 24h Forecast (Open-Meteo)", variant="primary", size="lg")
                refresh_metrics_btn = gr.Button("Refresh Monitoring Metrics", variant="secondary")
                clear_db_btn = gr.Button("Clear All Recorded Data", variant="stop")

            # ---------------- RESULTS & MONITORING PANEL (right on desktop, top on mobile) ----------------
            with gr.Column(scale=2, min_width=320):
                live_24h_html = gr.HTML()
                live_24h_chart = gr.Plot(show_label=False)
                monitoring_html = gr.HTML()
                monitoring_chart = gr.Plot(show_label=False)

        # Event wiring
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

        # Render current monitoring state as soon as the page loads.
        demo.load(refresh_monitoring_panel, inputs=None, outputs=[monitoring_html, monitoring_chart])

    return demo
