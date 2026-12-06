"""Enterprise dark-mode Gradio dashboard for Luzon Grid electricity demand forecasting & monitoring.

Layout (responsive):
- Compact top header bar with brand title and text-only time-range tabs (30 Days / 7 Days / Yesterday).
- Desktop: flat dark controls column on the left (~1/3 width), forecast & monitoring cards on the right.
- Mobile (< 768px): panels stack vertically with results shown on top.

Built only with Gradio Blocks, custom CSS, and matplotlib (no extra dependencies).
"""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any

import gradio as gr
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.patches import Patch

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
ELEVATED_THRESHOLD_MW: float = 11500.0
PEAK_THRESHOLD_MW: float = PEAK_ALERT_THRESHOLD_MW

# === COLOR PALETTE (enterprise dark charcoal + mint green + teal/yellow/magenta data accents) ===
COLORS: dict[str, str] = {
    "bg": "#1E1E1E",
    "surface": "#252729",
    "card": "#2B2E30",
    "card_hover": "#333638",
    "border": "#36393C",
    "text": "#F0F2F4",
    "muted": "#A0A0A0",
    "mint": "#1ED760",
    "mint_hover": "#19C254",
    "teal": "#17B8B8",
    "yellow": "#F2B705",
    "magenta": "#E52165",
    # Load tier aliases (preserve semantic mapping)
    "normal": "#17B8B8",
    "elevated": "#F2B705",
    "peak": "#E52165",
}

SANS_FONTS = ["Inter", "-apple-system", "BlinkMacSystemFont", "Segoe UI", "Roboto", "sans-serif"]
MONO_FONTS = ["ui-monospace", "SFMono-Regular", "Consolas", "Menlo", "monospace"]

RANGE_OPTIONS: dict[int, str] = {30: "30 Days", 7: "7 Days", 1: "Yesterday"}

# === CUSTOM CSS ===
UI_CSS = f"""
footer {{ display: none !important; }}
.gradio-container {{
    max-width: 1280px !important;
    margin: 0 auto !important;
    padding: 16px 20px 28px !important;
    background: {COLORS['bg']} !important;
}}

/* Remove default Gradio chrome/rounding on wrappers */
.gradio-container .block,
.gradio-container .panel,
.gradio-container .form {{
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    border-radius: 3px !important;
}}

/* Top enterprise header bar */
#top-bar {{
    background: {COLORS['surface']};
    border-bottom: 1px solid {COLORS['border']};
    padding: 12px 18px;
    margin-bottom: 16px;
    border-radius: 3px;
    align-items: center;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.25);
}}
.brand-wrap {{ display: flex; flex-wrap: wrap; align-items: baseline; gap: 4px 12px; }}
.brand-title {{ color: {COLORS['text']}; font-size: 18px; font-weight: 700; letter-spacing: -0.01em; margin: 0; }}
.brand-sub {{ color: {COLORS['muted']}; font-size: 12px; margin: 0; }}

/* Text-only range tabs (no pills, no borders) */
#range-tabs {{ justify-content: flex-end; gap: 6px !important; flex-wrap: nowrap; overflow-x: auto; }}
button.range-tab {{
    background: transparent !important;
    border: none !important;
    border-bottom: 2px solid transparent !important;
    border-radius: 0 !important;
    box-shadow: none !important;
    color: {COLORS['muted']} !important;
    font-size: 13px !important;
    font-weight: 500 !important;
    padding: 6px 10px !important;
    min-width: auto !important;
    width: auto !important;
    white-space: nowrap !important;
}}
button.range-tab:hover {{ color: {COLORS['text']} !important; }}
button.range-tab-active {{
    color: {COLORS['mint']} !important;
    border-bottom: 2px solid {COLORS['mint']} !important;
    font-weight: 600 !important;
}}

/* Controls panel & flat solid buttons (sharp 3px corners, no outlines/pills) */
#controls-col {{
    background: {COLORS['surface']} !important;
    border: 1px solid {COLORS['border']} !important;
    border-radius: 3px !important;
    padding: 16px !important;
    box-shadow: 0 4px 14px rgba(0, 0, 0, 0.22) !important;
}}
.panel-heading {{
    color: {COLORS['text']};
    font-size: 14px;
    font-weight: 700;
    margin: 0 0 4px;
}}
.panel-desc {{
    color: {COLORS['muted']};
    font-size: 12px;
    line-height: 1.45;
    margin: 0 0 12px;
}}
#controls-col button,
#controls-col .upload-button {{
    border-radius: 3px !important;
    border: 1px solid rgba(255, 255, 255, 0.06) !important;
    outline: none !important;
    box-shadow: none !important;
    font-weight: 600 !important;
    font-size: 13px !important;
    padding: 10px 14px !important;
    transition: background-color 0.12s ease;
}}
#controls-col button.primary {{
    background: {COLORS['mint']} !important;
    color: #111315 !important;
    border-color: transparent !important;
}}
#controls-col button.primary:hover {{ background: {COLORS['mint_hover']} !important; }}
#controls-col button.secondary {{
    background: {COLORS['card']} !important;
    color: {COLORS['text']} !important;
}}
#controls-col button.secondary:hover {{ background: {COLORS['card_hover']} !important; }}
#controls-col button.stop {{
    background: #3A232B !important;
    color: #F2A6BC !important;
}}
#controls-col button.stop:hover {{ background: #4C2835 !important; }}

/* Flat dark enterprise cards */
.card {{
    background: {COLORS['card']};
    border-radius: 3px;
    padding: 18px 20px;
    box-shadow: 0 4px 14px rgba(0, 0, 0, 0.24);
}}
.card-header {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 6px 12px;
    margin-bottom: 12px;
}}
.card-title {{ color: {COLORS['text']}; font-size: 17px; font-weight: 700; margin: 0; }}
.card-status {{ font-size: 12px; font-weight: 700; letter-spacing: 0.06em; text-transform: uppercase; white-space: nowrap; }}
.empty-note {{ color: {COLORS['muted']}; font-size: 13px; line-height: 1.5; margin: 0; }}

/* Square color legend (squares, never circles) */
.legend-row {{ display: flex; flex-wrap: wrap; gap: 8px 16px; margin-bottom: 12px; }}
.legend-item {{ display: inline-flex; align-items: center; gap: 7px; color: {COLORS['muted']}; font-size: 12px; }}
.legend-sq {{ width: 9px; height: 9px; border-radius: 1px; display: inline-block; flex-shrink: 0; }}

/* Right-aligned data table (low-contrast dividers, no white outlines) */
.gradio-container .metric-table,
.gradio-container .metric-table thead,
.gradio-container .metric-table tbody,
.gradio-container .metric-table tr,
.gradio-container .metric-table th,
.gradio-container .metric-table td {{
    border: none !important;
    outline: none !important;
    background: transparent !important;
    box-shadow: none !important;
}}
.gradio-container .metric-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 13px;
    margin-top: 4px;
    border-top: 1px solid rgba(255, 255, 255, 0.06) !important;
}}
.gradio-container .metric-table th {{
    color: {COLORS['muted']};
    font-weight: 600;
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    padding: 8px 2px 7px !important;
    border-bottom: 1px solid rgba(255, 255, 255, 0.08) !important;
    text-align: left;
}}
.gradio-container .metric-table th.num,
.gradio-container .metric-table td.num {{
    text-align: right;
    font-variant-numeric: tabular-nums;
    font-family: {', '.join(MONO_FONTS)};
    white-space: nowrap;
}}
.gradio-container .metric-table td {{
    color: {COLORS['text']};
    padding: 9px 2px !important;
    border-bottom: 1px solid rgba(255, 255, 255, 0.045) !important;
}}
.gradio-container .metric-table tbody tr:last-child td {{
    border-bottom: none !important;
}}
.gradio-container .metric-table td.lbl {{ color: {COLORS['muted']}; }}
.gradio-container .metric-table tr.highlight td {{
    color: {COLORS['mint']};
    font-weight: 700;
    padding-top: 10px !important;
}}

/* Tiny green-triangle insight bullets */
.insights {{ list-style: none; padding: 0; margin: 12px 0 0; }}
.insights li {{
    color: {COLORS['muted']};
    font-size: 12px;
    line-height: 1.55;
    padding-left: 14px;
    position: relative;
}}
.insights li::before {{
    content: "▸";
    color: {COLORS['mint']};
    position: absolute;
    left: 0;
    top: 0;
    font-size: 11px;
}}

/* Compact ingestion status box */
.ingest-box {{
    background: {COLORS['card']};
    border-left: 2px solid {COLORS['mint']};
    border-radius: 2px;
    padding: 10px 12px;
    font-size: 12px;
    color: {COLORS['text']};
}}
.ingest-box.err {{ border-left-color: {COLORS['magenta']}; margin-top: 8px; }}
.ingest-scroll {{
    max-height: 140px;
    overflow-y: auto;
    margin-top: 6px;
    padding-top: 6px;
    border-top: 1px solid {COLORS['border']};
    font-family: {', '.join(MONO_FONTS)};
    font-size: 11px;
    color: {COLORS['muted']};
    line-height: 1.6;
}}

/* Plot card wrapper (horizontally scrollable on narrow/mobile viewports like trading apps) */
.plot-card {{
    background: {COLORS['card']} !important;
    border-radius: 3px !important;
    padding: 8px 10px !important;
    box-shadow: 0 4px 14px rgba(0, 0, 0, 0.24) !important;
    overflow-x: auto !important;
    overflow-y: hidden !important;
    -webkit-overflow-scrolling: touch !important;
    scrollbar-width: thin;
    scrollbar-color: rgba(255, 255, 255, 0.16) transparent;
}}
.plot-card::-webkit-scrollbar {{ height: 5px; }}
.plot-card::-webkit-scrollbar-track {{ background: transparent; }}
.plot-card::-webkit-scrollbar-thumb {{ background: rgba(255, 255, 255, 0.16); border-radius: 99px; }}

@media (max-width: 768px) {{
    .gradio-container {{
        padding: 10px 10px 22px !important;
    }}
    #top-bar {{
        padding: 12px 14px;
        margin-bottom: 12px;
    }}
    .brand-title {{ font-size: 16px; }}
    .brand-sub {{ font-size: 11.5px; }}
    #main-row {{ flex-direction: column-reverse !important; gap: 12px !important; }}
    #main-row > div {{ min-width: 0 !important; width: 100% !important; }}
    #controls-col {{ min-width: 0 !important; padding: 14px !important; }}
    #range-tabs {{ justify-content: flex-start; margin-top: 6px; }}
    button.range-tab {{ padding: 8px 12px !important; }}
    .card {{ padding: 14px 14px; }}
    .card-header {{ flex-direction: column; align-items: flex-start; gap: 4px; }}
    .card-title {{ font-size: 16px; }}
    .legend-row {{ gap: 6px 12px; }}
    .gradio-container .metric-table {{ font-size: 13px; }}
    .gradio-container .metric-table td {{ padding: 8px 2px !important; }}

    /* Trading-app style horizontal chart panning on phones */
    .plot-card {{
        padding: 10px 8px 8px !important;
        touch-action: pan-x pan-y;
    }}
    .plot-card::after {{
        content: "← Swipe chart horizontally to pan →";
        display: block;
        position: sticky;
        left: 0;
        text-align: center;
        font-size: 11px;
        color: {COLORS['muted']};
        opacity: 0.72;
        padding-top: 6px;
        letter-spacing: 0.02em;
    }}
    .plot-card .plot-container,
    .plot-card .wrap,
    .plot-card > div {{
        overflow: visible !important;
        min-width: max-content !important;
    }}
    .plot-card img,
    .plot-card svg {{
        min-width: 660px !important;
        width: 660px !important;
        max-width: none !important;
        height: auto !important;
        display: block !important;
    }}
}}
"""


def build_theme() -> gr.themes.Base:
    """Create an always-dark enterprise Gradio theme using system fonts."""
    color_vars = {
        "body_background_fill": COLORS["bg"],
        "body_text_color": COLORS["text"],
        "body_text_color_subdued": COLORS["muted"],
        "background_fill_primary": COLORS["surface"],
        "background_fill_secondary": COLORS["card"],
        "block_background_fill": "transparent",
        "block_border_color": COLORS["border"],
        "border_color_primary": COLORS["border"],
        "table_border_color": "rgba(255, 255, 255, 0.06)",
        "table_even_background_fill": "transparent",
        "table_odd_background_fill": "transparent",
        "button_primary_background_fill": COLORS["mint"],
        "button_primary_background_fill_hover": COLORS["mint_hover"],
        "button_primary_text_color": "#111315",
        "button_secondary_background_fill": COLORS["card"],
        "button_secondary_background_fill_hover": COLORS["card_hover"],
        "button_secondary_text_color": COLORS["text"],
    }
    shape_vars = {
        "block_border_width": "0px",
        "block_radius": "3px",
        "button_large_radius": "3px",
        "button_small_radius": "3px",
    }
    all_vars = {**color_vars, **{f"{k}_dark": v for k, v in color_vars.items()}, **shape_vars}
    return gr.themes.Base(font=SANS_FONTS, font_mono=MONO_FONTS).set(**all_vars)


# === HELPERS ===
def classify_load(demand_mw: float) -> tuple[str, str]:
    """Map a demand forecast (MW) to a load tier label and its accent color."""
    if demand_mw >= PEAK_THRESHOLD_MW:
        return "PEAK", COLORS["peak"]
    if demand_mw >= ELEVATED_THRESHOLD_MW:
        return "ELEVATED", COLORS["elevated"]
    return "NORMAL", COLORS["normal"]


def _dark_figure(figsize: tuple[float, float] = (8.2, 3.4)) -> tuple[Figure, Any]:
    """Create a dark flat matplotlib Figure without touching global pyplot state."""
    fig = Figure(figsize=figsize, dpi=120)
    fig.patch.set_facecolor(COLORS["card"])
    ax = fig.add_subplot(111)
    ax.set_facecolor(COLORS["card"])
    ax.tick_params(colors=COLORS["muted"], labelsize=8.5, length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.grid(axis="y", color="#3A3D40", linewidth=0.6, alpha=0.65)
    return fig, ax


def _plot_glow(ax: Any, x: Any, y: Any, color: str, lw: float = 1.8, fill_alpha: float = 0.12) -> None:
    """Plot a smooth glowing curve with subtle gradient-style fill underneath."""
    ax.plot(x, y, color=color, lw=lw * 3.0, alpha=0.14, solid_capstyle="round")
    ax.plot(x, y, color=color, lw=lw, alpha=0.98, solid_capstyle="round")
    if fill_alpha > 0:
        ax.fill_between(x, y, y.min() * 0.96, color=color, alpha=fill_alpha, linewidth=0)


def _legend_squares(items: list[tuple[str, str]]) -> str:
    """Render inline square-marker color legend items."""
    parts = [
        f'<span class="legend-item"><span class="legend-sq" style="background:{color};"></span>{label}</span>'
        for label, color in items
    ]
    return f'<div class="legend-row">{"".join(parts)}</div>'


def _db_readiness_html() -> str:
    """Render a compact status summary of hours currently stored in monitoring.db."""
    recent_count = len(load_recent_actuals(hours=168))
    color = COLORS["mint"] if recent_count >= 168 else COLORS["yellow"]
    state = "Ready for 24h forecast" if recent_count >= 168 else "Upload 7 days of IEMOP CSVs to enable forecasting"
    return (
        '<div class="ingest-box">'
        f'<div>Monitoring DB: <strong style="color:{color};">{recent_count}/168</strong> recent hours</div>'
        f'<div style="color:{COLORS["muted"]};margin-top:2px;">{state}</div>'
        "</div>"
    )


def render_forecast_empty_html() -> str:
    """Clean dark status card shown before a 24h forecast has been generated."""
    return (
        '<div class="card">'
        '<div class="card-header"><h2 class="card-title">24-Hour Demand Outlook</h2></div>'
        '<p class="empty-note">No active 24-hour forecast yet. Upload at least 7 days (168 hours) of '
        "IEMOP RTD Regional Summary CSVs and select <strong>Generate Next 24h Forecast</strong>.</p>"
        "</div>"
    )


def render_monitoring_html(metrics: dict[str, Any], days: int = 30) -> str:
    """Render rolling model performance as a right-aligned table with insights."""
    range_label = RANGE_OPTIONS.get(days, f"{days} Days")
    if metrics["n_matched"] == 0:
        return (
            '<div class="card">'
            f'<div class="card-header"><h2 class="card-title">Model Performance · {range_label}</h2></div>'
            '<p class="empty-note">No matched forecast vs. actual hours yet. '
            "Upload IEMOP RTD Regional Summary CSVs and generate a 24h forecast to begin tracking.</p>"
            "</div>"
        )

    legend = _legend_squares(
        [
            ("Actual (IEMOP)", COLORS["teal"]),
            ("Forecast (P50)", COLORS["yellow"]),
            ("P10–P90 Interval", COLORS["magenta"]),
        ]
    )
    return (
        '<div class="card">'
        f'<div class="card-header"><h2 class="card-title">Model Performance · {range_label}</h2>'
        f'<span class="card-status" style="color:{COLORS["mint"]};">{metrics["n_matched"]:,} MATCHED HRS</span></div>'
        f"{legend}"
        '<table class="metric-table">'
        "<thead><tr><th>Metric</th><th class='num'>Value</th></tr></thead>"
        "<tbody>"
        f'<tr class="highlight"><td>Rolling MAPE</td><td class="num">{metrics["mape_pct"]:.2f}%</td></tr>'
        f'<tr><td class="lbl">Peak MAPE</td><td class="num">{metrics["peak_mape_pct"]:.2f}%</td></tr>'
        f'<tr><td class="lbl">MAE</td><td class="num">{metrics["mae_mw"]:,.0f} MW</td></tr>'
        f'<tr><td class="lbl">P10–P90 Coverage</td><td class="num">{metrics["p10_p90_coverage_pct"]:.1f}%</td></tr>'
        "</tbody></table>"
        '<ul class="insights">'
        f'<li>Evaluated across {metrics["n_matched"]:,} matched hourly intervals over the last {range_label.lower()}.</li>'
        f'<li>80% prediction interval captured {metrics["p10_p90_coverage_pct"]:.1f}% of observed IEMOP demand.</li>'
        "</ul></div>"
    )


def build_monitoring_chart(metrics: dict[str, Any]) -> Figure:
    """Plot logged point forecasts and P10–P90 bands against actual IEMOP demand."""
    records = metrics.get("records", [])
    # Widen multi-day charts smoothly so dense ranges remain readable and pannable
    fig_width = min(12.0, max(8.2, 8.2 + max(0, len(records) - 72) * 0.008))
    fig, ax = _dark_figure(figsize=(fig_width, 3.4))
    if not records:
        fig.tight_layout()
        return fig

    df_m = pd.DataFrame(records)
    df_m["time"] = pd.to_datetime(df_m["time"])

    ax.fill_between(df_m["time"], df_m["p10_mw"], df_m["p90_mw"], color=COLORS["magenta"], alpha=0.14, linewidth=0)
    _plot_glow(ax, df_m["time"], df_m["actual_mw"], COLORS["teal"], lw=1.7, fill_alpha=0.08)
    _plot_glow(ax, df_m["time"], df_m["predicted_demand_mw"], COLORS["yellow"], lw=1.5, fill_alpha=0.0)

    peak_idx = df_m["actual_mw"].idxmax()
    ax.scatter(
        [df_m.loc[peak_idx, "time"]],
        [df_m.loc[peak_idx, "actual_mw"]],
        color=COLORS["teal"],
        edgecolor=COLORS["text"],
        linewidth=1.2,
        s=32,
        zorder=5,
    )

    ax.set_ylabel("MW", color=COLORS["muted"], fontsize=8)
    handles = [
        Patch(facecolor=COLORS["teal"], label="Actual (IEMOP)"),
        Patch(facecolor=COLORS["yellow"], label="Forecast"),
        Patch(facecolor=COLORS["magenta"], alpha=0.45, label="P10–P90"),
    ]
    ax.legend(handles=handles, frameon=False, labelcolor=COLORS["muted"], fontsize=8, loc="upper left", ncol=3)
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def _monitoring_outputs(days: int) -> tuple[str, Any]:
    """Return monitoring HTML and a visible Plot only when matched records exist."""
    metrics = compute_monitoring_metrics(days=days)
    html_out = render_monitoring_html(metrics, days=days)
    if metrics["n_matched"] == 0:
        return html_out, gr.update(value=None, visible=False)
    return html_out, gr.update(value=build_monitoring_chart(metrics), visible=True)


# === GRADIO CALLBACKS ===
def ingest_iemop_file(file_objs: Any, days: int) -> tuple[str, str, Any]:
    """Ingest uploaded IEMOP RTD CSVs in chronological order and refresh monitoring."""
    if not file_objs:
        mon_html, mon_chart = _monitoring_outputs(days)
        return _db_readiness_html(), mon_html, mon_chart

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
            errors.append(f"<div>▸ {filename}: {html.escape(str(exc))}</div>")

    parsed.sort(key=lambda item: item[0])
    rows_html: list[str] = []
    total_rows = 0
    for start_ts, end_ts, filename, hourly_df in parsed:
        rows_saved = upsert_actuals(hourly_df, source="iemop_csv")
        total_rows += rows_saved
        rows_html.append(f"<div>▸ {start_ts:%Y-%m-%d} · {filename} ({rows_saved:,} hrs)</div>")

    blocks: list[str] = []
    if parsed:
        recent_count = len(load_recent_actuals(hours=168))
        span = f"{parsed[0][0]:%Y-%m-%d} → {parsed[-1][1]:%Y-%m-%d}"
        blocks.append(
            '<div class="ingest-box">'
            f"<div>Ingested <strong>{total_rows:,} hrs</strong> across {len(parsed)} file(s) ({span})</div>"
            f'<div style="color:{COLORS["muted"]};margin-top:2px;">Monitoring DB: {recent_count}/168 recent hours ready</div>'
            f'<div class="ingest-scroll">{"".join(rows_html)}</div>'
            "</div>"
        )
    if errors:
        blocks.append(
            '<div class="ingest-box err">'
            "<div><strong>Failed files</strong></div>"
            f'<div class="ingest-scroll">{"".join(errors)}</div>'
            "</div>"
        )

    status = "".join(blocks) if blocks else _db_readiness_html()
    mon_html, mon_chart = _monitoring_outputs(days)
    return status, mon_html, mon_chart


def clear_recorded_data(days: int) -> tuple[str, str, Any, str, Any]:
    """Clear all actuals and forecasts from monitoring.db and reset UI panels."""
    clear_monitoring_db()
    mon_html, mon_chart = _monitoring_outputs(days)
    status = (
        '<div class="ingest-box">'
        "<div>Cleared all recorded actuals and forecasts.</div>"
        f'<div style="color:{COLORS["muted"]};margin-top:2px;">Monitoring DB: 0/168 recent hours</div>'
        "</div>"
    )
    return status, render_forecast_empty_html(), gr.update(value=None, visible=False), mon_html, mon_chart


def run_live_24h_forecast() -> tuple[str, Any]:
    """Fetch Open-Meteo 24h weather, run recursive forecast, log to monitoring.db, and render outlook."""
    history_df = load_recent_actuals(hours=168)
    if len(history_df) < 168:
        msg = (
            '<div class="card">'
            '<div class="card-header"><h2 class="card-title">24-Hour Demand Outlook</h2>'
            f'<span class="card-status" style="color:{COLORS["yellow"]};">{len(history_df)}/168 HRS</span></div>'
            '<p class="empty-note">Need at least 168 hourly actuals (7 days) in monitoring.db before generating '
            "a 24-hour forecast. Use <strong>Upload IEMOP RTD CSVs</strong> on the left.</p>"
            "</div>"
        )
        return msg, gr.update(value=None, visible=False)

    start_date, end_date = get_next_24h_date_window(history_df)
    weather_df = fetch_luzon_weather_forecast(start_date=start_date, end_date=end_date)
    forecasts = predict_next_24h(history_df, weather_df)
    upsert_predictions(pd.DataFrame(forecasts))

    df_f = pd.DataFrame(forecasts)
    df_f["time"] = pd.to_datetime(df_f["time"])
    win_start, win_end = df_f["time"].min(), df_f["time"].max()
    peak_row = df_f.loc[df_f["predicted_demand_mw"].idxmax()]
    peak_mw = float(peak_row["predicted_demand_mw"])
    mean_mw = float(df_f["predicted_demand_mw"].mean())
    max_band_mw = float(df_f["uncertainty_band_mw"].max())
    tier, tier_color = classify_load(peak_mw)

    legend = _legend_squares(
        [
            ("Forecast Demand (MW)", COLORS["teal"]),
            ("P10–P90 Band", COLORS["yellow"]),
            ("Peak Alert Threshold", COLORS["magenta"]),
        ]
    )
    outlook_html = (
        '<div class="card">'
        '<div class="card-header"><h2 class="card-title">24-Hour Demand Outlook</h2>'
        f'<span class="card-status" style="color:{tier_color};">NEXT 24H · {tier}</span></div>'
        f"{legend}"
        '<table class="metric-table">'
        "<thead><tr><th>Forecast Metric</th><th class='num'>Value</th></tr></thead>"
        "<tbody>"
        f'<tr class="highlight"><td>Peak Forecast</td><td class="num">{peak_mw:,.0f} MW</td></tr>'
        f'<tr><td class="lbl">Peak Hour</td><td class="num">{peak_row["time"]:%H:%M}</td></tr>'
        f'<tr><td class="lbl">24h Mean Demand</td><td class="num">{mean_mw:,.0f} MW</td></tr>'
        f'<tr><td class="lbl">Max P10–P90 Spread</td><td class="num">{max_band_mw:,.0f} MW</td></tr>'
        "</tbody></table>"
        '<ul class="insights">'
        f"<li>Forecast window: {win_start:%Y-%m-%d %H:%M} → {win_end:%Y-%m-%d %H:%M} (Open-Meteo {start_date} → {end_date}).</li>"
        f"<li>Peak load expected at {peak_row['time']:%H:%M} ({tier.lower()} tier against {PEAK_THRESHOLD_MW:,.0f} MW alert threshold).</li>"
        "</ul></div>"
    )

    fig, ax = _dark_figure()
    ax.fill_between(df_f["time"], df_f["p10_mw"], df_f["p90_mw"], color=COLORS["yellow"], alpha=0.14, linewidth=0)
    _plot_glow(ax, df_f["time"], df_f["predicted_demand_mw"], COLORS["teal"], lw=1.9, fill_alpha=0.10)
    ax.axhline(PEAK_THRESHOLD_MW, color=COLORS["magenta"], linestyle="--", lw=1.1, alpha=0.85)
    ax.scatter(
        [peak_row["time"]],
        [peak_mw],
        color=COLORS["magenta"],
        edgecolor=COLORS["text"],
        linewidth=1.2,
        s=36,
        zorder=5,
    )
    ax.set_ylabel("MW", color=COLORS["muted"], fontsize=8)
    handles = [
        Patch(facecolor=COLORS["teal"], label="Forecast (MW)"),
        Patch(facecolor=COLORS["yellow"], alpha=0.45, label="P10–P90"),
        Patch(facecolor=COLORS["magenta"], label="Peak Alert"),
    ]
    ax.legend(handles=handles, frameon=False, labelcolor=COLORS["muted"], fontsize=8, loc="upper left", ncol=3)
    fig.autofmt_xdate()
    fig.tight_layout()
    return outlook_html, gr.update(value=fig, visible=True)


def select_range(days: int) -> tuple[int, Any, Any, Any, str, Any]:
    """Switch monitoring window (30 / 7 / 1 days) and update active text-tab styling."""
    mon_html, mon_chart = _monitoring_outputs(days)
    cls = lambda target: ["range-tab", "range-tab-active"] if days == target else ["range-tab"]
    return (
        days,
        gr.update(elem_classes=cls(30)),
        gr.update(elem_classes=cls(7)),
        gr.update(elem_classes=cls(1)),
        mon_html,
        mon_chart,
    )


def on_app_load(days: int) -> tuple[str, str, str, Any]:
    """Initialize DB readiness status, empty forecast card, and monitoring panel on page load."""
    mon_html, mon_chart = _monitoring_outputs(days)
    return _db_readiness_html(), render_forecast_empty_html(), mon_html, mon_chart


def build_gradio_ui() -> gr.Blocks:
    """Build the enterprise dark-mode Gradio Blocks dashboard for Luzon Grid forecasting."""
    with gr.Blocks(title="Luzon Grid · Demand Desk") as demo:
        selected_days = gr.State(30)

        # Compact flat header bar with title + text-only range tabs
        with gr.Row(elem_id="top-bar"):
            with gr.Column(scale=3, min_width=240):
                gr.HTML(
                    '<div class="brand-wrap">'
                    '<h1 class="brand-title">Luzon Grid Demand</h1>'
                    '<span class="brand-sub">Live 24h Forecast &amp; Accuracy Monitoring</span>'
                    "</div>"
                )
            with gr.Row(scale=2, elem_id="range-tabs"):
                tab_30d = gr.Button("30 Days", elem_classes=["range-tab", "range-tab-active"])
                tab_7d = gr.Button("7 Days", elem_classes=["range-tab"])
                tab_1d = gr.Button("Yesterday", elem_classes=["range-tab"])

        with gr.Row(elem_id="main-row", equal_height=False):
            # Left controls column (flat solid buttons, no dashed dropzones)
            with gr.Column(scale=1, min_width=260, elem_id="controls-col"):
                gr.HTML(
                    '<div class="panel-heading">Operations</div>'
                    '<div class="panel-desc">Ingest IEMOP RTD Regional Summary CSVs and run '
                    "day-ahead 24-hour demand forecasts with aligned Open-Meteo weather.</div>"
                )
                upload_btn = gr.UploadButton(
                    "Upload IEMOP RTD CSVs",
                    file_types=[".csv"],
                    file_count="multiple",
                    variant="secondary",
                )
                live_24h_btn = gr.Button("Generate Next 24h Forecast", variant="primary")
                refresh_btn = gr.Button("Refresh Metrics", variant="secondary")
                clear_db_btn = gr.Button("Clear Recorded Data", variant="stop")
                ingest_status = gr.HTML("")

            # Right forecast & monitoring cards
            with gr.Column(scale=2, min_width=280):
                live_24h_html = gr.HTML()
                live_24h_chart = gr.Plot(show_label=False, visible=False, elem_classes=["plot-card"])
                monitoring_html = gr.HTML()
                monitoring_chart = gr.Plot(show_label=False, visible=False, elem_classes=["plot-card"])

        # Event wiring
        upload_btn.upload(
            ingest_iemop_file,
            inputs=[upload_btn, selected_days],
            outputs=[ingest_status, monitoring_html, monitoring_chart],
        )
        live_24h_btn.click(
            run_live_24h_forecast,
            inputs=None,
            outputs=[live_24h_html, live_24h_chart],
        ).then(
            _monitoring_outputs,
            inputs=[selected_days],
            outputs=[monitoring_html, monitoring_chart],
        )
        refresh_btn.click(
            _monitoring_outputs,
            inputs=[selected_days],
            outputs=[monitoring_html, monitoring_chart],
        )
        clear_db_btn.click(
            clear_recorded_data,
            inputs=[selected_days],
            outputs=[ingest_status, live_24h_html, live_24h_chart, monitoring_html, monitoring_chart],
        )

        tab_outputs = [selected_days, tab_30d, tab_7d, tab_1d, monitoring_html, monitoring_chart]
        tab_30d.click(lambda: select_range(30), inputs=None, outputs=tab_outputs)
        tab_7d.click(lambda: select_range(7), inputs=None, outputs=tab_outputs)
        tab_1d.click(lambda: select_range(1), inputs=None, outputs=tab_outputs)

        demo.load(
            on_app_load,
            inputs=[selected_days],
            outputs=[ingest_status, live_24h_html, monitoring_html, monitoring_chart],
        )

    return demo
