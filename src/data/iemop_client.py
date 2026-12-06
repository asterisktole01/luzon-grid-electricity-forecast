from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import IO, Any

import numpy as np
import pandas as pd

from src.models.evaluate import evaluate_predictions

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MONITORING_DB = PROJECT_ROOT / "data" / "live" / "monitoring.db"

TIME_COL_CANDIDATES = ("RUN_TIME", "TIME_INTERVAL", "INTERVAL_END", "DATE_TIME", "TIME", "DATETIME")
REGION_COL_CANDIDATES = ("REGION_NAME", "REGION", "GRID")
DEMAND_COL_CANDIDATES = ("DEMAND", "TOTAL_DEMAND", "LOAD", "DEMAND_MW", "LOAD_MW", "MKT_REQT")


def _find_column(columns: pd.Index, candidates: tuple[str, ...], label: str) -> str:
    upper_map = {str(col).strip().upper(): str(col) for col in columns}
    for cand in candidates:
        if cand in upper_map:
            return upper_map[cand]
    raise ValueError(f"Could not find {label} column in CSV. Available columns: {list(columns)}")


def parse_iemop_rtd_csv(source: str | Path | IO[bytes] | IO[str]) -> pd.DataFrame:
    """Parse an IEMOP RTD Regional Summary CSV, filter to Luzon, and aggregate to hourly MW."""
    df = pd.read_csv(source)
    if df.empty:
        raise ValueError("Uploaded IEMOP CSV is empty.")

    time_col = _find_column(df.columns, TIME_COL_CANDIDATES, "timestamp")
    demand_col = _find_column(df.columns, DEMAND_COL_CANDIDATES, "demand")

    upper_map = {str(col).strip().upper(): str(col) for col in df.columns}
    region_col = next((upper_map[c] for c in REGION_COL_CANDIDATES if c in upper_map), None)
    if region_col is not None:
        df = df[df[region_col].astype(str).str.strip().str.upper().isin({"LUZON", "CLUZ"})].copy()
        if df.empty:
            raise ValueError("No rows found for region 'LUZON' or 'CLUZ' in the IEMOP CSV.")

    if "COMMODITY_TYPE" in upper_map:
        comm_col = upper_map["COMMODITY_TYPE"]
        df = df[df[comm_col].astype(str).str.strip().str.upper() == "EN"].copy()
        if df.empty:
            raise ValueError("No energy ('En') rows found in the IEMOP CSV.")

    df["time"] = pd.to_datetime(df[time_col], format="mixed").dt.floor("h")
    df["demand_mw"] = pd.to_numeric(df[demand_col], errors="coerce")
    df = df.dropna(subset=["time", "demand_mw"])

    hourly = (
        df.groupby("time", as_index=False)["demand_mw"]
        .mean()
        .sort_values("time")
        .reset_index(drop=True)
    )
    hourly["demand_mw"] = hourly["demand_mw"].round(2)
    return hourly


def init_monitoring_db(db_path: Path | str = DEFAULT_MONITORING_DB) -> Path:
    """Create the local SQLite monitoring database and tables if they do not exist."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as conn:
        with conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS actuals (
                    time TEXT PRIMARY KEY,
                    demand_mw REAL NOT NULL,
                    source TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS predictions (
                    time TEXT PRIMARY KEY,
                    predicted_demand_mw REAL NOT NULL,
                    p10_mw REAL NOT NULL,
                    p50_mw REAL NOT NULL,
                    p90_mw REAL NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
    return path


def upsert_actuals(
    df_actuals: pd.DataFrame,
    db_path: Path | str = DEFAULT_MONITORING_DB,
    source: str = "iemop_csv",
) -> int:
    """Insert or update hourly Luzon demand actuals in SQLite."""
    path = init_monitoring_db(db_path)
    now_iso = datetime.now(timezone.utc).isoformat()
    rows = [
        (pd.Timestamp(row.time).strftime("%Y-%m-%d %H:%M:%S"), float(row.demand_mw), source, now_iso)
        for row in df_actuals.itertuples(index=False)
    ]
    with closing(sqlite3.connect(path)) as conn:
        with conn:
            conn.executemany(
                """
                INSERT INTO actuals (time, demand_mw, source, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(time) DO UPDATE SET
                    demand_mw = excluded.demand_mw,
                    source = excluded.source,
                    updated_at = excluded.updated_at
                """,
                rows,
            )
    return len(rows)


def upsert_predictions(
    df_preds: pd.DataFrame,
    db_path: Path | str = DEFAULT_MONITORING_DB,
) -> int:
    """Insert or update hourly demand forecasts (point + P10/P50/P90) in SQLite."""
    path = init_monitoring_db(db_path)
    now_iso = datetime.now(timezone.utc).isoformat()
    rows = [
        (
            pd.Timestamp(row.time).strftime("%Y-%m-%d %H:%M:%S"),
            float(row.predicted_demand_mw),
            float(row.p10_mw),
            float(row.p50_mw),
            float(row.p90_mw),
            now_iso,
        )
        for row in df_preds.itertuples(index=False)
    ]
    with closing(sqlite3.connect(path)) as conn:
        with conn:
            conn.executemany(
                """
                INSERT INTO predictions (time, predicted_demand_mw, p10_mw, p50_mw, p90_mw, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(time) DO UPDATE SET
                    predicted_demand_mw = excluded.predicted_demand_mw,
                    p10_mw = excluded.p10_mw,
                    p50_mw = excluded.p50_mw,
                    p90_mw = excluded.p90_mw,
                    created_at = excluded.created_at
                """,
                rows,
            )
    return len(rows)


def load_recent_actuals(
    hours: int = 168,
    db_path: Path | str = DEFAULT_MONITORING_DB,
) -> pd.DataFrame:
    """Load the most recent `hours` of actual demand sorted chronologically."""
    path = init_monitoring_db(db_path)
    with closing(sqlite3.connect(path)) as conn:
        df = pd.read_sql_query(
            "SELECT time, demand_mw FROM actuals ORDER BY time DESC LIMIT ?",
            conn,
            params=(hours,),
        )
    if df.empty:
        return df
    df["time"] = pd.to_datetime(df["time"])
    return df.sort_values("time").reset_index(drop=True)


def clear_monitoring_db(db_path: Path | str = DEFAULT_MONITORING_DB) -> None:
    """Delete all recorded actuals and predictions from the SQLite monitoring database."""
    path = init_monitoring_db(db_path)
    with closing(sqlite3.connect(path)) as conn:
        with conn:
            conn.execute("DELETE FROM actuals")
            conn.execute("DELETE FROM predictions")


def compute_monitoring_metrics(
    days: int = 30,
    db_path: Path | str = DEFAULT_MONITORING_DB,
) -> dict[str, Any]:
    """Compare logged forecasts against actuals over the last `days` days."""
    path = init_monitoring_db(db_path)
    with closing(sqlite3.connect(path)) as conn:
        df = pd.read_sql_query(
            """
            SELECT
                p.time,
                a.demand_mw AS actual_mw,
                p.predicted_demand_mw,
                p.p10_mw,
                p.p50_mw,
                p.p90_mw
            FROM predictions p
            INNER JOIN actuals a ON p.time = a.time
            ORDER BY p.time ASC
            """,
            conn,
        )

    if df.empty:
        return {
            "n_matched": 0,
            "mape_pct": None,
            "peak_mape_pct": None,
            "mae_mw": None,
            "p10_p90_coverage_pct": None,
            "records": [],
        }

    df["time"] = pd.to_datetime(df["time"])
    cutoff = df["time"].max() - pd.Timedelta(days=days)
    recent = df[df["time"] >= cutoff].copy()

    y_true = recent["actual_mw"].to_numpy()
    y_pred = recent["predicted_demand_mw"].to_numpy()
    metrics = evaluate_predictions(y_true, y_pred)
    inside_band = (y_true >= recent["p10_mw"].to_numpy()) & (y_true <= recent["p90_mw"].to_numpy())
    coverage = round(float(np.mean(inside_band) * 100.0), 1)

    recent["time"] = recent["time"].dt.strftime("%Y-%m-%d %H:%M:%S")
    return {
        "n_matched": len(recent),
        **metrics,
        "p10_p90_coverage_pct": coverage,
        "records": recent.to_dict(orient="records"),
    }
