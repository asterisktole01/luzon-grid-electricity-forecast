from __future__ import annotations

import json
from typing import Any
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"

# Coordinates matching the 6 Luzon locations used in training
LUZON_CITY_COORDS: dict[str, tuple[float, float]] = {
    "manila": (14.5995, 120.9842),
    "cavite": (14.2456, 120.8786),
    "laguna": (14.1407, 121.4692),
    "batangas": (13.7565, 121.0583),
    "rizal": (14.6037, 121.3084),
    "clark": (15.1859, 120.5603),
}

HOURLY_VARS = ("temperature_2m", "relative_humidity_2m", "shortwave_radiation")


def get_next_24h_date_window(history_df: pd.DataFrame) -> tuple[str, str]:
    """Return `(start_date, end_date)` in `YYYY-MM-DD` for the 24 hours after `history_df` ends.

    Anchoring the weather request to the uploaded CSV's latest timestamp (`last_time + 1h`
    through `last_time + 24h`) lets both live runs and historical/backtest demos fetch the
    exact next-day weather instead of always querying wall-clock today/tomorrow.
    """
    if history_df.empty or "time" not in history_df.columns:
        raise ValueError("history_df must contain at least one 'time' timestamp.")

    last_time = pd.to_datetime(history_df["time"]).max()
    target_start = last_time + pd.Timedelta(hours=1)
    target_end = last_time + pd.Timedelta(hours=24)
    return target_start.strftime("%Y-%m-%d"), target_end.strftime("%Y-%m-%d")


def parse_open_meteo_response(payload: dict[str, Any] | list[dict[str, Any]]) -> pd.DataFrame:
    """Parse Open-Meteo single- or multi-location JSON into 6-city regional means."""
    locations = payload if isinstance(payload, list) else [payload]
    if not locations:
        raise ValueError("Open-Meteo response is empty.")

    times = pd.to_datetime(locations[0]["hourly"]["time"])
    result = pd.DataFrame({"time": times})

    for var in HOURLY_VARS:
        city_arrays = [np.asarray(loc["hourly"][var], dtype=float) for loc in locations]
        result[f"{var}_mean"] = np.nanmean(np.vstack(city_arrays), axis=0).round(3)

    return result.sort_values("time").reset_index(drop=True)


def _fetch_open_meteo_json(base_url: str, query_params: dict[str, Any], timeout: int) -> Any:
    """Execute an HTTP GET request against an Open-Meteo endpoint and return decoded JSON."""
    url = f"{base_url}?{urlencode(query_params)}"
    req = Request(url, headers={"User-Agent": "luzon-grid-electricity-forecast/0.1"})
    with urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_luzon_weather_forecast(
    forecast_days: int = 2,
    start_date: str | pd.Timestamp | None = None,
    end_date: str | pd.Timestamp | None = None,
    timeout: int = 15,
) -> pd.DataFrame:
    """Fetch hourly weather for the 6 Luzon cities in one batch Open-Meteo call.

    When `start_date` (and optional `end_date`) are supplied—e.g. derived from the latest
    timestamp in an uploaded IEMOP CSV—queries that exact date window on `/v1/forecast`
    (which covers future forecasts + ~3 months of recent past dates), automatically falling
    back to `/v1/archive` if the dates are older historical backtest dates.
    """
    latitudes = ",".join(str(lat) for lat, _ in LUZON_CITY_COORDS.values())
    longitudes = ",".join(str(lon) for _, lon in LUZON_CITY_COORDS.values())

    query_params: dict[str, Any] = {
        "latitude": latitudes,
        "longitude": longitudes,
        "hourly": ",".join(HOURLY_VARS),
        "timezone": "Asia/Manila",
    }

    if start_date is not None or end_date is not None:
        start_ts = pd.Timestamp(start_date if start_date is not None else end_date)
        end_ts = pd.Timestamp(end_date if end_date is not None else start_date)
        if end_ts < start_ts:
            raise ValueError(f"end_date ({end_ts:%Y-%m-%d}) cannot be earlier than start_date ({start_ts:%Y-%m-%d}).")
        query_params["start_date"] = start_ts.strftime("%Y-%m-%d")
        query_params["end_date"] = end_ts.strftime("%Y-%m-%d")

        try:
            payload = _fetch_open_meteo_json(OPEN_METEO_FORECAST_URL, query_params, timeout=timeout)
        except HTTPError as exc:
            # Older historical CSV dates outside /v1/forecast retention (~92 days) return 400;
            # transparently fall back to Open-Meteo's historical archive endpoint.
            if exc.code == 400:
                payload = _fetch_open_meteo_json(OPEN_METEO_ARCHIVE_URL, query_params, timeout=timeout)
            else:
                raise
    else:
        query_params["forecast_days"] = forecast_days
        payload = _fetch_open_meteo_json(OPEN_METEO_FORECAST_URL, query_params, timeout=timeout)

    return parse_open_meteo_response(payload)
