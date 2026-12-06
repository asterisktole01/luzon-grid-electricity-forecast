from __future__ import annotations

import json
from typing import Any
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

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


def fetch_luzon_weather_forecast(
    forecast_days: int = 2,
    timeout: int = 15,
) -> pd.DataFrame:
    """Fetch hourly weather forecast for the 6 Luzon cities in one batch Open-Meteo call."""
    latitudes = ",".join(str(lat) for lat, _ in LUZON_CITY_COORDS.values())
    longitudes = ",".join(str(lon) for _, lon in LUZON_CITY_COORDS.values())

    params = urlencode(
        {
            "latitude": latitudes,
            "longitude": longitudes,
            "hourly": ",".join(HOURLY_VARS),
            "timezone": "Asia/Manila",
            "forecast_days": forecast_days,
        }
    )
    url = f"{OPEN_METEO_FORECAST_URL}?{params}"
    req = Request(url, headers={"User-Agent": "luzon-grid-electricity-forecast/0.1"})

    with urlopen(req, timeout=timeout) as resp:
        payload = json.loads(resp.read().decode("utf-8"))

    return parse_open_meteo_response(payload)
