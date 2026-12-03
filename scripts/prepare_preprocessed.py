import os
import sys
from pathlib import Path
import pandas as pd

# Import module
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.data.preprocess import (
    build_master_dataset,
    clean_demand,
    clean_holidays,
    clean_weather,
)
from src.data.load_data import load_csv_data, load_excel_data

# Constants
CITIES = ["manila", "cavite", "laguna", "batangas", "rizal", "clark"]
WEATHER_VARS = [
    "temperature_2m",
    "relative_humidity_2m",
    "cloud_cover",
    "precipitation",
    "shortwave_radiation",
]
SEED = 42 

# Locate data directory 
RAW_DATA_DIR = "E:/Data Science/luzon-grid-electricity-forecast/data/raw/"
OUT_PATH = "E:/Data Science/luzon-grid-electricity-forecast/data/processed/"
DEMAND_FILE = RAW_DATA_DIR + "Hourly Demand.xlsx"
DEMAND_SHEET = "LUZON HOURLY LOAD 2013-2025"
WEATHER_FILERAW = RAW_DATA_DIR + "weather_extra_all_cities_2013_2025.csv"
HOLIDAYS_FILERAW = RAW_DATA_DIR + "holidays_ph_2013_2026.csv"


# 1. Load Datas

raw_demand = load_excel_data(DEMAND_FILE, DEMAND_SHEET, header=1)
raw_weather = load_csv_data(WEATHER_FILERAW)
raw_holidays = load_csv_data(HOLIDAYS_FILERAW)


# 2. Preprocess (reshape, drop column, handle datetime, join)
df_demand = clean_demand(raw_demand)
df_weather = clean_weather(raw_weather)
df_holidays = clean_holidays(raw_holidays)

df_master = build_master_dataset(
    df_demand,
    df_weather,
    df_holidays,
    cities=CITIES,
    weather_vars=WEATHER_VARS,
)

# 3. Save processed dataset

os.makedirs(OUT_PATH, exist_ok=True)
output_path = os.path.join(OUT_PATH, "master_dataset.csv")
df_master.to_csv(output_path)

print(f"Saved master dataset to {output_path} | shape: {df_master.shape}")

