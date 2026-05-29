"""Project configuration for the Istanbul weather forecasting pipeline."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from meteostat import Point


CITY_NAME = "Istanbul"
ISTANBUL_LATITUDE = 41.0082
ISTANBUL_LONGITUDE = 28.9784
ISTANBUL_STATION_ID = "17060"
ISTANBUL = Point(ISTANBUL_LATITUDE, ISTANBUL_LONGITUDE)

START_DATE = datetime(2018, 1, 1)
END_DATE = datetime.today().replace(hour=0, minute=0, second=0, microsecond=0)

EXPERIMENT_NAME = "weather_forecasting_meteostat_istanbul"
TEMPERATURE_MODEL_NAME = "istanbul_temperature_range_model"
CATEGORY_MODEL_NAME = "istanbul_weather_category_xgboost_model"

DATA_DIR = Path("data")
RAW_DATA_PATH = DATA_DIR / "raw" / "istanbul_daily_weather.csv"
PROCESSED_DATA_PATH = DATA_DIR / "processed" / "istanbul_features.csv"
ARTIFACT_DIR = Path("artifacts")
