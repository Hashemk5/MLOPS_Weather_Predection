"""Data loading and feature engineering."""

from __future__ import annotations

import numpy as np
import pandas as pd
from meteostat import daily

from weather_mlops.config import (
    CITY_NAME,
    END_DATE,
    ISTANBUL_STATION_ID,
    PROCESSED_DATA_PATH,
    RAW_DATA_PATH,
    START_DATE,
)


def fetch_weather_data() -> pd.DataFrame:
    """Get daily weather data for Istanbul from Meteostat."""
    weather = daily(ISTANBUL_STATION_ID, START_DATE, END_DATE)
    df = weather.fetch()
    if df is None or df.empty:
        raise RuntimeError(
            f"No Meteostat daily data returned for station {ISTANBUL_STATION_ID}."
        )

    df = df.reset_index()
    df.columns = [str(col) for col in df.columns]
    df = df.rename(columns={"temp": "tavg", "snwd": "snow"})
    df["city"] = CITY_NAME
    df["station_id"] = ISTANBUL_STATION_ID
    return df


def fill_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing weather values before feature engineering."""
    df = df.sort_values("time").copy()
    numeric_columns = [
        "tavg",
        "tmin",
        "tmax",
        "prcp",
        "snow",
        "wdir",
        "wspd",
        "wpgt",
        "pres",
        "tsun",
        "rhum",
        "cldc",
    ]

    for col in [column for column in numeric_columns if column in df.columns]:
        if df[col].isna().all():
            df[col] = 0
        elif col in {"prcp", "snow", "tsun"}:
            df[col] = df[col].fillna(0)
        else:
            df[col] = df[col].ffill().bfill()

    return df


def assign_weather_category(row: pd.Series) -> str:
    """Label a day using simple weather rules."""
    precipitation = row.get("prcp", 0) or 0
    wind_speed = row.get("wspd", 0) or 0
    sunshine_minutes = row.get("tsun", np.nan)
    cloud_cover = row.get("cldc", np.nan)

    if precipitation > 0:
        return "rainy"
    if wind_speed >= 25:
        return "windy"
    if pd.notna(sunshine_minutes) and sunshine_minutes >= 360:
        return "sunny"
    if pd.notna(cloud_cover) and cloud_cover <= 3:
        return "sunny"
    if row.get("tmax", 0) >= 24 and precipitation == 0 and wind_speed < 25:
        return "sunny"
    return "cloudy"


def add_features(df: pd.DataFrame, require_targets: bool = True) -> pd.DataFrame:
    """Create model features and tomorrow's targets."""
    df = fill_missing_values(df)
    df["weather_category"] = df.apply(assign_weather_category, axis=1)

    df["month"] = df["time"].dt.month
    df["day_of_year"] = df["time"].dt.dayofyear
    df["year"] = df["time"].dt.year

    lag_columns = ["tavg", "tmin", "tmax", "prcp", "wspd", "pres"]
    for col in lag_columns:
        if col in df.columns:
            df[f"{col}_lag_1"] = df[col].shift(1)
            df[f"{col}_rolling_3"] = df[col].rolling(window=3).mean()
            df[f"{col}_rolling_7"] = df[col].rolling(window=7).mean()

    df["target_tmin"] = df["tmin"].shift(-1)
    df["target_tmax"] = df["tmax"].shift(-1)
    df["target_category"] = df["weather_category"].shift(-1)

    if require_targets:
        return df.dropna().reset_index(drop=True)

    target_columns = {"target_tmin", "target_tmax", "target_category"}
    feature_ready_columns = [col for col in df.columns if col not in target_columns]
    return df.dropna(subset=feature_ready_columns).reset_index(drop=True)


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Choose the numeric columns used for training and serving."""
    excluded = {
        "time",
        "city",
        "station_id",
        "weather_category",
        "target_tmin",
        "target_tmax",
        "target_category",
    }
    return [
        col
        for col in df.columns
        if col not in excluded and pd.api.types.is_numeric_dtype(df[col])
    ]


def save_datasets(raw_df: pd.DataFrame, processed_df: pd.DataFrame) -> None:
    """Save raw and processed data so the run is reproducible."""
    RAW_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    PROCESSED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    raw_df.to_csv(RAW_DATA_PATH, index=False)
    processed_df.to_csv(PROCESSED_DATA_PATH, index=False)
