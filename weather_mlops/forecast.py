"""Next-week forecast logic."""

from __future__ import annotations

from datetime import timedelta

import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder


def update_future_weather_inputs(row: pd.Series, category: str) -> pd.Series:
    """Set simple estimated weather inputs for future forecast rows."""
    row = row.copy()
    row["prcp"] = 3.0 if category == "rainy" else 0.0
    row["wspd"] = max(float(row.get("wspd", 0)), 25.0) if category == "windy" else min(
        float(row.get("wspd", 0)), 20.0
    )

    if category == "sunny":
        row["cldc"] = 2.0
        row["tsun"] = 480.0
    elif category == "cloudy":
        row["cldc"] = 7.0
        row["tsun"] = 60.0
    elif category == "rainy":
        row["cldc"] = 8.0
        row["tsun"] = 30.0
    else:
        row["cldc"] = 5.0
        row["tsun"] = 120.0

    return row


def refresh_lag_and_rolling_features(
    history: pd.DataFrame, row: pd.Series, lag_columns: list[str]
) -> pd.Series:
    """Update lag and rolling columns after adding a future row."""
    row = row.copy()
    for col in lag_columns:
        if col not in history.columns:
            continue

        row[f"{col}_lag_1"] = history[col].iloc[-1]
        row[f"{col}_rolling_3"] = pd.concat(
            [history[col].tail(2), pd.Series([row[col]])], ignore_index=True
        ).mean()
        row[f"{col}_rolling_7"] = pd.concat(
            [history[col].tail(6), pd.Series([row[col]])], ignore_index=True
        ).mean()

    return row


def forecast_next_week(
    processed_df: pd.DataFrame,
    feature_columns: list[str],
    temperature_model: Pipeline,
    category_model: Pipeline,
    category_encoder: LabelEncoder,
    days: int = 7,
) -> pd.DataFrame:
    """Build a recursive seven-day forecast."""
    history = processed_df.sort_values("time").copy()
    lag_columns = ["tavg", "tmin", "tmax", "prcp", "wspd", "pres"]
    forecasts = []

    for _ in range(days):
        latest = history.iloc[-1].copy()
        features = latest[feature_columns].to_frame().T

        predicted_tmin, predicted_tmax = temperature_model.predict(features)[0]
        encoded_category = int(category_model.predict(features)[0])
        predicted_category = category_encoder.inverse_transform([encoded_category])[0]
        forecast_date = pd.to_datetime(latest["time"]) + timedelta(days=1)

        forecasts.append(
            {
                "date": forecast_date.date().isoformat(),
                "predicted_tmin": round(float(predicted_tmin), 1),
                "predicted_tmax": round(float(predicted_tmax), 1),
                "predicted_category": predicted_category,
            }
        )

        next_row = latest.copy()
        next_row["time"] = forecast_date
        next_row["year"] = forecast_date.year
        next_row["month"] = forecast_date.month
        next_row["day_of_year"] = forecast_date.dayofyear
        next_row["tmin"] = float(predicted_tmin)
        next_row["tmax"] = float(predicted_tmax)
        next_row["tavg"] = (float(predicted_tmin) + float(predicted_tmax)) / 2
        next_row["weather_category"] = predicted_category
        next_row["target_tmin"] = float(predicted_tmin)
        next_row["target_tmax"] = float(predicted_tmax)
        next_row["target_category"] = predicted_category
        next_row = update_future_weather_inputs(next_row, predicted_category)
        next_row = refresh_lag_and_rolling_features(history, next_row, lag_columns)
        history.loc[len(history)] = next_row

    return pd.DataFrame(forecasts)
