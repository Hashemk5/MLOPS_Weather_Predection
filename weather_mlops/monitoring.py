"""Simple monitoring check for recent data."""

from __future__ import annotations

import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from weather_mlops.config import (
    ARTIFACT_DIR,
    CITY_NAME,
    EXPERIMENT_NAME,
    ISTANBUL_STATION_ID,
)


def monitor_last_days(
    processed_df: pd.DataFrame,
    feature_columns: list[str],
    temperature_model: Pipeline,
    category_model: Pipeline,
    category_encoder: LabelEncoder,
    days: int = 30,
) -> dict[str, float]:
    """Use the last labeled days as a simulated monitoring window."""
    monitoring_df = processed_df.sort_values("time").tail(days).copy()
    x_recent = monitoring_df[feature_columns]

    temperature_predictions = temperature_model.predict(x_recent)
    category_encoded_predictions = category_model.predict(x_recent)
    category_predictions = category_encoder.inverse_transform(
        category_encoded_predictions.astype(int)
    )

    y_temperature = monitoring_df[["target_tmin", "target_tmax"]]
    y_category = monitoring_df["target_category"]

    metrics = {
        "monitoring_window_days": float(len(monitoring_df)),
        "monitoring_mae_tmin": float(
            mean_absolute_error(
                y_temperature["target_tmin"], temperature_predictions[:, 0]
            )
        ),
        "monitoring_mae_tmax": float(
            mean_absolute_error(
                y_temperature["target_tmax"], temperature_predictions[:, 1]
            )
        ),
        "monitoring_rmse_temperature": float(
            np.sqrt(mean_squared_error(y_temperature, temperature_predictions))
        ),
        "monitoring_category_accuracy": float(
            accuracy_score(y_category, category_predictions)
        ),
        "monitoring_category_f1_macro": float(
            f1_score(y_category, category_predictions, average="macro")
        ),
    }

    monitoring_predictions = pd.DataFrame(
        {
            "date": monitoring_df["time"].dt.date.astype(str),
            "actual_tmin": y_temperature["target_tmin"].to_numpy(),
            "predicted_tmin": temperature_predictions[:, 0],
            "actual_tmax": y_temperature["target_tmax"].to_numpy(),
            "predicted_tmax": temperature_predictions[:, 1],
            "actual_category": y_category.to_numpy(),
            "predicted_category": category_predictions,
        }
    )
    ARTIFACT_DIR.mkdir(exist_ok=True)
    predictions_path = ARTIFACT_DIR / f"monitoring_last_{days}_days_predictions.csv"
    monitoring_predictions.to_csv(predictions_path, index=False)

    mlflow.set_experiment(EXPERIMENT_NAME)
    with mlflow.start_run(run_name=f"monitoring_last_{days}_days"):
        mlflow.log_param("city", CITY_NAME)
        mlflow.log_param("station_id", ISTANBUL_STATION_ID)
        mlflow.log_param("monitoring_type", "simulated_recent_window")
        mlflow.log_param(
            "monitoring_start_date",
            pd.to_datetime(monitoring_df["time"].iloc[0]).date().isoformat(),
        )
        mlflow.log_param(
            "monitoring_end_date",
            pd.to_datetime(monitoring_df["time"].iloc[-1]).date().isoformat(),
        )
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(predictions_path))

    return metrics
