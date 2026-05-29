"""Run the Istanbul weather forecasting MLflow pipeline.

Selected production models:
1. Temperature range: Random Forest multi-output regressor.
2. Weather category: weighted XGBoost classifier.

Run:
    python weather_prediction.py

View MLflow:
    python -m mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
"""

from __future__ import annotations

import mlflow
import pandas as pd

from weather_mlops.artifacts import save_category_distribution_plot
from weather_mlops.category_model import train_category_model
from weather_mlops.config import (
    ARTIFACT_DIR,
    CATEGORY_MODEL_NAME,
    CITY_NAME,
    EXPERIMENT_NAME,
    TEMPERATURE_MODEL_NAME,
)
from weather_mlops.data import (
    add_features,
    fetch_weather_data,
    get_feature_columns,
    save_datasets,
)
from weather_mlops.forecast import forecast_next_week
from weather_mlops.mlflow_utils import log_model_run
from weather_mlops.monitoring import monitor_last_days
from weather_mlops.temperature_model import train_temperature_model


def main() -> None:
    """Run the full training workflow."""
    mlflow.set_experiment(EXPERIMENT_NAME)

    raw_df = fetch_weather_data()
    processed_df = add_features(raw_df, require_targets=True)
    forecast_source_df = add_features(raw_df, require_targets=False)
    save_datasets(raw_df, processed_df)

    feature_columns = get_feature_columns(processed_df)
    category_distribution_plot = save_category_distribution_plot(
        processed_df,
        ARTIFACT_DIR / "category_distribution.png",
    )

    temperature_model, temperature_metrics, temperature_artifacts = (
        train_temperature_model(processed_df, feature_columns)
    )
    log_model_run(
        run_name="temperature_range_random_forest",
        model=temperature_model,
        model_name=TEMPERATURE_MODEL_NAME,
        feature_columns=feature_columns,
        metrics=temperature_metrics,
        artifact_paths=temperature_artifacts,
    )

    category_model, category_encoder, category_metrics, category_artifacts = (
        train_category_model(processed_df, feature_columns)
    )
    log_model_run(
        run_name="weather_category_xgboost",
        model=category_model,
        model_name=CATEGORY_MODEL_NAME,
        feature_columns=feature_columns,
        metrics=category_metrics,
        artifact_paths=[category_distribution_plot, *category_artifacts],
        extra_artifacts={
            "xgboost_category_labels.txt": {
                int(index): label
                for index, label in enumerate(category_encoder.classes_)
            }
        },
    )

    print("Training complete.")
    print(f"City: {CITY_NAME}")
    print(f"Rows used: {len(processed_df)}")
    print("Temperature model: Random Forest regressor")
    print(f"Temperature metrics: {temperature_metrics}")
    print("Category model: XGBoost classifier")
    print(f"Category metrics: {category_metrics}")

    monitoring_metrics = monitor_last_days(
        processed_df=processed_df,
        feature_columns=feature_columns,
        temperature_model=temperature_model,
        category_model=category_model,
        category_encoder=category_encoder,
        days=30,
    )
    print(f"Monitoring metrics for last 30 labeled days: {monitoring_metrics}")

    next_week_forecast = forecast_next_week(
        processed_df=forecast_source_df,
        feature_columns=feature_columns,
        temperature_model=temperature_model,
        category_model=category_model,
        category_encoder=category_encoder,
    )
    latest_date = pd.to_datetime(forecast_source_df["time"].iloc[-1]).date().isoformat()
    print(f"\nRecursive next-week forecast after latest Meteostat day ({latest_date}):")
    print(next_week_forecast.to_string(index=False))


if __name__ == "__main__":
    main()
