"""MLflow logging code used by the training script."""

from __future__ import annotations

from pathlib import Path

import mlflow
import mlflow.sklearn
from sklearn.pipeline import Pipeline

from weather_mlops.config import (
    ARTIFACT_DIR,
    CITY_NAME,
    END_DATE,
    ISTANBUL_LATITUDE,
    ISTANBUL_LONGITUDE,
    ISTANBUL_STATION_ID,
    START_DATE,
)


def log_model_run(
    run_name: str,
    model: Pipeline,
    model_name: str,
    feature_columns: list[str],
    metrics: dict[str, float],
    artifact_paths: list[Path] | None = None,
    extra_artifacts: dict[str, object] | None = None,
) -> None:
    """Log one training run to MLflow."""
    with mlflow.start_run(run_name=run_name):
        mlflow.log_param("city", CITY_NAME)
        mlflow.log_param("latitude", ISTANBUL_LATITUDE)
        mlflow.log_param("longitude", ISTANBUL_LONGITUDE)
        mlflow.log_param("station_id", ISTANBUL_STATION_ID)
        mlflow.log_param("start_date", START_DATE.date().isoformat())
        mlflow.log_param("end_date", END_DATE.date().isoformat())
        mlflow.log_param("feature_count", len(feature_columns))
        mlflow.log_param("model_pipeline", type(model).__name__)
        mlflow.log_metrics(metrics)

        ARTIFACT_DIR.mkdir(exist_ok=True)
        features_path = ARTIFACT_DIR / f"{run_name}_features.txt"
        features_path.write_text("\n".join(feature_columns), encoding="utf-8")
        mlflow.log_artifact(str(features_path))

        if artifact_paths:
            for artifact_path in artifact_paths:
                mlflow.log_artifact(str(artifact_path))

        if extra_artifacts:
            for artifact_name, artifact_value in extra_artifacts.items():
                artifact_path = ARTIFACT_DIR / artifact_name
                artifact_path.write_text(str(artifact_value), encoding="utf-8")
                mlflow.log_artifact(str(artifact_path))

        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            registered_model_name=model_name,
        )
