"""Random Forest model for daily temperature range."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from weather_mlops.artifacts import (
    save_feature_importance_plot,
    save_temperature_prediction_line_plot,
)
from weather_mlops.config import ARTIFACT_DIR


def train_temperature_model(
    df: pd.DataFrame, feature_columns: list[str]
) -> tuple[Pipeline, dict[str, float], list[Path]]:
    """Train the selected temperature regression model."""
    x = df[feature_columns]
    y = df[["target_tmin", "target_tmax"]]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, shuffle=False
    )

    model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "regressor",
                MultiOutputRegressor(
                    RandomForestRegressor(
                        n_estimators=250,
                        max_depth=12,
                        min_samples_split=4,
                        random_state=42,
                        n_jobs=-1,
                    )
                ),
            ),
        ]
    )
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)

    metrics = {
        "mae_tmin": float(
            mean_absolute_error(y_test["target_tmin"], predictions[:, 0])
        ),
        "mae_tmax": float(
            mean_absolute_error(y_test["target_tmax"], predictions[:, 1])
        ),
        "rmse_temperature": float(np.sqrt(mean_squared_error(y_test, predictions))),
        "r2_temperature": float(r2_score(y_test, predictions)),
    }

    regressor = model.named_steps["regressor"]
    importances = np.mean(
        [estimator.feature_importances_ for estimator in regressor.estimators_], axis=0
    )
    artifacts = [
        save_feature_importance_plot(
            feature_columns=feature_columns,
            importances=importances,
            output_path=ARTIFACT_DIR / "temperature_feature_importance.png",
            title="Temperature Model Feature Importance",
        ),
        save_temperature_prediction_line_plot(
            y_test=y_test,
            predictions=predictions,
            output_path=ARTIFACT_DIR / "temperature_actual_vs_predicted_lines.png",
        ),
    ]
    return model, metrics, artifacts
