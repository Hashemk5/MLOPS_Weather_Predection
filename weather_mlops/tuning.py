"""Hyperparameter tuning experiments for the XGBoost category model."""

from __future__ import annotations

from itertools import product
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBClassifier

from weather_mlops.config import (
    ARTIFACT_DIR,
    CITY_NAME,
    EXPERIMENT_NAME,
    ISTANBUL_STATION_ID,
)
from weather_mlops.data import add_features, fetch_weather_data, get_feature_columns


def get_sample_weights(y_train: np.ndarray) -> np.ndarray:
    """Create balanced sample weights for imbalanced weather categories."""
    class_counts = np.bincount(y_train)
    return np.array(
        [len(y_train) / (len(class_counts) * class_counts[label]) for label in y_train]
    )


def build_xgboost_pipeline(params: dict[str, float | int]) -> Pipeline:
    """Build an XGBoost category model with a supplied hyperparameter set."""
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                XGBClassifier(
                    n_estimators=int(params["n_estimators"]),
                    max_depth=int(params["max_depth"]),
                    learning_rate=float(params["learning_rate"]),
                    subsample=float(params["subsample"]),
                    colsample_bytree=float(params["colsample_bytree"]),
                    objective="multi:softprob",
                    eval_metric="mlogloss",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def tune_xgboost_category_model() -> pd.DataFrame:
    """Run a small tracked hyperparameter search for the category model."""
    raw_df = fetch_weather_data()
    processed_df = add_features(raw_df, require_targets=True)
    feature_columns = get_feature_columns(processed_df)

    x = processed_df[feature_columns]
    encoder = LabelEncoder()
    y = encoder.fit_transform(processed_df["target_category"])
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, shuffle=False
    )
    sample_weights = get_sample_weights(y_train)

    search_space = {
        "n_estimators": [250, 350],
        "max_depth": [2, 3, 4],
        "learning_rate": [0.03, 0.05],
        "subsample": [0.85],
        "colsample_bytree": [0.85],
    }

    combinations = [
        dict(zip(search_space.keys(), values))
        for values in product(*search_space.values())
    ]

    mlflow.set_experiment(EXPERIMENT_NAME)
    results = []

    for trial_number, params in enumerate(combinations, start=1):
        model = build_xgboost_pipeline(params)
        model.fit(x_train, y_train, classifier__sample_weight=sample_weights)

        encoded_predictions = model.predict(x_test)
        y_test_labels = encoder.inverse_transform(y_test)
        prediction_labels = encoder.inverse_transform(encoded_predictions)

        metrics = {
            "accuracy": float(accuracy_score(y_test_labels, prediction_labels)),
            "f1_macro": float(
                f1_score(y_test_labels, prediction_labels, average="macro")
            ),
        }
        result_row = {"trial": trial_number, **params, **metrics}
        results.append(result_row)

        with mlflow.start_run(run_name=f"tuning_xgboost_category_trial_{trial_number}"):
            mlflow.log_param("city", CITY_NAME)
            mlflow.log_param("station_id", ISTANBUL_STATION_ID)
            mlflow.log_param("model_type", "XGBClassifier")
            mlflow.log_param("tuning_method", "grid_search")
            mlflow.log_params(params)
            mlflow.log_metrics(metrics)

    results_df = pd.DataFrame(results).sort_values("f1_macro", ascending=False)
    ARTIFACT_DIR.mkdir(exist_ok=True)
    results_path = ARTIFACT_DIR / "xgboost_category_tuning_results.csv"
    results_df.to_csv(results_path, index=False)

    best = results_df.iloc[0].to_dict()
    best_path = ARTIFACT_DIR / "xgboost_category_best_tuning_result.txt"
    best_path.write_text(str(best), encoding="utf-8")

    with mlflow.start_run(run_name="tuning_xgboost_category_summary"):
        mlflow.log_param("city", CITY_NAME)
        mlflow.log_param("station_id", ISTANBUL_STATION_ID)
        mlflow.log_param("trial_count", len(results_df))
        mlflow.log_metric("best_accuracy", float(best["accuracy"]))
        mlflow.log_metric("best_f1_macro", float(best["f1_macro"]))
        mlflow.log_artifact(str(results_path))
        mlflow.log_artifact(str(best_path))

    return results_df


def main() -> None:
    """Run tuning from the command line."""
    results_df = tune_xgboost_category_model()
    print("XGBoost category tuning complete.")
    print("Top tuning results:")
    print(results_df.head(5).to_string(index=False))


if __name__ == "__main__":
    main()
