"""XGBoost model for weather categories."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBClassifier

from weather_mlops.artifacts import build_category_artifacts
from weather_mlops.config import ARTIFACT_DIR


def train_category_model(
    df: pd.DataFrame, feature_columns: list[str]
) -> tuple[Pipeline, LabelEncoder, dict[str, float], list[Path]]:
    """Train the tuned XGBoost category model."""
    x = df[feature_columns]
    encoder = LabelEncoder()
    y = encoder.fit_transform(df["target_category"])
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, shuffle=False
    )

    class_counts = np.bincount(y_train)
    sample_weights = np.array(
        [len(y_train) / (len(class_counts) * class_counts[label]) for label in y_train]
    )

    model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                XGBClassifier(
                    n_estimators=250,
                    max_depth=4,
                    learning_rate=0.05,
                    subsample=0.85,
                    colsample_bytree=0.85,
                    objective="multi:softprob",
                    eval_metric="mlogloss",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    model.fit(x_train, y_train, classifier__sample_weight=sample_weights)
    encoded_predictions = model.predict(x_test)

    y_test_labels = pd.Series(encoder.inverse_transform(y_test))
    prediction_labels = encoder.inverse_transform(encoded_predictions)
    labels = list(encoder.classes_)
    metrics = {
        "accuracy": float(accuracy_score(y_test_labels, prediction_labels)),
        "f1_macro": float(
            f1_score(y_test_labels, prediction_labels, average="macro")
        ),
    }

    classifier = model.named_steps["classifier"]
    artifacts = build_category_artifacts(
        y_true=y_test_labels,
        y_pred=prediction_labels,
        labels=labels,
        feature_columns=feature_columns,
        importances=classifier.feature_importances_,
        artifact_prefix="category_xgboost",
        title="XGBoost Category Feature Importance",
        artifact_dir=ARTIFACT_DIR,
    )
    return model, encoder, metrics, artifacts
