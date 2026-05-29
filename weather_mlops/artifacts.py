"""Small helpers for plots and reports."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix


def save_feature_importance_plot(
    feature_columns: list[str], importances: np.ndarray, output_path: Path, title: str
) -> Path:
    """Save the top feature importances as a bar chart."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    importance_df = (
        pd.DataFrame({"feature": feature_columns, "importance": importances})
        .sort_values("importance", ascending=False)
        .head(15)
        .sort_values("importance")
    )

    plt.figure(figsize=(9, 6))
    plt.barh(importance_df["feature"], importance_df["importance"], color="#2f6f8f")
    plt.title(title)
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    return output_path


def save_category_distribution_plot(
    df: pd.DataFrame, output_path: Path
) -> Path:
    """Save a bar chart for the target category balance."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    counts = df["target_category"].value_counts().sort_values(ascending=False)

    plt.figure(figsize=(8, 5))
    bars = plt.bar(counts.index, counts.values, color="#496f5d")
    plt.title("Weather Category Distribution")
    plt.xlabel("Category")
    plt.ylabel("Number of days")

    for bar in bars:
        height = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            height,
            f"{int(height)}",
            ha="center",
            va="bottom",
        )

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    return output_path


def save_confusion_matrix_plot(
    y_true: pd.Series, y_pred: np.ndarray, labels: list[str], output_path: Path
) -> Path:
    """Save the category confusion matrix."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    matrix = confusion_matrix(y_true, y_pred, labels=labels)

    plt.figure(figsize=(7, 6))
    plt.imshow(matrix, interpolation="nearest", cmap="Blues")
    plt.title("Weather Category Confusion Matrix")
    plt.colorbar()
    tick_positions = np.arange(len(labels))
    plt.xticks(tick_positions, labels, rotation=45, ha="right")
    plt.yticks(tick_positions, labels)
    plt.xlabel("Predicted category")
    plt.ylabel("Actual category")

    threshold = matrix.max() / 2 if matrix.size else 0
    for row_index in range(matrix.shape[0]):
        for column_index in range(matrix.shape[1]):
            value = matrix[row_index, column_index]
            color = "white" if value > threshold else "black"
            plt.text(
                column_index, row_index, value, ha="center", va="center", color=color
            )

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    return output_path


def save_temperature_prediction_line_plot(
    y_test: pd.DataFrame, predictions: np.ndarray, output_path: Path
) -> Path:
    """Save actual vs predicted temperature lines."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plot_size = min(120, len(y_test))
    actual = y_test.tail(plot_size).reset_index(drop=True)
    predicted = predictions[-plot_size:]
    x_axis = np.arange(plot_size)

    plt.figure(figsize=(12, 7))

    plt.subplot(2, 1, 1)
    plt.plot(x_axis, actual["target_tmin"], label="Actual tmin", linewidth=2)
    plt.plot(x_axis, predicted[:, 0], label="Predicted tmin", linewidth=2)
    plt.title("Minimum Temperature: Actual vs Predicted")
    plt.ylabel("Temperature (C)")
    plt.legend()

    plt.subplot(2, 1, 2)
    plt.plot(x_axis, actual["target_tmax"], label="Actual tmax", linewidth=2)
    plt.plot(x_axis, predicted[:, 1], label="Predicted tmax", linewidth=2)
    plt.title("Maximum Temperature: Actual vs Predicted")
    plt.xlabel("Last test-set days")
    plt.ylabel("Temperature (C)")
    plt.legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    return output_path


def build_category_artifacts(
    y_true: pd.Series,
    y_pred: np.ndarray,
    labels: list[str],
    feature_columns: list[str],
    importances: np.ndarray,
    artifact_prefix: str,
    title: str,
    artifact_dir: Path,
) -> list[Path]:
    """Create the main category model artifacts."""
    report = classification_report(y_true, y_pred, labels=labels, zero_division=0)
    report_path = artifact_dir / f"{artifact_prefix}_classification_report.txt"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")

    return [
        save_confusion_matrix_plot(
            y_true=y_true,
            y_pred=y_pred,
            labels=labels,
            output_path=artifact_dir / f"{artifact_prefix}_confusion_matrix.png",
        ),
        save_feature_importance_plot(
            feature_columns=feature_columns,
            importances=importances,
            output_path=artifact_dir / f"{artifact_prefix}_feature_importance.png",
            title=title,
        ),
        report_path,
    ]
