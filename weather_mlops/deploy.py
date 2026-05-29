"""Deployment helper for MLflow model serving."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
from mlflow.tracking import MlflowClient

from weather_mlops.config import (
    CATEGORY_MODEL_NAME,
    PROCESSED_DATA_PATH,
    TEMPERATURE_MODEL_NAME,
)
from weather_mlops.data import get_feature_columns


DEPLOYMENT_DIR = Path("deployment")
TEMPERATURE_PORT = 5001
CATEGORY_PORT = 5002
PRODUCTION_ALIAS = "production"


def get_latest_model_version(model_name: str) -> str:
    """Return the latest registered version number for a model."""
    client = MlflowClient()
    versions = client.search_model_versions(f"name = '{model_name}'")
    ready_versions = [
        version
        for version in versions
        if getattr(version, "status", "READY") == "READY"
    ]
    if not ready_versions:
        raise RuntimeError(f"No registered versions found for model: {model_name}")

    return str(max(int(version.version) for version in ready_versions))


def build_model_uri(model_name: str, use_production_alias: bool = True) -> str:
    """Build an MLflow model URI for serving."""
    if use_production_alias:
        return f"models:/{model_name}@{PRODUCTION_ALIAS}"

    version = get_latest_model_version(model_name)
    return f"models:/{model_name}/{version}"


def create_sample_request() -> Path:
    """Create serving request and category label mapping files."""
    if not PROCESSED_DATA_PATH.exists():
        raise FileNotFoundError(
            f"{PROCESSED_DATA_PATH} not found. Run python weather_prediction.py first."
        )

    df = pd.read_csv(PROCESSED_DATA_PATH)
    feature_columns = get_feature_columns(df)
    sample = df[feature_columns].tail(1)
    request = {
        "dataframe_split": {
            "columns": feature_columns,
            "data": sample.values.tolist(),
        }
    }

    DEPLOYMENT_DIR.mkdir(exist_ok=True)
    request_path = DEPLOYMENT_DIR / "sample_prediction_request.json"
    request_path.write_text(json.dumps(request, indent=2), encoding="utf-8")

    labels = sorted(df["target_category"].dropna().unique())
    label_mapping = {index: label for index, label in enumerate(labels)}
    mapping_path = DEPLOYMENT_DIR / "category_label_mapping.json"
    mapping_path.write_text(json.dumps(label_mapping, indent=2), encoding="utf-8")
    return request_path


def print_deployment_instructions() -> None:
    """Print commands for serving and testing both registered models."""
    temperature_uri = build_model_uri(TEMPERATURE_MODEL_NAME)
    category_uri = build_model_uri(CATEGORY_MODEL_NAME)
    request_path = create_sample_request()

    print("MLflow deployment commands")
    print()
    print("Temperature model:")
    print(
        f"python -m mlflow models serve -m \"{temperature_uri}\" "
        f"-p {TEMPERATURE_PORT} --no-conda"
    )
    print()
    print("Category model:")
    print(
        f"python -m mlflow models serve -m \"{category_uri}\" "
        f"-p {CATEGORY_PORT} --no-conda"
    )
    print()
    print(f"Sample request file: {request_path}")
    print(f"Category label mapping: {DEPLOYMENT_DIR / 'category_label_mapping.json'}")
    print()
    print("PowerShell test commands:")
    print(
        f"Invoke-RestMethod -Uri http://127.0.0.1:{TEMPERATURE_PORT}/invocations "
        f"-Method Post -ContentType 'application/json' "
        f"-InFile {request_path}"
    )
    print(
        f"Invoke-RestMethod -Uri http://127.0.0.1:{CATEGORY_PORT}/invocations "
        f"-Method Post -ContentType 'application/json' "
        f"-InFile {request_path}"
    )


def start_model_server(model_uri: str, port: int) -> subprocess.Popen:
    """Start one MLflow model server in a separate process."""
    command = [
        sys.executable,
        "-m",
        "mlflow",
        "models",
        "serve",
        "-m",
        model_uri,
        "-p",
        str(port),
        "--no-conda",
    ]
    return subprocess.Popen(command, cwd=Path.cwd())


def start_servers() -> None:
    """Start both selected models with MLflow model serving."""
    temperature_uri = build_model_uri(TEMPERATURE_MODEL_NAME)
    category_uri = build_model_uri(CATEGORY_MODEL_NAME)
    create_sample_request()

    start_model_server(temperature_uri, TEMPERATURE_PORT)
    start_model_server(category_uri, CATEGORY_PORT)

    print(f"Temperature model serving on http://127.0.0.1:{TEMPERATURE_PORT}")
    print(f"Category model serving on http://127.0.0.1:{CATEGORY_PORT}")
    print("Use Ctrl+C in each server terminal to shut down the services.")


def main() -> None:
    parser = argparse.ArgumentParser(description="MLflow deployment helper")
    parser.add_argument(
        "--start",
        action="store_true",
        help="Start both MLflow model servers instead of only printing commands.",
    )
    args = parser.parse_args()

    if args.start:
        start_servers()
    else:
        print_deployment_instructions()


if __name__ == "__main__":
    main()
