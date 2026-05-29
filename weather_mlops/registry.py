"""MLflow Model Registry lifecycle helper."""

from __future__ import annotations

from mlflow.tracking import MlflowClient

from weather_mlops.config import CATEGORY_MODEL_NAME, TEMPERATURE_MODEL_NAME


PRODUCTION_ALIAS = "production"


def get_latest_ready_version(client: MlflowClient, model_name: str) -> str:
    """Return the latest READY version for a registered model."""
    versions = client.search_model_versions(f"name = '{model_name}'")
    ready_versions = [
        version
        for version in versions
        if getattr(version, "status", "READY") == "READY"
    ]
    if not ready_versions:
        raise RuntimeError(f"No READY versions found for model: {model_name}")

    return str(max(int(version.version) for version in ready_versions))


def promote_latest_models_to_production() -> dict[str, str]:
    """Assign the production alias to the latest selected model versions."""
    client = MlflowClient()
    promoted_models = {}

    for model_name in [TEMPERATURE_MODEL_NAME, CATEGORY_MODEL_NAME]:
        latest_version = get_latest_ready_version(client, model_name)
        client.set_registered_model_alias(
            name=model_name,
            alias=PRODUCTION_ALIAS,
            version=latest_version,
        )
        promoted_models[model_name] = latest_version

    return promoted_models


def main() -> None:
    """Promote latest versions and print production URIs."""
    promoted_models = promote_latest_models_to_production()

    print("Promoted latest model versions to production alias:")
    for model_name, version in promoted_models.items():
        print(f"{model_name} version {version}")
        print(f"Production URI: models:/{model_name}@{PRODUCTION_ALIAS}")


if __name__ == "__main__":
    main()
