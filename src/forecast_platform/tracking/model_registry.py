"""
Model registry utilities for MLflow-based tracking and artifact management.

This module provides functions to log training artifacts, register and load models, and manage model versions using MLflow's model registry. It supports both artifact logging and model versioning for reproducible machine learning workflows.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient


def log_training_artifacts(
    selected_features: list[str],
    best_params: dict,
    test_metrics: dict,
    artifact_dir: str = "artifacts",
):
    """
    Log selected features, best parameters, and test metrics as artifacts to MLflow.

    Args:
        selected_features (list[str]): List of selected feature names.
        best_params (dict): Dictionary of best hyperparameters.
        test_metrics (dict): Dictionary of test set metrics.
        artifact_dir (str): Directory to store artifacts locally before logging (default: 'artifacts').
    """
    Path(artifact_dir).mkdir(parents=True, exist_ok=True)

    feat_path = Path(artifact_dir) / "selected_features.json"
    feat_path.write_text(json.dumps(selected_features, indent=2), encoding="utf-8")
    mlflow.log_artifact(str(feat_path))

    params_path = Path(artifact_dir) / "best_params.json"
    params_path.write_text(json.dumps(best_params, indent=2), encoding="utf-8")
    mlflow.log_artifact(str(params_path))

    metrics_path = Path(artifact_dir) / "test_metrics.json"
    metrics_path.write_text(json.dumps(test_metrics, indent=2), encoding="utf-8")
    mlflow.log_artifact(str(metrics_path))


def _registered_model_exists(client: MlflowClient, model_registry_name: str) -> bool:
    """
    Check if a registered model exists in the MLflow model registry.

    Args:
        client (MlflowClient): MLflow client instance.
        model_registry_name (str): Name of the model in the registry.

    Returns:
        bool: True if the model exists, False otherwise.
    """
    try:
        client.get_registered_model(model_registry_name)
        return True
    except Exception:
        return False


def register_sklearn_model(
    sklearn_model,
    model_registry_name: str,
):
    """
    Log a scikit-learn model as an MLflow artifact and register it in the model registry.

    Args:
        sklearn_model: Trained scikit-learn model object.
        model_registry_name (str): Name to register the model under in MLflow.

    Returns:
        ModelInfo: MLflow model info object for the logged model.

    Raises:
        ValueError: If no active MLflow run is found.
    """
    run = mlflow.active_run()
    if run is None:
        raise ValueError("No active MLflow run found while registering model.")

    model_info = mlflow.sklearn.log_model(
        sk_model=sklearn_model,
        artifact_path="model",
    )

    client = MlflowClient()
    if not _registered_model_exists(client, model_registry_name):
        client.create_registered_model(model_registry_name)

    mv = client.create_model_version(
        name=model_registry_name,
        source=model_info.model_uri,
        run_id=run.info.run_id,
    )

    # Optional small wait for local registry consistency
    for _ in range(10):
        latest = client.get_model_version(name=model_registry_name, version=mv.version)
        if latest.status == "READY":
            break
        time.sleep(0.5)

    return model_info


def load_registered_model(model_registry_name: str, stage: str | None = None):
    """
    Load a registered model from the MLflow model registry by name and (optionally) stage.

    Args:
        model_registry_name (str): Name of the registered model.
        stage (str or None): Model stage to load (e.g., 'Production', 'Staging'). If None, loads the latest version.

    Returns:
        Loaded model object (pyfunc).

    Raises:
        ValueError: If no registered model versions are found.
    """
    client = MlflowClient()

    if stage:
        latest_stage_versions = client.get_latest_versions(
            model_registry_name, stages=[stage]
        )
        if latest_stage_versions:
            model_uri = f"models:/{model_registry_name}/{stage}"
            return mlflow.pyfunc.load_model(model_uri)

        print(
            f"Warning: no model versions found for '{model_registry_name}' in stage '{stage}'. "
            "Falling back to latest registered version."
        )

    versions = client.search_model_versions(f"name='{model_registry_name}'")
    if not versions:
        raise ValueError(
            f"No registered model versions found for '{model_registry_name}'."
        )

    latest_version = max(versions, key=lambda v: int(v.version))
    model_uri = f"models:/{model_registry_name}/{latest_version.version}"
    return mlflow.pyfunc.load_model(model_uri)


def load_selected_features_from_run(run_id: str) -> list[str]:
    """
    Load the list of selected features from a given MLflow run's artifacts.

    Args:
        run_id (str): MLflow run ID.

    Returns:
        list[str]: List of selected feature names.
    """
    client = MlflowClient()
    local_path = client.download_artifacts(run_id, "selected_features.json")
    return json.loads(Path(local_path).read_text(encoding="utf-8"))


def get_model_run_id(model_registry_name: str, stage: str | None = None) -> str:
    """
    Get the run ID for the latest model version in the registry, optionally filtered by stage.

    Args:
        model_registry_name (str): Name of the registered model.
        stage (str or None): Model stage to filter by (e.g., 'Production', 'Staging').

    Returns:
        str: Run ID of the latest model version.

    Raises:
        ValueError: If no registered model versions are found.
    """
    client = MlflowClient()

    if stage:
        latest_stage_versions = client.get_latest_versions(
            model_registry_name, stages=[stage]
        )
        if latest_stage_versions:
            return latest_stage_versions[0].run_id

        print(
            f"Warning: no model versions found for '{model_registry_name}' in stage '{stage}'. "
            "Falling back to latest registered version."
        )

    versions = client.search_model_versions(f"name='{model_registry_name}'")
    if not versions:
        raise ValueError(
            f"No registered model versions found for '{model_registry_name}'."
        )

    latest_version = max(versions, key=lambda v: int(v.version))
    return latest_version.run_id


def get_latest_model_version_run_id(
    model_registry_name: str, stage: str | None = None
) -> str:
    """
    Alias for get_model_run_id; returns the run ID for the latest model version in the registry.

    Args:
        model_registry_name (str): Name of the registered model.
        stage (str or None): Model stage to filter by.

    Returns:
        str: Run ID of the latest model version.
    """
    return get_model_run_id(model_registry_name, stage)
