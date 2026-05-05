from __future__ import annotations

import json
from pathlib import Path

import mlflow


def setup_mlflow(
    experiment_name: str, tracking_uri: str = "sqlite:///mlflow.db"
) -> None:
    """
    Set up the MLflow tracking URI and experiment.

    Args:
        experiment_name (str): Name of the MLflow experiment to use or create.
        tracking_uri (str, optional): URI for the MLflow tracking server. Defaults to a local SQLite database.
    """
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)


def log_config_artifact(config_dict: dict, artifact_dir: str = "artifacts") -> None:
    """
    Save a configuration dictionary as a JSON file and log it as an MLflow artifact.

    Args:
        config_dict (dict): Configuration dictionary to save and log.
        artifact_dir (str, optional): Directory to save the artifact. Defaults to "artifacts".
    """
    Path(artifact_dir).mkdir(parents=True, exist_ok=True)
    config_path = Path(artifact_dir) / "config_logged.json"
    config_path.write_text(json.dumps(config_dict, indent=2), encoding="utf-8")
    mlflow.log_artifact(str(config_path))


def log_json_artifact(
    payload: dict | list, filename: str, artifact_dir: str = "artifacts"
) -> None:
    """
    Save a dictionary or list as a JSON file and log it as an MLflow artifact.

    Args:
        payload (dict | list): Data to save and log.
        filename (str): Name of the JSON file to create.
        artifact_dir (str, optional): Directory to save the artifact. Defaults to "artifacts".
    """
    Path(artifact_dir).mkdir(parents=True, exist_ok=True)
    path = Path(artifact_dir) / filename
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    mlflow.log_artifact(str(path))


def save_local_json(payload: dict | list, output_path: str) -> None:
    """
    Save a dictionary or list as a JSON file to a specified local path.

    Args:
        payload (dict | list): Data to save.
        output_path (str): Path to the output JSON file.
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
