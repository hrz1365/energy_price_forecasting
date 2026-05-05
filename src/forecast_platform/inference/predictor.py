"""
Inference predictor module.

Provides a function to generate predictions from a registered model using selected features from the model registry.
"""

from __future__ import annotations

import pandas as pd

from forecast_platform.tracking.model_registry import (
    load_registered_model,
    load_selected_features_from_run,
    get_model_run_id,
)


def predict_from_registry(
    model_registry_name: str,
    stage: str | None,
    feature_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Generate predictions from a registered model using selected features from the model registry.

    Args:
        model_registry_name (str): Name of the model registry.
        stage (str | None): Model stage (e.g., 'Production', 'Staging'), or None for latest.
        feature_df (pd.DataFrame): DataFrame containing features for inference.

    Returns:
        pd.DataFrame: DataFrame with predictions added as a 'prediction' column.

    Raises:
        ValueError: If required features are missing from the input DataFrame.
    """
    run_id = get_model_run_id(model_registry_name, stage)
    selected_features = load_selected_features_from_run(run_id)

    missing = [c for c in selected_features if c not in feature_df.columns]
    if missing:
        raise ValueError(f"Missing required inference features: {missing}")

    null_cols = [c for c in selected_features if feature_df[c].isna().any()]
    if null_cols:
        print(
            "Warning: inference feature set contains NaNs in selected features. "
            f"Allowing model to handle missing values. Columns: {null_cols}"
        )

    model = load_registered_model(model_registry_name, stage)
    preds = model.predict(feature_df[selected_features])

    out = feature_df.copy()
    out["prediction"] = preds
    return out
