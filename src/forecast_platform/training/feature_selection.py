"""
Feature selection utilities for model-based and SHAP-based ranking in energy forecasting.

This module provides a function to select the top N features from a fitted model using either tree-based feature importances or SHAP values.
"""

from __future__ import annotations

import pandas as pd


def select_top_features(
    fitted_model,
    X_train: pd.DataFrame,
    method: str,
    top_n_features: int,
) -> list[str]:
    """
    Select the top N features from a fitted model using tree importances or SHAP values.

    Args:
        fitted_model: Trained model object (must support feature_importances_ or be SHAP-compatible).
        X_train (pd.DataFrame): Training data used for feature ranking.
        method (str): Feature selection method ('tree_importance' or 'shap').
        top_n_features (int): Number of top features to select.

    Returns:
        list[str]: List of selected feature names, ranked by importance.

    Raises:
        ValueError: If the method is unsupported or the model lacks required attributes.
        ImportError: If SHAP is required but not installed.
    """
    if method == "tree_importance":
        if not hasattr(fitted_model, "feature_importances_"):
            raise ValueError("Model does not expose feature_importances_.")
        importances = pd.Series(
            fitted_model.feature_importances_, index=X_train.columns
        )

    elif method == "shap":
        try:
            import shap
        except ImportError as e:
            raise ImportError("shap is required for method='shap'") from e

        explainer = shap.TreeExplainer(fitted_model)
        shap_values = explainer.shap_values(X_train)
        if isinstance(shap_values, list):
            shap_values = shap_values[0]
        importances = pd.Series(abs(shap_values).mean(axis=0), index=X_train.columns)

    else:
        raise ValueError(f"Unsupported feature selection method: {method}")

    selected = (
        importances.sort_values(ascending=False).head(top_n_features).index.tolist()
    )
    return selected
