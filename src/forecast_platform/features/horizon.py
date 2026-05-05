"""
Horizon feature validation module.

Provides a pipeline step to validate and filter the 'horizon_hour' column in supervised/inference tables.
"""

from __future__ import annotations

import pandas as pd


def add_horizon_feature_step(df: pd.DataFrame, params: dict) -> pd.DataFrame:
    """
    Validate and filter the 'horizon_hour' column in a supervised/inference table.

    Args:
        df (pd.DataFrame): Input DataFrame expected to contain 'horizon_hour'.
        params (dict): Parameters for validation, including:
            - min_horizon (int): Minimum allowed value for horizon_hour (default: 1).
            - max_horizon (int): Maximum allowed value for horizon_hour (default: 24).

    Raises:
        ValueError: If 'horizon_hour' is missing or contains values outside the allowed range.

    Returns:
        pd.DataFrame: DataFrame with validated 'horizon_hour' column.
    """
    out = df.copy()

    if "horizon_hour" not in out.columns:
        raise ValueError("Expected 'horizon_hour' column to exist before this step.")

    min_h = params.get("min_horizon", 1)
    max_h = params.get("max_horizon", 24)

    bad = out[(out["horizon_hour"] < min_h) | (out["horizon_hour"] > max_h)]
    if not bad.empty:
        raise ValueError(
            f"Found horizon_hour values outside expected range [{min_h}, {max_h}]."
        )

    return out
