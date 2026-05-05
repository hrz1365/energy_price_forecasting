"""
Module for filtering rows with complete target and feature columns in data preprocessing.

This module provides a step function to retain only those rows in a DataFrame that have all required columns present and non-null. It is used in forecasting pipelines to ensure only fully specified samples are used for training or inference.
"""

from __future__ import annotations

import pandas as pd


def filter_complete_targets_step(df: pd.DataFrame, params: dict) -> pd.DataFrame:
    """
    Filter DataFrame rows to keep only those with all required columns present and non-null.

    Args:
        df (pd.DataFrame): Input DataFrame to filter.
        params (dict): Dictionary of parameters. Supported keys:
            - 'required_columns' (list): List of columns that must be present and non-null. Defaults to ["forecast_time_utc", "target_time_utc", "horizon_hour", "target"].

    Returns:
        pd.DataFrame: Filtered DataFrame with only complete rows and index reset.

    Notes:
        - In training, 'target' should be included in required_columns.
        - In inference, omit 'target' from required_columns.
    """
    required_columns = params.get(
        "required_columns",
        ["forecast_time_utc", "target_time_utc", "horizon_hour", "target"],
    )

    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(
            f"filter_complete_targets_step missing required columns in dataframe: {missing_columns}"
        )

    out = df.dropna(subset=required_columns).copy()
    return out.reset_index(drop=True)
