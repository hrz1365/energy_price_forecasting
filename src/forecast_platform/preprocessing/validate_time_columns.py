"""
Module for validating timezone-aware timestamp columns in forecasting data pipelines.

This module provides a step function to ensure that required time columns exist, are timezone-aware, and optionally checks for expected issue hours in local time. Used to enforce data integrity before modeling or further processing.
"""

from __future__ import annotations

import pandas as pd


def validate_time_columns_step(df: pd.DataFrame, params: dict) -> pd.DataFrame:
    """
    Validate that required time columns exist and are timezone-aware datetimes.

    Args:
        df (pd.DataFrame): Input DataFrame to validate.
        params (dict): Dictionary of parameters. Supported keys:
            - 'required_columns' (list): List of required time columns (default: ["forecast_time_utc", "forecast_time_local", "target_time_utc", "target_time_local"]).
            - 'check_issue_hour' (bool): Whether to check that forecast_time_local has the expected issue hour (default: False).
            - 'expected_issue_hour_local' (int): The expected hour for forecast_time_local (default: 9).

    Returns:
        pd.DataFrame: Copy of the input DataFrame if all checks pass.

    Raises:
        ValueError: If required columns are missing, not datetime-like, timezone-naive, or if issue hour check fails.
    """
    required_columns = params.get(
        "required_columns",
        [
            "forecast_time_utc",
            "forecast_time_local",
            "target_time_utc",
            "target_time_local",
        ],
    )
    check_issue_hour = params.get("check_issue_hour", False)
    expected_issue_hour_local = params.get("expected_issue_hour_local", 9)

    missing = [c for c in required_columns if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required time columns: {missing}")

    for col in required_columns:
        if not pd.api.types.is_datetime64_any_dtype(df[col]):
            raise ValueError(f"Column '{col}' is not datetime-like.")
        if getattr(df[col].dt, "tz", None) is None:
            raise ValueError(
                f"Column '{col}' is timezone-naive; expected timezone-aware timestamps."
            )

    if check_issue_hour:
        bad_rows = df[df["forecast_time_local"].dt.hour != expected_issue_hour_local]
        if not bad_rows.empty:
            raise ValueError(
                f"Found {len(bad_rows)} rows where forecast_time_local hour != "
                f"{expected_issue_hour_local}."
            )

    return df.copy()
