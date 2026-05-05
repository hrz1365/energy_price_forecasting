"""
Module for sorting DataFrames by canonical time columns in energy forecasting pipelines.

This module provides a step function to sort data by forecast and target times, ensuring consistent ordering and handling of timezones (favoring UTC to avoid DST ambiguity).
"""

from __future__ import annotations

import pandas as pd


def sort_by_time_step(df: pd.DataFrame, params: dict) -> pd.DataFrame:
    """
    Sort a DataFrame by canonical time columns for forecasting.

    Args:
        df (pd.DataFrame): Input DataFrame to sort.
        params (dict): Dictionary of parameters. Supported keys:
            - 'timestamp_column' (str): Primary column to sort by (default: 'forecast_time_utc').
            - 'secondary_timestamp_column' (str or None): Optional secondary column to sort by (default: 'target_time_utc' if present).

    Returns:
        pd.DataFrame: Sorted DataFrame with index reset.

    Notes:
        - UTC is used as the canonical internal timeline to avoid ambiguity around DST transitions.
        - If 'target_time_utc' exists and no explicit secondary column is provided, it is used as a secondary sort key.
    """
    primary_col = params.get("timestamp_column", "forecast_time_utc")
    secondary_col = params.get("secondary_timestamp_column")

    sort_cols = [primary_col]
    if secondary_col and secondary_col in df.columns:
        sort_cols.append(secondary_col)
    elif primary_col == "forecast_time_utc" and "target_time_utc" in df.columns:
        sort_cols.append("target_time_utc")

    out = df.sort_values(sort_cols).reset_index(drop=True)
    return out
