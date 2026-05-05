"""
Rolling feature engineering module.

Provides a function to add rolling window statistics (mean, std, min, max) for a specified column to a DataFrame.
"""

from __future__ import annotations

import pandas as pd


def create_rolling_features_step(df: pd.DataFrame, params: dict) -> pd.DataFrame:
    """
    Add rolling window statistics (mean, std, min, max) for a specified column to a DataFrame.

    Args:
        df (pd.DataFrame): Input DataFrame containing the source column.
        params (dict): Parameters for rolling feature engineering, including:
            - source_column (str): Name of the column to compute rolling stats for.
            - windows (list): List of window sizes for rolling statistics.
            - stats (list, optional): Which statistics to compute (default: ["mean", "std"]).
            - sort_column (str, optional): Column to sort by before shifting (default: 'forecast_time_utc').

    Returns:
        pd.DataFrame: DataFrame with new rolling statistic columns added.
    """
    source_column = params["source_column"]
    windows = params["windows"]
    stats = params.get("stats", ["mean", "std"])
    sort_column = params.get("sort_column", "forecast_time_utc")

    out = df.sort_values(sort_column).copy()
    history = out[source_column].shift(1)

    for window in windows:
        roll = history.rolling(window=window, min_periods=window)

        if "mean" in stats:
            out[f"{source_column}_roll_mean_{window}"] = roll.mean()
        if "std" in stats:
            out[f"{source_column}_roll_std_{window}"] = roll.std()
        if "min" in stats:
            out[f"{source_column}_roll_min_{window}"] = roll.min()
        if "max" in stats:
            out[f"{source_column}_roll_max_{window}"] = roll.max()

    return out
