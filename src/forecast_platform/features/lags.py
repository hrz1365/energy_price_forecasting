"""
Lag feature engineering module.

Provides a function to add lagged versions of a specified column to a DataFrame.
"""

from __future__ import annotations

import pandas as pd


def create_lags_step(df: pd.DataFrame, params: dict) -> pd.DataFrame:
    """
    Add lagged versions of a specified column to a DataFrame.

    Args:
        df (pd.DataFrame): Input DataFrame containing the source column.
        params (dict): Parameters for lag feature engineering, including:
            - source_column (str): Name of the column to create lags for.
            - lags (list): List of lag values to compute.
            - sort_column (str, optional): Column to sort by before shifting (default: 'forecast_time_utc').

    Returns:
        pd.DataFrame: DataFrame with new lagged columns added.
    """
    source_column = params["source_column"]
    lags = params["lags"]
    sort_column = params.get("sort_column", "forecast_time_utc")

    out = df.sort_values(sort_column).copy()

    for lag in lags:
        out[f"{source_column}_lag_{lag}"] = out[source_column].shift(lag)

    return out
