"""
Issue history feature engineering module.

Provides a function to build and join lag/rolling features from historical issue tables to supervised/inference tables.
"""

from __future__ import annotations

import pandas as pd


def build_issue_history_features(
    issue_history_df: pd.DataFrame,
    current_df: pd.DataFrame,
    lags: list[int],
    rolling_windows: list[int],
    rolling_stats: list[str],
    source_column: str = "Price",
    time_col: str = "forecast_time_utc",
) -> pd.DataFrame:
    """
    Build issue-level lag/rolling features from the historical issue table, then join them onto the current dataframe.

    Args:
        issue_history_df (pd.DataFrame): DataFrame with one row per forecast issue time (must include time_col and source_column).
        current_df (pd.DataFrame): Supervised or inference table (may have multiple rows per forecast_time_utc).
        lags (list[int]): List of lag values to compute for the source column.
        rolling_windows (list[int]): List of window sizes for rolling statistics.
        rolling_stats (list[str]): Which statistics to compute (e.g., ["mean", "std", "min", "max"]).
        source_column (str, optional): Name of the column to compute features from (default: "Price").
        time_col (str, optional): Name of the time column (default: "forecast_time_utc").

    Returns:
        pd.DataFrame: DataFrame with lag/rolling features joined to current_df.
    """
    hist = issue_history_df.copy()
    hist[time_col] = pd.to_datetime(hist[time_col], utc=True)

    hist = (
        hist[[time_col, source_column]]
        .drop_duplicates(subset=[time_col])
        .sort_values(time_col)
        .reset_index(drop=True)
    )

    for lag in lags:
        hist[f"{source_column}_lag_{lag}"] = hist[source_column].shift(lag)

    history = hist[source_column].shift(1)
    for window in rolling_windows:
        roll = history.rolling(window=window, min_periods=window)

        if "mean" in rolling_stats:
            hist[f"{source_column}_roll_mean_{window}"] = roll.mean()
        if "std" in rolling_stats:
            hist[f"{source_column}_roll_std_{window}"] = roll.std()
        if "min" in rolling_stats:
            hist[f"{source_column}_roll_min_{window}"] = roll.min()
        if "max" in rolling_stats:
            hist[f"{source_column}_roll_max_{window}"] = roll.max()

    feature_cols = [c for c in hist.columns if c not in [source_column]]
    out = current_df.merge(hist[feature_cols], on=time_col, how="left")

    return out
