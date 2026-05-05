"""
Issue history join feature engineering module.

Provides a pipeline step to add lag/rolling features from historical issue tables to supervised/inference tables.
"""

from __future__ import annotations

from forecast_platform.features.issue_history_features import (
    build_issue_history_features,
)


def add_issue_history_features_step(df, params: dict):
    """
    Pipeline step to add issue-level lag/rolling features to a supervised/inference table.

    Args:
        df (pd.DataFrame): Input DataFrame for supervised/inference.
        params (dict): Parameters for feature engineering, including:
            - issue_history_df (pd.DataFrame): Historical issue table.
            - source_column (str): Name of the column to compute features from (default: 'Price').
            - lags (list): List of lag values to compute.
            - rolling_windows (list): Window sizes for rolling statistics.
            - rolling_stats (list): Which statistics to compute (default: ["mean", "std"]).

    Returns:
        pd.DataFrame: DataFrame with issue history features joined.
    """
    issue_history_df = params["issue_history_df"]
    source_column = params.get("source_column", "Price")
    lags = params.get("lags", [])
    rolling_windows = params.get("rolling_windows", [])
    rolling_stats = params.get("rolling_stats", ["mean", "std"])

    return build_issue_history_features(
        issue_history_df=issue_history_df,
        current_df=df,
        lags=lags,
        rolling_windows=rolling_windows,
        rolling_stats=rolling_stats,
        source_column=source_column,
    )
