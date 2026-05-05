"""
Calendar feature engineering module.

Provides a function to add calendar-based features (hour, day of week, month, is_weekend) to a DataFrame.
"""

from __future__ import annotations

import pandas as pd


def create_calendar_features_step(df: pd.DataFrame, params: dict) -> pd.DataFrame:
    """
    Add calendar-based features to a DataFrame.

    Args:
        df (pd.DataFrame): Input DataFrame containing a timestamp column.
        params (dict): Parameters specifying the timestamp column and which fields to add.
            - timestamp_column (str): Name of the timestamp column (default: 'target_time_local').
            - fields (list): List of calendar fields to add (default: ["hour", "day_of_week", "month", "is_weekend"]).

    Returns:
        pd.DataFrame: DataFrame with new calendar features added as columns.
    """
    ts_col = params.get("timestamp_column", "target_time_local")
    fields = params.get("fields", ["hour", "day_of_week", "month", "is_weekend"])

    out = df.copy()
    ts = pd.to_datetime(out[ts_col])

    if "hour" in fields:
        out["hour"] = ts.dt.hour
    if "day_of_week" in fields:
        out["day_of_week"] = ts.dt.dayofweek
    if "month" in fields:
        out["month"] = ts.dt.month
    if "is_weekend" in fields:
        out["is_weekend"] = (ts.dt.dayofweek >= 5).astype(int)

    return out
