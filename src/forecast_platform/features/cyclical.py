"""
Cyclical feature engineering module.

Provides a function to add cyclical (sin/cos) encodings for calendar-style integer columns to a DataFrame.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def create_cyclical_features_step(df: pd.DataFrame, params: dict) -> pd.DataFrame:
    """
    Add cyclical (sin/cos) encodings for specified calendar-style integer columns.

    Args:
        df (pd.DataFrame): Input DataFrame containing the columns to encode.
        params (dict): Parameters specifying which columns to encode.
            - columns (list): List of column names to encode (e.g., ["hour", "day_of_week"]).

    Returns:
        pd.DataFrame: DataFrame with new cyclical features (sin/cos) added as columns.

    Raises:
        ValueError: If a specified column is not found or is unsupported for cyclical encoding.
    """
    columns = params.get("columns", [])
    out = df.copy()

    for col in columns:
        if col not in out.columns:
            raise ValueError(f"Column '{col}' not found for cyclical encoding.")

        if col == "hour":
            period = 24
        elif col == "day_of_week":
            period = 7
        elif col == "month":
            period = 12
        elif col == "day_of_month":
            period = 31
        elif col == "day_of_year":
            period = 366
        elif col == "week_of_year":
            period = 53
        else:
            raise ValueError(
                f"Unsupported cyclical column '{col}'. "
                "Add an explicit period mapping if needed."
            )

        out[f"{col}_sin"] = np.sin(2 * np.pi * out[col] / period)
        out[f"{col}_cos"] = np.cos(2 * np.pi * out[col] / period)

    return out
