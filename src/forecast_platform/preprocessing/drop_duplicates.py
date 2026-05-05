"""
Module for controlled duplicate row removal in data preprocessing pipelines.

This module provides a step function for dropping duplicate rows from pandas DataFrames, with configurable subset and keep options. It is typically used in energy forecasting pipelines to ensure data integrity before modeling.
"""

from __future__ import annotations

import pandas as pd


def drop_duplicates_step(df: pd.DataFrame, params: dict) -> pd.DataFrame:
    """
    Drop duplicate rows from a DataFrame in a controlled and configurable way.

    Args:
        df (pd.DataFrame): Input DataFrame to deduplicate.
        params (dict): Dictionary of parameters. Supported keys:
            - 'subset' (list or None): Columns to consider for identifying duplicates. If None, use all columns.
            - 'keep' (str): Which duplicate to keep; 'first' (default), 'last', or False (drop all duplicates).

    Returns:
        pd.DataFrame: Deduplicated DataFrame with index reset.
    """
    subset = params.get("subset")
    keep = params.get("keep", "first")

    out = df.drop_duplicates(subset=subset, keep=keep).copy()
    return out.reset_index(drop=True)
