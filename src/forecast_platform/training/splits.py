"""
Time-based train/validation/test splitting utilities for forecasting datasets.

This module provides a function to split a DataFrame into train, validation, and test sets based on unique issue times, supporting rolling or expanding window evaluation.
"""

from __future__ import annotations

import pandas as pd


def train_val_test_split_by_issue_time(
    df: pd.DataFrame,
    time_col: str,
    train_days: int,
    val_days: int,
    test_days: int,
):
    """
    Split a DataFrame into train, validation, and test sets by unique issue times.

    Args:
        df (pd.DataFrame): Input DataFrame with a time column.
        time_col (str): Name of the column containing issue times.
        train_days (int): Number of days for the training set.
        val_days (int): Number of days for the validation set.
        test_days (int): Number of days for the test set.

    Returns:
        tuple: (train_df, val_df, test_df) DataFrames for each split.

    Raises:
        ValueError: If any split is empty.
    """
    work = df.copy()
    work[time_col] = pd.to_datetime(work[time_col], utc=True)

    unique_issue_times = (
        work[[time_col]].drop_duplicates().sort_values(time_col).reset_index(drop=True)
    )

    end_time = unique_issue_times[time_col].max()
    test_start = end_time - pd.Timedelta(days=test_days) + pd.Timedelta(days=1)
    val_end = test_start
    val_start = val_end - pd.Timedelta(days=val_days)
    train_end = val_start
    train_start = train_end - pd.Timedelta(days=train_days)

    train_times = unique_issue_times[
        (unique_issue_times[time_col] >= train_start)
        & (unique_issue_times[time_col] < train_end)
    ][time_col]

    val_times = unique_issue_times[
        (unique_issue_times[time_col] >= val_start)
        & (unique_issue_times[time_col] < val_end)
    ][time_col]

    test_times = unique_issue_times[unique_issue_times[time_col] >= test_start][
        time_col
    ]

    train_df = work[work[time_col].isin(train_times)].copy()
    val_df = work[work[time_col].isin(val_times)].copy()
    test_df = work[work[time_col].isin(test_times)].copy()

    if train_df.empty or val_df.empty or test_df.empty:
        raise ValueError("Train/validation/test split produced an empty partition.")

    return train_df, val_df, test_df
