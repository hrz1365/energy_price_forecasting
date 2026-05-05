"""
Metrics module for evaluating forecast model performance.

Provides functions to compute common regression metrics such as RMSE, MAE, MAPE, and others.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def mae(y_true, y_pred) -> float:
    """
    Compute Mean Absolute Error (MAE) between true and predicted values.

    Args:
        y_true (array-like): Ground truth (correct) target values.
        y_pred (array-like): Estimated target values.

    Returns:
        float: MAE value.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true, y_pred) -> float:
    """
    Compute Root Mean Squared Error (RMSE) between true and predicted values.

    Args:
        y_true (array-like): Ground truth (correct) target values.
        y_pred (array-like): Estimated target values.

    Returns:
        float: RMSE value.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mape(y_true, y_pred, eps: float = 1e-6) -> float:
    """
    Compute Mean Absolute Percentage Error (MAPE) between true and predicted values.

    Args:
        y_true (array-like): Ground truth (correct) target values.
        y_pred (array-like): Estimated target values.
        eps (float, optional): Small value to avoid division by zero. Defaults to 1e-6.

    Returns:
        float: MAPE value (percentage).
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    denom = np.maximum(np.abs(y_true), eps)
    return float(np.mean(np.abs((y_true - y_pred) / denom)) * 100.0)


def compute_metrics(y_true, y_pred) -> dict:
    """
    Compute a dictionary of regression metrics between true and predicted values.

    Args:
        y_true (array-like): Ground truth (correct) target values.
        y_pred (array-like): Estimated target values.

    Returns:
        dict: Dictionary containing metric names and their computed values.
    """
    return {
        "mae": mae(y_true, y_pred),
        "rmse": rmse(y_true, y_pred),
        "mape": mape(y_true, y_pred),
    }


def compute_metrics_by_horizon(
    df: pd.DataFrame,
    target_col: str = "target",
    prediction_col: str = "prediction",
    horizon_col: str = "horizon_hour",
) -> pd.DataFrame:
    """
    Compute regression metrics (MAE, RMSE, MAPE) grouped by forecast horizon.

    Args:
        df (pd.DataFrame): DataFrame containing target and prediction columns.
        target_col (str, optional): Name of the target column. Defaults to "target".
        prediction_col (str, optional): Name of the prediction column. Defaults to "prediction".
        horizon_col (str, optional): Name of the horizon column. Defaults to "horizon_hour".

    Returns:
        pd.DataFrame: DataFrame with metrics computed for each horizon.
    """
    rows = []
    for h, grp in df.groupby(horizon_col):
        rows.append(
            {
                horizon_col: int(h),
                "mae": mae(grp[target_col], grp[prediction_col]),
                "rmse": rmse(grp[target_col], grp[prediction_col]),
                "mape": mape(grp[target_col], grp[prediction_col]),
            }
        )
    return pd.DataFrame(rows).sort_values(horizon_col).reset_index(drop=True)
