"""
Model training and evaluation utilities for energy forecasting.

This module provides functions to build model wrappers, fit models, generate predictions, and compute evaluation metrics for a variety of forecasting model types (LightGBM, XGBoost, and baselines).
"""

from __future__ import annotations

import pandas as pd

from forecast_platform.models.lightgbm_model import LightGBMForecastModel
from forecast_platform.models.xgboost_model import XGBoostForecastModel
from forecast_platform.models.baselines import (
    Prev2DaySameHourBaseline,
    PrevWeekSameHourBaseline,
    Avg2DayWeekSameHourBaseline,
    FallbackAvg2DayWeekBaseline,
)
from forecast_platform.evaluation.metrics import compute_metrics


def build_model(model_type: str, model_params: dict):
    """
    Construct a model wrapper for the specified model type and parameters.

    Args:
        model_type (str): Type of model to build (e.g., 'lightgbm', 'xgboost', or a baseline).
        model_params (dict): Dictionary of model hyperparameters.

    Returns:
        Model wrapper instance.

    Raises:
        ValueError: If the model_type is unsupported.
    """
    if model_type == "lightgbm":
        return LightGBMForecastModel(**model_params)
    if model_type == "xgboost":
        return XGBoostForecastModel(**model_params)
    if model_type == "baseline_prev_2day_same_hour":
        return Prev2DaySameHourBaseline()
    if model_type == "baseline_prev_week_same_hour":
        return PrevWeekSameHourBaseline()
    if model_type == "baseline_avg_2day_week_same_hour":
        return Avg2DayWeekSameHourBaseline()
    if model_type == "baseline_fallback_avg_2day_week":
        return FallbackAvg2DayWeekBaseline()
    raise ValueError(f"Unsupported model_type: {model_type}")


def fit_predict_eval(
    model_type: str,
    model_params: dict,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_eval: pd.DataFrame,
    y_eval: pd.Series,
):
    """
    Fit a model, generate predictions, and compute evaluation metrics.

    Args:
        model_type (str): Type of model to build and fit.
        model_params (dict): Dictionary of model hyperparameters.
        X_train (pd.DataFrame): Training features.
        y_train (pd.Series): Training target values.
        X_eval (pd.DataFrame): Evaluation features.
        y_eval (pd.Series): Evaluation target values.

    Returns:
        tuple: (model wrapper, predictions, metrics dictionary)
    """
    wrapper = build_model(model_type=model_type, model_params=model_params)
    wrapper.fit(X_train, y_train)
    preds = wrapper.predict(X_eval)
    metrics = compute_metrics(y_eval.values, preds)
    return wrapper, preds, metrics
