"""
Hourly history feature engineering module.

Provides a pipeline step to join raw hourly price history features to a supervised/inference table.
"""

from __future__ import annotations

import pandas as pd

from forecast_platform.features.raw_hourly_history import (
    add_raw_hourly_history_features,
)


def add_hourly_history_features_step(df: pd.DataFrame, params: dict) -> pd.DataFrame:
    """
    Pipeline step to add raw hourly price history features to a supervised/inference table.

    Args:
        df (pd.DataFrame): Input DataFrame for supervised/inference.
        params (dict): Parameters for feature engineering, including:
            - raw_hourly_history_df (pd.DataFrame): Hourly DAM price history table.
            - market_tz (str): Timezone for local time conversion (default: 'America/Los_Angeles').
            - price_col (str): Name of the price column in the history table (default: 'observed_price').

    Returns:
        pd.DataFrame: DataFrame with hourly history features joined.
    """
    raw_hourly_history_df = params["raw_hourly_history_df"]
    market_tz = params.get("market_tz", "America/Los_Angeles")
    price_col = params.get("price_col", "observed_price")

    return add_raw_hourly_history_features(
        supervised_df=df,
        raw_hourly_df=raw_hourly_history_df,
        market_tz=market_tz,
        price_col=price_col,
    )
