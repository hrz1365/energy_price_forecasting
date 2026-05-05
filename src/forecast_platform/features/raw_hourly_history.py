"""
Raw hourly history feature engineering module.

Provides functions to prepare and join leakage-safe raw hourly price history features to supervised/inference tables.
"""

from __future__ import annotations

import pandas as pd


def _prepare_hourly_history(
    raw_hourly_df: pd.DataFrame,
    market_tz: str,
) -> pd.DataFrame:
    """
    Prepare raw hourly history DataFrame by converting timestamps and extracting local date/hour.

    Args:
        raw_hourly_df (pd.DataFrame): Raw hourly data with 'timestamp_utc' column.
        market_tz (str): Timezone for local time conversion.

    Returns:
        pd.DataFrame: DataFrame with additional local date/hour columns, sorted by UTC timestamp.
    """
    hist = raw_hourly_df.copy()
    hist["timestamp_utc"] = pd.to_datetime(hist["timestamp_utc"], utc=True)
    hist["timestamp_local"] = hist["timestamp_utc"].dt.tz_convert(market_tz)

    hist["local_date"] = hist["timestamp_local"].dt.floor("D")
    hist["local_hour"] = hist["timestamp_local"].dt.hour

    return hist.sort_values("timestamp_utc").reset_index(drop=True)


def add_raw_hourly_history_features(
    supervised_df: pd.DataFrame,
    raw_hourly_df: pd.DataFrame,
    market_tz: str = "America/Los_Angeles",
    price_col: str = "observed_price",
) -> pd.DataFrame:
    """
    Join leakage-safe raw-hourly history features onto DAM rows.

    This function adds features for previous days/weeks at the same local hour, ensuring no data leakage.

    Added features:
        - price_prev_2day_same_local_hour
        - price_prev_3day_same_local_hour
        - price_prev_week_same_local_hour
        - price_prev_2week_same_local_hour

    Why 2-day instead of 1-day:
        - For a D-1 09:00 PT DAM issue time, price from target-1day can fall after
            issue time for later target hours and would leak.
        - target-2day is always safely known.

    Args:
        supervised_df (pd.DataFrame): Supervised/inference table with forecast/target times.
        raw_hourly_df (pd.DataFrame): Raw hourly price history DataFrame.
        market_tz (str, optional): Timezone for local time conversion (default: 'America/Los_Angeles').
        price_col (str, optional): Name of the price column in the history table (default: 'observed_price').

    Returns:
        pd.DataFrame: DataFrame with raw hourly history features joined.
    """

    sup = supervised_df.copy()
    sup["forecast_time_utc"] = pd.to_datetime(sup["forecast_time_utc"], utc=True)
    sup["target_time_local"] = pd.to_datetime(sup["target_time_local"])

    sup["target_local_date"] = sup["target_time_local"].dt.floor("D")
    sup["target_local_hour"] = sup["target_time_local"].dt.hour

    hist = _prepare_hourly_history(raw_hourly_df=raw_hourly_df, market_tz=market_tz)

    feature_specs = [
        ("price_prev_2day_same_local_hour", 2),
        ("price_prev_3day_same_local_hour", 3),
        ("price_prev_week_same_local_hour", 7),
        ("price_prev_2week_same_local_hour", 14),
    ]

    out = sup.copy()

    for feature_name, days_back in feature_specs:
        lookup = hist[["timestamp_utc", "local_date", "local_hour", price_col]].copy()
        lookup["lookup_local_date"] = lookup["local_date"] + pd.Timedelta(
            days=days_back
        )
        lookup = lookup.rename(columns={price_col: feature_name})

        merged = out.merge(
            lookup[["timestamp_utc", "lookup_local_date", "local_hour", feature_name]],
            how="left",
            left_on=["target_local_date", "target_local_hour"],
            right_on=["lookup_local_date", "local_hour"],
        )

        # Strictly leakage-safe: source hourly observation must be before issue time
        valid_mask = merged["timestamp_utc"] < merged["forecast_time_utc"]
        merged.loc[~valid_mask, feature_name] = pd.NA

        out[feature_name] = merged[feature_name].values

    out = out.drop(columns=["target_local_date", "target_local_hour"])

    return out
