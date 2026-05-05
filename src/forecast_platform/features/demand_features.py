"""
Demand feature engineering module.

Provides a function to add leakage-safe demand features to supervised/inference tables, including historical and rolling statistics.
"""

from __future__ import annotations

import pandas as pd


def add_demand_features_step(df: pd.DataFrame, params: dict) -> pd.DataFrame:
    """
    Add leakage-safe demand features to the supervised/inference table.

    This function adds both same-hour historical features and rolling window statistics for demand columns,
    ensuring that only information available up to the forecast time is used (leakage-safe).

    Args:
        df (pd.DataFrame): Input DataFrame for supervised/inference with forecast and target times.
        params (dict): Parameters for feature engineering, including:
            - enabled (bool): Whether to add demand features.
            - demand_history_df (pd.DataFrame): DataFrame with historical demand data.
            - market_tz (str): Timezone for local time conversion.
            - feature_names (list): List of demand columns to use.
            - same_hour_days_back (list): Days back for same-hour features.
            - rolling_windows (list): Window sizes for rolling statistics.
            - rolling_stats (list): Which statistics to compute (e.g., ["mean", "std"]).

    Returns:
        pd.DataFrame: DataFrame with demand features added as columns.
    """
    enabled = params.get("enabled", False)
    if not enabled:
        return df.copy()

    demand_history_df = params["demand_history_df"]
    feature_names = params.get("feature_names", [])
    same_hour_days_back = params.get("same_hour_days_back", [2, 7])
    rolling_windows = params.get("rolling_windows", [24, 168])
    rolling_stats = params.get("rolling_stats", ["mean", "std"])

    out = df.copy()
    out["forecast_time_utc"] = pd.to_datetime(out["forecast_time_utc"], utc=True)
    out["target_time_local"] = pd.to_datetime(out["target_time_local"])

    hist = demand_history_df.copy()
    hist["INTERVALSTARTTIME_GMT"] = pd.to_datetime(
        hist["INTERVALSTARTTIME_GMT"], utc=True
    )
    hist["timestamp_local"] = hist["INTERVALSTARTTIME_GMT"].dt.tz_convert(
        params.get("market_tz", "America/Los_Angeles")
    )
    hist["local_date"] = hist["timestamp_local"].dt.floor("D")
    hist["local_hour"] = hist["timestamp_local"].dt.hour

    out["target_local_date"] = out["target_time_local"].dt.floor("D")
    out["target_local_hour"] = out["target_time_local"].dt.hour

    # same-local-hour historical features
    for base_col in feature_names:
        if base_col not in hist.columns:
            continue

        for days_back in same_hour_days_back:
            feat_name = f"{base_col}_prev_{days_back}day_same_hour"

            lookup = hist[
                ["INTERVALSTARTTIME_GMT", "local_date", "local_hour", base_col]
            ].copy()
            lookup["lookup_date"] = lookup["local_date"] + pd.Timedelta(days=days_back)
            lookup = lookup.rename(columns={base_col: feat_name})

            merged = out.merge(
                lookup[
                    ["INTERVALSTARTTIME_GMT", "lookup_date", "local_hour", feat_name]
                ],
                left_on=["target_local_date", "target_local_hour"],
                right_on=["lookup_date", "local_hour"],
                how="left",
            )

            valid_mask = merged["INTERVALSTARTTIME_GMT"] < merged["forecast_time_utc"]
            merged.loc[~valid_mask, feat_name] = pd.NA

            out[feat_name] = merged[feat_name].values

    # issue-time rolling features from demand known by forecast time
    # use raw hourly demand observed strictly before forecast time
    for base_col in feature_names:
        if base_col not in hist.columns:
            continue

        hist_base = (
            hist[["INTERVALSTARTTIME_GMT", base_col]]
            .copy()
            .sort_values("INTERVALSTARTTIME_GMT")
        )
        hist_base = hist_base.rename(columns={"INTERVALSTARTTIME_GMT": "timestamp_utc"})

        for window in rolling_windows:
            roll_source = (
                hist_base[base_col].shift(1).rolling(window=window, min_periods=window)
            )

            if "mean" in rolling_stats:
                hist_base[f"{base_col}_roll_mean_{window}"] = roll_source.mean()
            if "std" in rolling_stats:
                hist_base[f"{base_col}_roll_std_{window}"] = roll_source.std()

        # asof join at forecast_time_utc
        hist_base = hist_base.sort_values("timestamp_utc")
        out = pd.merge_asof(
            out.sort_values("forecast_time_utc"),
            hist_base.sort_values("timestamp_utc"),
            left_on="forecast_time_utc",
            right_on="timestamp_utc",
            direction="backward",
        )

        if "timestamp_utc" in out.columns:
            out = out.drop(columns=["timestamp_utc"])

    out = out.drop(columns=["target_local_date", "target_local_hour"])
    return out
