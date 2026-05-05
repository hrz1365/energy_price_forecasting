"""
Renewables feature engineering module.

Provides a function to add leakage-safe renewables features to supervised/inference tables, including historical and rolling statistics.
"""

from __future__ import annotations

import pandas as pd


def add_renewables_features_step(df: pd.DataFrame, params: dict) -> pd.DataFrame:
    """
    Add leakage-safe renewables features to the supervised/inference table.

    This function adds both same-hour historical features and rolling window statistics for renewables columns,
    ensuring that only information available up to the forecast time is used (leakage-safe).

    Args:
        df (pd.DataFrame): Input DataFrame for supervised/inference with forecast and target times.
        params (dict): Parameters for feature engineering, including:
            - enabled (bool): Whether to add renewables features.
            - renewables_history_df (pd.DataFrame): DataFrame with historical renewables data.
            - market_tz (str): Timezone for local time conversion.
            - feature_names (list): List of renewables columns to use.
            - same_hour_days_back (list): Days back for same-hour features.
            - rolling_windows (list): Window sizes for rolling statistics.
            - rolling_stats (list): Which statistics to compute (e.g., ["mean", "std", "min", "max"]).

    Returns:
        pd.DataFrame: DataFrame with renewables features added as columns.
    """
    enabled = params.get("enabled", False)
    if not enabled:
        return df.copy()

    renewables_history_df = params["renewables_history_df"]
    market_tz = params.get("market_tz", "America/Los_Angeles")

    out = df.copy()
    out["forecast_time_utc"] = pd.to_datetime(out["forecast_time_utc"], utc=True)
    out["target_time_local"] = pd.to_datetime(out["target_time_local"])

    hist = renewables_history_df.copy()
    hist["INTERVALSTARTTIME_GMT"] = pd.to_datetime(
        hist["INTERVALSTARTTIME_GMT"], utc=True
    )
    hist["timestamp_local"] = hist["INTERVALSTARTTIME_GMT"].dt.tz_convert(market_tz)
    hist["local_date"] = hist["timestamp_local"].dt.floor("D")
    hist["local_hour"] = hist["timestamp_local"].dt.hour

    requested_features = params.get("feature_names", [])
    if requested_features:
        feature_names = [c for c in requested_features if c in hist.columns]
    else:
        feature_names = [c for c in hist.columns if c.startswith("rn_")]

    if not feature_names:
        return out.reset_index(drop=True)

    same_hour_days_back = params.get("same_hour_days_back", [2, 7])
    rolling_windows = params.get("rolling_windows", [24, 168])
    rolling_stats = params.get("rolling_stats", ["mean", "std"])

    out["target_local_date"] = out["target_time_local"].dt.floor("D")
    out["target_local_hour"] = out["target_time_local"].dt.hour

    # Same-local-hour historical features
    for base_col in feature_names:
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

    # Rolling features known by forecast issue time
    for base_col in feature_names:
        hist_base = (
            hist[["INTERVALSTARTTIME_GMT", base_col]]
            .copy()
            .sort_values("INTERVALSTARTTIME_GMT")
            .rename(columns={"INTERVALSTARTTIME_GMT": "timestamp_utc"})
        )

        for window in rolling_windows:
            roll_source = (
                hist_base[base_col]
                .shift(1)
                .rolling(
                    window=window,
                    min_periods=window,
                )
            )

            if "mean" in rolling_stats:
                hist_base[f"{base_col}_roll_mean_{window}"] = roll_source.mean()
            if "std" in rolling_stats:
                hist_base[f"{base_col}_roll_std_{window}"] = roll_source.std()
            if "min" in rolling_stats:
                hist_base[f"{base_col}_roll_min_{window}"] = roll_source.min()
            if "max" in rolling_stats:
                hist_base[f"{base_col}_roll_max_{window}"] = roll_source.max()

        rolling_cols = [
            c for c in hist_base.columns if c.startswith(f"{base_col}_roll_")
        ]

        out = pd.merge_asof(
            out.sort_values("forecast_time_utc"),
            hist_base[["timestamp_utc"] + rolling_cols].sort_values("timestamp_utc"),
            left_on="forecast_time_utc",
            right_on="timestamp_utc",
            direction="backward",
        )

        if "timestamp_utc" in out.columns:
            out = out.drop(columns=["timestamp_utc"])

    out = out.drop(columns=["target_local_date", "target_local_hour"])
    return out.reset_index(drop=True)
