"""
Preprocessing utilities for fuel price data in energy forecasting.

This module provides functions to clean, standardize, and reshape fuel price tables for use in downstream forecasting pipelines. It includes:
- Filtering and renaming columns
- Handling timezones and timestamps
- Pivoting fuel price data to wide format by fuel region
- Imputing missing values using historical data
- Ensuring consistent feature naming
"""

from __future__ import annotations

import pandas as pd

TARGET_FUEL_REGIONS = [
    "FRPGE",
    "FRSCE",
    "FRSDG",
    "FRLDWP",
    "FRSRP",
    "FRNEVP",
    "FRPACW",
    "FRBPA",
]


def _to_utc_timestamp(series: pd.Series) -> pd.Series:
    """
    Convert a pandas Series of timestamps to UTC timezone-aware pd.Timestamp objects.

    Args:
        series (pd.Series): Series of datetime strings or objects.

    Returns:
        pd.Series: Series of UTC-localized pd.Timestamp objects.
    """
    return pd.to_datetime(series, errors="raise", utc=True)


def _sanitize_feature_name(region: str) -> str:
    """
    Sanitize fuel region names to be used as feature/column names.

    Args:
        region (str): Fuel region name (e.g., 'FRPGE').

    Returns:
        str: Sanitized feature name (e.g., 'fuel_price_frpge').
    """
    return f"fuel_price_{region.lower()}"


def _as_utc_timestamp(value: str | pd.Timestamp) -> pd.Timestamp:
    """
    Convert a value to a UTC-localized pd.Timestamp.

    Args:
        value (str or pd.Timestamp): Datetime string or Timestamp.

    Returns:
        pd.Timestamp: UTC-localized Timestamp.
    """
    ts = pd.Timestamp(value)
    if ts.tz is None:
        return ts.tz_localize("UTC")
    return ts.tz_convert("UTC")


def _as_local_timestamp(value: str | pd.Timestamp, market_tz: str) -> pd.Timestamp:
    """
    Convert a value to a market-localized pd.Timestamp.

    Args:
        value (str or pd.Timestamp): Datetime string or Timestamp.
        market_tz (str): Timezone string for the market.

    Returns:
        pd.Timestamp: Market-localized Timestamp.
    """
    ts = pd.Timestamp(value)
    if ts.tz is None:
        return ts.tz_localize(market_tz)
    return ts.tz_convert(market_tz)


def preprocess_fuel_table(
    fuel_df: pd.DataFrame,
    market_tz: str = "America/Los_Angeles",
    start_time_utc: str = "2021-01-01 00:00:00+00:00",
    impute_cutoff_utc: str = "2025-10-22 00:00:00+00:00",
    latest_local_time: str = "2025-12-31 23:00:00",
) -> pd.DataFrame:
    """
    Preprocess and pivot fuel price data for forecasting.

    This function cleans, standardizes, and reshapes a fuel price table to wide format, with one column per fuel region. It also imputes missing values for future periods using values from the same hour last year or, if unavailable, the next year.

    Args:
        fuel_df (pd.DataFrame): Raw fuel price data with columns INTERVALSTARTTIME_GMT, INTERVALENDTIME_GMT, FUEL_REGION_ID, PRC, GROUP.
        market_tz (str): Timezone for local market (default: 'America/Los_Angeles').
        start_time_utc (str): Earliest UTC time to include (default: '2021-01-01 00:00:00+00:00').
        impute_cutoff_utc (str): UTC time after which to impute missing values (default: '2025-10-22 00:00:00+00:00').
        latest_local_time (str): Latest local time to include (default: '2025-12-31 23:00:00').

    Returns:
        pd.DataFrame: Wide-format fuel price table with columns for each fuel region and interval times.
    """
    required_cols = [
        "INTERVALSTARTTIME_GMT",
        "INTERVALENDTIME_GMT",
        "FUEL_REGION_ID",
        "PRC",
        "GROUP",
    ]
    missing = [c for c in required_cols if c not in fuel_df.columns]
    if missing:
        raise ValueError(f"Fuel dataframe is missing required columns: {missing}")

    df = fuel_df[required_cols].copy()

    df["INTERVALSTARTTIME_GMT"] = _to_utc_timestamp(df["INTERVALSTARTTIME_GMT"])
    df["INTERVALENDTIME_GMT"] = _to_utc_timestamp(df["INTERVALENDTIME_GMT"])

    start_time_utc = _as_utc_timestamp(start_time_utc)
    df = df[df["INTERVALSTARTTIME_GMT"] >= start_time_utc].copy()

    df = df.rename(columns={"PRC": "fuel_price"})
    df["fuel_price"] = pd.to_numeric(df["fuel_price"], errors="coerce")

    group_numeric = pd.to_numeric(df["GROUP"], errors="coerce")
    if group_numeric.notna().any():
        df["_group_sort"] = group_numeric
    else:
        df["_group_sort"] = df["GROUP"].astype(str)

    df = (
        df.sort_values(
            ["FUEL_REGION_ID", "INTERVALSTARTTIME_GMT", "_group_sort"],
            ascending=[True, True, True],
        )
        .drop_duplicates(
            subset=["FUEL_REGION_ID", "INTERVALSTARTTIME_GMT"],
            keep="last",
        )
        .drop(columns=["_group_sort"])
        .reset_index(drop=True)
    )

    df = df[df["FUEL_REGION_ID"].isin(TARGET_FUEL_REGIONS)].copy()

    if df.empty:
        raise ValueError("No fuel rows remain after FUEL_REGION_ID filtering.")

    wide = df.pivot(
        index="INTERVALSTARTTIME_GMT",
        columns="FUEL_REGION_ID",
        values="fuel_price",
    ).sort_index()

    wide = wide.rename(
        columns={region: _sanitize_feature_name(region) for region in wide.columns}
    )

    latest_local_ts = _as_local_timestamp(latest_local_time, market_tz)
    latest_time_utc = latest_local_ts.tz_convert("UTC")

    full_index = pd.date_range(
        start=start_time_utc,
        end=latest_time_utc,
        freq="h",
        tz="UTC",
    )

    wide = wide.reindex(full_index)

    wide["INTERVALSTARTTIME_GMT"] = wide.index
    wide["INTERVALENDTIME_GMT"] = wide["INTERVALSTARTTIME_GMT"] + pd.Timedelta(hours=1)

    wide_local = wide.copy()
    wide_local["timestamp_local"] = wide_local.index.tz_convert(market_tz)
    wide_local["local_date"] = wide_local["timestamp_local"].dt.floor("D")
    wide_local["local_hour"] = wide_local["timestamp_local"].dt.hour

    impute_cutoff_utc = _as_utc_timestamp(impute_cutoff_utc)
    feature_cols = [c for c in wide.columns if c.startswith("fuel_price_")]

    for col in feature_cols:
        missing_mask = wide_local[col].isna()

        if not missing_mask.any():
            continue

        for ts in wide_local.index[missing_mask]:
            local_date = wide_local.at[ts, "local_date"]
            local_hour = wide_local.at[ts, "local_hour"]

            candidate_value = pd.NA

            # Prefer same local date/hour last year.
            last_year_date = local_date - pd.DateOffset(years=1)
            last_year_candidate = wide_local[
                (wide_local["local_date"] == last_year_date)
                & (wide_local["local_hour"] == local_hour)
            ]
            if not last_year_candidate.empty:
                val = last_year_candidate[col].iloc[0]
                if pd.notna(val):
                    candidate_value = val

            # For early years or cases where last year does not exist, use next year.
            if pd.isna(candidate_value):
                next_year_date = local_date + pd.DateOffset(years=1)
                next_year_candidate = wide_local[
                    (wide_local["local_date"] == next_year_date)
                    & (wide_local["local_hour"] == local_hour)
                ]
                if not next_year_candidate.empty:
                    val = next_year_candidate[col].iloc[0]
                    if pd.notna(val):
                        candidate_value = val

            if pd.notna(candidate_value):
                wide_local.at[ts, col] = candidate_value

    wide[feature_cols] = wide_local[feature_cols]

    ordered_cols = ["INTERVALSTARTTIME_GMT", "INTERVALENDTIME_GMT"] + feature_cols
    wide = wide[ordered_cols].reset_index(drop=True)

    expected_max_local = pd.Timestamp("2025-12-31 23:00:00").tz_localize(market_tz)
    actual_max_local = wide["INTERVALSTARTTIME_GMT"].max().tz_convert(market_tz)

    if actual_max_local != expected_max_local:
        raise ValueError(
            "Final fuel table does not end at expected local time. "
            f"Expected {expected_max_local}, got {actual_max_local}."
        )

    return wide
