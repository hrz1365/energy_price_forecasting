"""
Preprocessing utilities for renewables data in energy forecasting.

This module provides functions to clean, standardize, and reshape renewables generation tables for use in downstream forecasting pipelines. It includes:
- Filtering and renaming columns
- Handling timezones and timestamps
- Pivoting renewables data to wide format by hub and type
- Imputing missing values using historical data
- Ensuring consistent feature naming
"""

from __future__ import annotations

import pandas as pd


def _to_utc_timestamp(series: pd.Series) -> pd.Series:
    """
    Convert a pandas Series of timestamps to UTC timezone-aware pd.Timestamp objects.

    Args:
        series (pd.Series): Series of datetime strings or objects.

    Returns:
        pd.Series: Series of UTC-localized pd.Timestamp objects.
    """
    return pd.to_datetime(series, errors="raise", utc=True)


def _sanitize_feature_name(hub: str, rtype: str) -> str:
    """
    Sanitize hub and renewable type names to be used as feature/column names.

    Args:
        hub (str): Trading hub name.
        rtype (str): Renewable type (e.g., 'Solar', 'Wind').

    Returns:
        str: Sanitized feature name (e.g., 'rn_sp15_solar').
    """
    return (
        f"rn_{hub}_{rtype}".lower()
        .replace(" ", "_")
        .replace("-", "_")
        .replace("/", "_")
    )


def preprocess_renewables_table(
    rn_df: pd.DataFrame,
    market_tz: str = "America/Los_Angeles",
    start_time_utc: str = "2021-01-01 00:00:00+00:00",
    impute_cutoff_utc: str = "2025-10-28 00:00:00+00:00",
    latest_local_time: str = "2025-12-31 23:00:00",
) -> pd.DataFrame:
    """
    Preprocess and pivot renewables generation data for forecasting.

    This function cleans, standardizes, and reshapes a renewables table to wide format, with one column per (hub, renewable type) combination. It also imputes missing values for future periods using values from the same hour one year prior, if available.

    Args:
        rn_df (pd.DataFrame): Raw renewables data with columns INTERVALSTARTTIME_GMT, INTERVALENDTIME_GMT, TRADING_HUB, RENEWABLE_TYPE, MW, GROUP, MARKET_RUN_ID.
        market_tz (str): Timezone for local market (default: 'America/Los_Angeles').
        start_time_utc (str): Earliest UTC time to include (default: '2021-01-01 00:00:00+00:00').
        impute_cutoff_utc (str): UTC time after which to impute missing values (default: '2025-10-28 00:00:00+00:00').
        latest_local_time (str): Latest local time to include (default: '2025-12-31 23:00:00').

    Returns:
        pd.DataFrame: Wide-format renewables table with columns for each (hub, type) and interval times.
    """

    # -------------------------
    # 1. Filter and select columns
    # -------------------------
    df = rn_df.copy()

    df = df[df["MARKET_RUN_ID"] == "DAM"]

    required_cols = [
        "INTERVALSTARTTIME_GMT",
        "INTERVALENDTIME_GMT",
        "TRADING_HUB",
        "RENEWABLE_TYPE",
        "MW",
        "GROUP",
    ]

    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Renewables dataframe missing columns: {missing}")

    df = df[required_cols].copy()

    # -------------------------
    # 2. Parse timestamps and filter start date
    # -------------------------
    df["INTERVALSTARTTIME_GMT"] = _to_utc_timestamp(df["INTERVALSTARTTIME_GMT"])
    df["INTERVALENDTIME_GMT"] = _to_utc_timestamp(df["INTERVALENDTIME_GMT"])

    start_time_utc = pd.Timestamp(start_time_utc)
    if start_time_utc.tz is None:
        start_time_utc = start_time_utc.tz_localize("UTC")

    df = df[df["INTERVALSTARTTIME_GMT"] >= start_time_utc].copy()

    # -------------------------
    # 3. Rename MW → rn_generation
    # -------------------------
    df = df.rename(columns={"MW": "rn_generation"})
    df["rn_generation"] = pd.to_numeric(df["rn_generation"], errors="coerce")

    # -------------------------
    # 4. Keep latest GROUP per (hub, type, timestamp)
    # -------------------------
    group_numeric = pd.to_numeric(df["GROUP"], errors="coerce")
    if group_numeric.notna().any():
        df["_group_sort"] = group_numeric
    else:
        df["_group_sort"] = df["GROUP"].astype(str)

    df = (
        df.sort_values(
            ["TRADING_HUB", "RENEWABLE_TYPE", "INTERVALSTARTTIME_GMT", "_group_sort"]
        )
        .drop_duplicates(
            subset=["TRADING_HUB", "RENEWABLE_TYPE", "INTERVALSTARTTIME_GMT"],
            keep="last",
        )
        .drop(columns=["_group_sort"])
        .reset_index(drop=True)
    )

    # -------------------------
    # 5. Pivot into wide features
    # -------------------------
    df["feature_name"] = df.apply(
        lambda r: _sanitize_feature_name(r["TRADING_HUB"], r["RENEWABLE_TYPE"]),
        axis=1,
    )

    wide = df.pivot(
        index="INTERVALSTARTTIME_GMT",
        columns="feature_name",
        values="rn_generation",
    ).sort_index()

    # Replace NA with 0 (explicit requirement)
    wide = wide.fillna(0)

    # -------------------------
    # 6. Extend to full time range
    # -------------------------
    latest_local_ts = pd.Timestamp(latest_local_time).tz_localize(market_tz)
    latest_time_utc = latest_local_ts.tz_convert("UTC")

    full_index = pd.date_range(
        start=start_time_utc,
        end=latest_time_utc,
        freq="h",
        tz="UTC",
    )

    wide = wide.reindex(full_index)

    # Add timestamp columns
    wide["INTERVALSTARTTIME_GMT"] = wide.index
    wide["INTERVALENDTIME_GMT"] = wide.index + pd.Timedelta(hours=1)

    # -------------------------
    # 6b. Local-time helper for DST-safe imputation
    # -------------------------
    wide_local = wide.copy()
    wide_local["timestamp_local"] = wide_local.index.tz_convert(market_tz)
    wide_local["local_date"] = wide_local["timestamp_local"].dt.floor("D")
    wide_local["local_hour"] = wide_local["timestamp_local"].dt.hour

    impute_cutoff_utc = pd.Timestamp(impute_cutoff_utc)
    if impute_cutoff_utc.tz is None:
        impute_cutoff_utc = impute_cutoff_utc.tz_localize("UTC")
    else:
        impute_cutoff_utc = impute_cutoff_utc.tz_convert("UTC")

    feature_cols = [c for c in wide.columns if c.startswith("rn_")]

    for col in feature_cols:
        missing_mask = (wide_local.index >= impute_cutoff_utc) & wide_local[col].isna()

        if not missing_mask.any():
            continue

        for ts in wide_local.index[missing_mask]:
            local_date = wide_local.at[ts, "local_date"]
            local_hour = wide_local.at[ts, "local_hour"]

            last_year_date = local_date - pd.DateOffset(years=1)

            candidate = wide_local[
                (wide_local["local_date"] == last_year_date)
                & (wide_local["local_hour"] == local_hour)
            ]

            if not candidate.empty:
                val = candidate[col].iloc[0]
                if pd.notna(val):
                    wide_local.at[ts, col] = val

    # Push imputed values back
    wide[feature_cols] = wide_local[feature_cols]

    # Final structure
    ordered_cols = ["INTERVALSTARTTIME_GMT", "INTERVALENDTIME_GMT"] + feature_cols
    wide = wide[ordered_cols].reset_index(drop=True)

    # -------------------------
    # Final sanity check
    # -------------------------
    max_local = wide["INTERVALSTARTTIME_GMT"].max().tz_convert(market_tz)
    expected = pd.Timestamp("2025-12-31 23:00:00").tz_localize(market_tz)

    if max_local != expected:
        raise ValueError(
            f"Final renewables table does not end at expected time. "
            f"Expected {expected}, got {max_local}"
        )

    return wide
