"""
Preprocessing utilities for demand data in energy forecasting.

This module provides functions to clean, standardize, and reshape demand data tables for use in downstream forecasting pipelines. It includes:
- Filtering and renaming columns
- Handling timezones and timestamps
- Pivoting demand data to wide format by TAC area
- Imputing missing values using historical data
- Ensuring consistent feature naming
"""

from __future__ import annotations

import pandas as pd

TARGET_TAC_AREAS = [
    "CA ISO-TAC",
    "PGE-TAC",
    "SCE-TAC",
    "SDGE-TAC",
    "AZPS",
    "SRP",
    "NEVP",
    "PACW",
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


def _sanitize_feature_name(tac_area: str) -> str:
    """
    Sanitize TAC area names to be used as feature/column names.

    Args:
        tac_area (str): TAC area name (e.g., 'CA ISO-TAC').

    Returns:
        str: Sanitized feature name (e.g., 'ca_iso_tac').
    """
    return tac_area.lower().replace(" ", "_").replace("-", "_").replace("/", "_")


def preprocess_demand_table(
    demand_df: pd.DataFrame,
    market_tz: str = "America/Los_Angeles",
    start_time_utc: str = "2021-01-01 00:00:00+00:00",
    impute_cutoff_utc: str = "2025-10-23 00:00:00+00:00",
    latest_local_time: str = "2025-12-31 23:00:00",
) -> pd.DataFrame:
    """
    Preprocess and pivot demand data for forecasting.

    This function cleans, standardizes, and reshapes a demand table to wide format, with one column per TAC area. It also imputes missing values for future periods using values from the same hour one year prior, if available.

    Args:
        demand_df (pd.DataFrame): Raw demand data with columns INTERVALSTARTTIME_GMT, INTERVALENDTIME_GMT, TAC_AREA_NAME, MW, GROUP.
        market_tz (str): Timezone for local market (default: 'America/Los_Angeles').
        start_time_utc (str): Earliest UTC time to include (default: '2021-01-01 00:00:00+00:00').
        impute_cutoff_utc (str): UTC time after which to impute missing values (default: '2025-10-23 00:00:00+00:00').
        latest_local_time (str): Latest local time to include (default: '2025-12-31 23:00:00').

    Returns:
        pd.DataFrame: Wide-format demand table with columns for each TAC area and interval times.
    """
    required_cols = [
        "INTERVALSTARTTIME_GMT",
        "INTERVALENDTIME_GMT",
        "TAC_AREA_NAME",
        "MW",
        "GROUP",
    ]
    missing = [c for c in required_cols if c not in demand_df.columns]
    if missing:
        raise ValueError(f"Demand dataframe is missing required columns: {missing}")

    df = demand_df[required_cols].copy()

    df["INTERVALSTARTTIME_GMT"] = _to_utc_timestamp(df["INTERVALSTARTTIME_GMT"])
    df["INTERVALENDTIME_GMT"] = _to_utc_timestamp(df["INTERVALENDTIME_GMT"])

    start_time_utc = pd.Timestamp(start_time_utc)
    if start_time_utc.tz is None:
        start_time_utc = start_time_utc.tz_localize("UTC")

    df = df[df["INTERVALSTARTTIME_GMT"] >= start_time_utc].copy()

    df = df.rename(columns={"MW": "demand"})
    df["demand"] = pd.to_numeric(df["demand"], errors="coerce")
    df["demand"] = df["demand"].clip(lower=0)

    group_numeric = pd.to_numeric(df["GROUP"], errors="coerce")
    if group_numeric.notna().any():
        df["_group_sort"] = group_numeric
    else:
        df["_group_sort"] = df["GROUP"].astype(str)

    df = (
        df.sort_values(
            ["TAC_AREA_NAME", "INTERVALSTARTTIME_GMT", "_group_sort"],
            ascending=[True, True, True],
        )
        .drop_duplicates(
            subset=["TAC_AREA_NAME", "INTERVALSTARTTIME_GMT"],
            keep="last",
        )
        .drop(columns=["_group_sort"])
        .reset_index(drop=True)
    )

    df = df[df["TAC_AREA_NAME"].isin(TARGET_TAC_AREAS)].copy()

    if df.empty:
        raise ValueError("No demand rows remain after TAC filtering.")

    wide = df.pivot(
        index="INTERVALSTARTTIME_GMT",
        columns="TAC_AREA_NAME",
        values="demand",
    ).sort_index()

    wide = wide.rename(
        columns={tac: f"demand_{_sanitize_feature_name(tac)}" for tac in wide.columns}
    )

    latest_local_ts = pd.Timestamp(latest_local_time)
    if latest_local_ts.tz is None:
        latest_local_ts = latest_local_ts.tz_localize(market_tz)
    else:
        latest_local_ts = latest_local_ts.tz_convert(market_tz)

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

    impute_cutoff_utc = pd.Timestamp(impute_cutoff_utc)
    if impute_cutoff_utc.tz is None:
        impute_cutoff_utc = impute_cutoff_utc.tz_localize("UTC")

    feature_cols = [c for c in wide.columns if c.startswith("demand_")]

    for col in feature_cols:
        missing_mask = (wide_local.index >= impute_cutoff_utc) & (
            wide_local[col].isna()
        )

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

    wide[feature_cols] = wide_local[feature_cols]

    ordered_cols = ["INTERVALSTARTTIME_GMT", "INTERVALENDTIME_GMT"] + feature_cols
    wide = wide[ordered_cols].reset_index(drop=True)

    return wide
