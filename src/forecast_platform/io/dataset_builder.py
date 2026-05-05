"""
Dataset builder module for DAM forecasting.

Provides functions to normalize timestamps, build issue tables, supervised datasets, and inference datasets for DAM forecasting.
"""

from __future__ import annotations

from typing import Optional

import pandas as pd


def normalize_to_utc(
    df: pd.DataFrame,
    timestamp_column: str,
    assume_tz_if_naive: str | None = None,
) -> pd.DataFrame:
    """
    Normalize a timestamp column to UTC.

    Handles offset-aware and timezone-naive strings, with optional localization for naive timestamps.

    Args:
        df (pd.DataFrame): Input DataFrame.
        timestamp_column (str): Name of the timestamp column to normalize.
        assume_tz_if_naive (str | None, optional): Timezone to localize naive timestamps. If None, raises error for naive timestamps.

    Returns:
        pd.DataFrame: DataFrame with the timestamp column normalized to UTC.
    """
    out = df.copy()
    raw = out[timestamp_column]

    # First attempt: parse directly to UTC.
    try:
        ts = pd.to_datetime(raw, errors="raise", utc=True)
        ts = pd.Series(ts, index=out.index, name=timestamp_column)
        out[timestamp_column] = ts
        out = out.sort_values(timestamp_column).reset_index(drop=True)
        return out
    except Exception:
        pass

    # Fallback: parse without utc, for naive timestamps
    try:
        ts = pd.to_datetime(raw, errors="raise")
        ts = pd.Series(ts, index=out.index, name=timestamp_column)
    except Exception as e:
        sample = raw.head(5).tolist()
        raise ValueError(
            f"Column '{timestamp_column}' could not be parsed into datetimes. "
            f"Sample values: {sample}"
        ) from e

    # If timezone-aware already, convert to UTC
    if isinstance(ts.dtype, pd.DatetimeTZDtype):
        out[timestamp_column] = ts.dt.tz_convert("UTC")
        out = out.sort_values(timestamp_column).reset_index(drop=True)
        return out

    # If timezone-naive, localize if instructed
    if pd.api.types.is_datetime64_dtype(ts):
        if assume_tz_if_naive is None:
            sample = raw.head(5).tolist()
            raise ValueError(
                f"Column '{timestamp_column}' was parsed as timezone-naive. "
                f"Provide assume_tz_if_naive to localize it before converting to UTC. "
                f"Sample values: {sample}"
            )
        out[timestamp_column] = ts.dt.tz_localize(assume_tz_if_naive).dt.tz_convert(
            "UTC"
        )
        out = out.sort_values(timestamp_column).reset_index(drop=True)
        return out

    sample = raw.head(5).tolist()
    raise ValueError(
        f"Column '{timestamp_column}' is not a supported datetime dtype after parsing. "
        f"Sample values: {sample}"
    )


def add_market_time_columns(
    df: pd.DataFrame,
    utc_timestamp_column: str,
    market_tz: str,
    local_timestamp_column: Optional[str] = None,
) -> pd.DataFrame:
    """
    Add a local time column to a DataFrame based on a UTC timestamp column and market timezone.

    Args:
        df (pd.DataFrame): Input DataFrame.
        utc_timestamp_column (str): Name of the UTC timestamp column.
        market_tz (str): Timezone for local time conversion.
        local_timestamp_column (str, optional): Name for the new local time column. Defaults to '{utc_timestamp_column}_local'.

    Returns:
        pd.DataFrame: DataFrame with the new local time column added.
    """
    out = df.copy()
    local_col = local_timestamp_column or f"{utc_timestamp_column}_local"
    out[local_col] = pd.to_datetime(out[utc_timestamp_column], utc=True).dt.tz_convert(
        market_tz
    )
    return out


def build_dam_issue_table(
    target_df: pd.DataFrame,
    timestamp_column: str,
    target_column: str,
    market_tz: str = "America/Los_Angeles",
    issue_hour_local: int = 9,
) -> pd.DataFrame:
    """
    Build a table of DAM issue times and prices, filtered by issue hour.

    Args:
        target_df (pd.DataFrame): DataFrame with target data.
        timestamp_column (str): Name of the timestamp column.
        target_column (str): Name of the target column.
        market_tz (str, optional): Timezone for local time conversion. Defaults to 'America/Los_Angeles'.
        issue_hour_local (int, optional): Hour of the day for issue time. Defaults to 9.

    Returns:
        pd.DataFrame: DataFrame with one row per issue time, including forecast and price columns.
    """
    df = normalize_to_utc(
        target_df,
        timestamp_column=timestamp_column,
        assume_tz_if_naive=None,
    )
    df = df[[timestamp_column, target_column]].copy()
    df = df.rename(
        columns={timestamp_column: "forecast_time_utc", target_column: "Price"}
    )

    df = add_market_time_columns(
        df=df,
        utc_timestamp_column="forecast_time_utc",
        market_tz=market_tz,
        local_timestamp_column="forecast_time_local",
    )

    issue_df = df[df["forecast_time_local"].dt.hour == issue_hour_local].copy()
    issue_df = issue_df.sort_values("forecast_time_utc").reset_index(drop=True)
    return issue_df


def _prepare_target_history(
    target_df: pd.DataFrame,
    timestamp_column: str,
    target_column: str,
    market_tz: str,
) -> pd.DataFrame:
    """
    Prepare a target history DataFrame with UTC and local timestamps, and deduplicate by timestamp.

    Args:
        target_df (pd.DataFrame): DataFrame with target data.
        timestamp_column (str): Name of the timestamp column.
        target_column (str): Name of the target column.
        market_tz (str): Timezone for local time conversion.

    Returns:
        pd.DataFrame: Cleaned DataFrame with UTC/local timestamps and operating date.
    """
    full_df = normalize_to_utc(
        target_df,
        timestamp_column=timestamp_column,
        assume_tz_if_naive=None,
    )
    full_df = full_df[[timestamp_column, target_column]].copy()
    full_df = full_df.rename(
        columns={timestamp_column: "timestamp_utc", target_column: "observed_price"}
    )

    full_df["is_valid"] = full_df["observed_price"].notna().astype(int)
    full_df = (
        full_df.sort_values(["timestamp_utc", "is_valid"], ascending=[True, False])
        .drop_duplicates(subset=["timestamp_utc"], keep="first")
        .drop(columns=["is_valid"])
        .reset_index(drop=True)
    )

    full_df = add_market_time_columns(
        df=full_df,
        utc_timestamp_column="timestamp_utc",
        market_tz=market_tz,
        local_timestamp_column="timestamp_local",
    )

    full_df["operating_date_local"] = full_df["timestamp_local"].dt.date
    return full_df


def _build_targets_for_issue_time(
    forecast_time_utc: pd.Timestamp,
    forecast_time_local: pd.Timestamp,
    current_price: float,
    target_history_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build target rows for a given DAM issue time, covering the next operating day.

    Args:
        forecast_time_utc (pd.Timestamp): Issue time in UTC.
        forecast_time_local (pd.Timestamp): Issue time in local time.
        current_price (float): Price at the issue time.
        target_history_df (pd.DataFrame): DataFrame with historical target data.

    Returns:
        pd.DataFrame: DataFrame with target rows for each hour of the operating day.
    """
    operating_date_local = (
        forecast_time_local.floor("D") + pd.Timedelta(days=1)
    ).date()

    target_rows = (
        target_history_df[
            target_history_df["operating_date_local"] == operating_date_local
        ]
        .sort_values("timestamp_utc")
        .reset_index(drop=True)
    )

    if target_rows.empty:
        return pd.DataFrame(
            columns=[
                "forecast_time_utc",
                "forecast_time_local",
                "target_time_utc",
                "target_time_local",
                "horizon_hour",
                "Price",
                "target",
            ]
        )

    out = pd.DataFrame(
        {
            "forecast_time_utc": pd.Series(
                [forecast_time_utc] * len(target_rows),
                dtype="datetime64[ns, UTC]",
            ),
            "forecast_time_local": pd.Series([forecast_time_local] * len(target_rows)),
            "target_time_utc": target_rows["timestamp_utc"].reset_index(drop=True),
            "target_time_local": target_rows["timestamp_local"].reset_index(drop=True),
            "horizon_hour": range(1, len(target_rows) + 1),
            "Price": [current_price] * len(target_rows),
            "target": target_rows["observed_price"].reset_index(drop=True),
        }
    )
    return out


def build_dam_supervised_dataset(
    target_df: pd.DataFrame,
    timestamp_column: str,
    target_column: str,
    market_tz: str = "America/Los_Angeles",
    issue_hour_local: int = 9,
) -> pd.DataFrame:
    """
    Build a supervised learning dataset for DAM forecasting, with targets for each issue time and horizon.

    Args:
        target_df (pd.DataFrame): DataFrame with target data.
        timestamp_column (str): Name of the timestamp column.
        target_column (str): Name of the target column.
        market_tz (str, optional): Timezone for local time conversion. Defaults to 'America/Los_Angeles'.
        issue_hour_local (int, optional): Hour of the day for issue time. Defaults to 9.

    Returns:
        pd.DataFrame: Supervised dataset with targets for each issue time and horizon.
    """
    issue_df = build_dam_issue_table(
        target_df=target_df,
        timestamp_column=timestamp_column,
        target_column=target_column,
        market_tz=market_tz,
        issue_hour_local=issue_hour_local,
    )

    target_history_df = _prepare_target_history(
        target_df=target_df,
        timestamp_column=timestamp_column,
        target_column=target_column,
        market_tz=market_tz,
    )

    rows = []
    for row in issue_df.itertuples(index=False):
        built = _build_targets_for_issue_time(
            forecast_time_utc=row.forecast_time_utc,
            forecast_time_local=row.forecast_time_local,
            current_price=row.Price,
            target_history_df=target_history_df,
        )
        if not built.empty:
            rows.append(built)

    if not rows:
        return pd.DataFrame(
            columns=[
                "forecast_time_utc",
                "forecast_time_local",
                "target_time_utc",
                "target_time_local",
                "horizon_hour",
                "Price",
                "target",
            ]
        )

    out = pd.concat(rows, ignore_index=True)
    out = out.dropna(subset=["target"]).reset_index(drop=True)
    return out


def build_latest_dam_inference_dataset(
    target_df: pd.DataFrame,
    timestamp_column: str,
    target_column: str,
    market_tz: str = "America/Los_Angeles",
    issue_hour_local: int = 9,
) -> pd.DataFrame:
    """
    Build an inference dataset for the latest DAM issue, covering the next operating day.

    Args:
        target_df (pd.DataFrame): DataFrame with target data.
        timestamp_column (str): Name of the timestamp column.
        target_column (str): Name of the target column.
        market_tz (str, optional): Timezone for local time conversion. Defaults to 'America/Los_Angeles'.
        issue_hour_local (int, optional): Hour of the day for issue time. Defaults to 9.

    Returns:
        pd.DataFrame: Inference dataset for the latest issue, with one row per forecast horizon.
    """
    issue_df = build_dam_issue_table(
        target_df=target_df,
        timestamp_column=timestamp_column,
        target_column=target_column,
        market_tz=market_tz,
        issue_hour_local=issue_hour_local,
    )

    if issue_df.empty:
        raise ValueError("No valid DAM issue rows found.")

    latest_issue = issue_df.sort_values("forecast_time_utc").tail(1).iloc[0]

    forecast_time_utc = latest_issue["forecast_time_utc"]
    forecast_time_local = latest_issue["forecast_time_local"]
    current_price = latest_issue["Price"]

    operating_day_start_local = forecast_time_local.floor("D") + pd.Timedelta(days=1)
    operating_day_end_local = operating_day_start_local + pd.Timedelta(days=1)

    operating_day_start_utc = operating_day_start_local.tz_convert("UTC")
    operating_day_end_utc = operating_day_end_local.tz_convert("UTC")

    target_time_utc = pd.date_range(
        start=operating_day_start_utc,
        end=operating_day_end_utc,
        freq="h",
        inclusive="left",
    )

    if len(target_time_utc) == 0:
        raise ValueError("Constructed no target timestamps for inference.")

    target_time_local = target_time_utc.tz_convert(market_tz)

    out = pd.DataFrame(
        {
            "forecast_time_utc": pd.Series(
                [forecast_time_utc] * len(target_time_utc),
                dtype="datetime64[ns, UTC]",
            ),
            "forecast_time_local": pd.Series(
                [forecast_time_local] * len(target_time_utc)
            ),
            "target_time_utc": pd.Series(target_time_utc),
            "target_time_local": pd.Series(target_time_local),
            "horizon_hour": range(1, len(target_time_utc) + 1),
            "Price": [current_price] * len(target_time_utc),
        }
    )

    return out.reset_index(drop=True)
