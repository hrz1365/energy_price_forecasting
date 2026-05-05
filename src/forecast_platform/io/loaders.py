"""
Data loading utilities for DAM forecasting.

Provides functions to load local CSV files and aggregate all data sources into DataFrames.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import pandas as pd


def load_local_csv(cfg: Dict[str, Any]) -> pd.DataFrame:
    """
    Load a local CSV file into a DataFrame.

    Args:
        cfg (Dict[str, Any]): Configuration dictionary with a 'path' key for the CSV file.

    Returns:
        pd.DataFrame: Loaded DataFrame from the CSV file.
    """
    path = Path(cfg["path"])
    return pd.read_csv(path)


def load_all_sources(data_sources: Dict[str, Any]) -> Dict[str, pd.DataFrame]:
    """
    Load all enabled data sources as DataFrames.

    Args:
        data_sources (Dict[str, Any]): Dictionary of data source configurations.

    Returns:
        Dict[str, pd.DataFrame]: Dictionary mapping source names to loaded DataFrames.
    """
    loaded = {}

    for source_name, source_cfg in data_sources.items():
        if source_name != "target" and not source_cfg.get("enabled", False):
            continue

        source_type = source_cfg["type"]
        if source_type != "local_csv":
            raise NotImplementedError(f"Unsupported source type: {source_type}")

        loaded[source_name] = load_local_csv(source_cfg)

    return loaded
