"""
Hyperparameter tuning utilities for grid search in energy forecasting models.

This module provides a function to generate parameter combinations from a grid, supporting early stopping at a maximum number of evaluations.
"""

from __future__ import annotations

from itertools import product


def generate_param_combinations(param_grid: dict, max_evals: int) -> list[dict]:
    """
    Generate a list of parameter combinations from a parameter grid, up to a maximum number.

    Args:
        param_grid (dict): Dictionary mapping parameter names to lists of possible values.
        max_evals (int): Maximum number of parameter combinations to generate.

    Returns:
        list[dict]: List of parameter combinations (as dictionaries).
    """
    keys = list(param_grid.keys())
    values = [param_grid[k] for k in keys]

    combos = []
    for vals in product(*values):
        combos.append(dict(zip(keys, vals)))
        if len(combos) >= max_evals:
            break
    return combos
