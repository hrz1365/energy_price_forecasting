from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import mlflow
import pandas as pd

from forecast_platform.config import load_config
from forecast_platform.io.loaders import load_all_sources
from forecast_platform.io.dataset_builder import (
    build_dam_issue_table,
    build_dam_supervised_dataset,
    build_latest_dam_inference_dataset,
    normalize_to_utc,
)
from forecast_platform.registries import PREPROCESSING_STEPS, FEATURE_STEPS
from forecast_platform.training.splits import train_val_test_split_by_issue_time
from forecast_platform.training.tuning import generate_param_combinations
from forecast_platform.training.trainer import fit_predict_eval, build_model
from forecast_platform.training.feature_selection import select_top_features
from forecast_platform.tracking.mlflow_utils import setup_mlflow, log_config_artifact
from forecast_platform.tracking.model_registry import (
    log_training_artifacts,
    register_sklearn_model,
)
from forecast_platform.inference.predictor import predict_from_registry
from forecast_platform.evaluation.metrics import compute_metrics


def parse_args():
    """
    Parse command-line arguments for the forecasting pipeline runner.

    Returns:
        argparse.Namespace: Parsed arguments with at least the 'config' attribute specifying the path to the config YAML file.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to config YAML")
    return parser.parse_args()


def _safe_log_metric(key: str, value):
    """
    Log a metric to MLflow only if the value is a finite float.

    Args:
        key (str): Name of the metric to log.
        value: Value to log; must be convertible to float and finite.
    """
    if value is None:
        return
    try:
        v = float(value)
    except Exception:
        return
    if not math.isfinite(v):
        return
    mlflow.log_metric(key, v)


def _is_price_feature(col: str) -> bool:
    """
    Determine if a column name corresponds to a price feature.

    Args:
        col (str): Column name to check.

    Returns:
        bool: True if the column is a price feature, False otherwise.
    """
    return (
        col == "Price"
        or col.startswith("Price_lag_")
        or col.startswith("Price_roll_")
        or col.startswith("price_prev_")
    )


def _all_candidate_feature_columns(df: pd.DataFrame) -> list[str]:
    """
    Return a list of candidate feature columns from the DataFrame, excluding time and target columns.

    Args:
        df (pd.DataFrame): Input DataFrame containing all columns.

    Returns:
        list[str]: List of column names to be considered as candidate features.
    """
    excluded_cols = {
        "forecast_time_utc",
        "forecast_time_local",
        "target_time_utc",
        "target_time_local",
        "target",
    }
    return [c for c in df.columns if c not in excluded_cols]


def _get_feature_columns(df: pd.DataFrame, config) -> list[str]:
    """
    Determine the list of feature columns to use for modeling, applying feature toggles from the config.

    Args:
        df (pd.DataFrame): Input DataFrame containing all columns.
        config: Configuration object with feature toggles and other settings.

    Returns:
        list[str]: List of feature column names to use for modeling.

    Raises:
        ValueError: If no feature columns remain after applying feature toggles.
    """
    feature_cols = _all_candidate_feature_columns(df)

    use_price_features = config.raw.get("feature_toggles", {}).get(
        "use_price_features",
        True,
    )

    if not use_price_features:
        feature_cols = [c for c in feature_cols if not _is_price_feature(c)]

    if not feature_cols:
        raise ValueError(
            "No feature columns remain after applying feature toggles. "
            "Enable price features or at least one exogenous feature source."
        )

    return feature_cols


def _load_target_and_history(config):
    """
    Load the target DataFrame and related historical feature DataFrames based on the configuration.

    This function loads the main target data and, if enabled in the config, also loads and preprocesses
    demand, renewables, and fuel feature tables. It also normalizes the target's time columns to UTC
    and renames them for consistency.

    Args:
        config: Configuration object containing data source and forecasting setup information.

    Returns:
        tuple: (
            target_df (pd.DataFrame): Raw target DataFrame.
            raw_hourly_history_df (pd.DataFrame): Target DataFrame with normalized UTC timestamps and observed prices.
            target_cfg (dict): Target data source configuration.
            demand_features_df (pd.DataFrame or None): Preprocessed demand features, if enabled.
            renewables_features_df (pd.DataFrame or None): Preprocessed renewables features, if enabled.
            fuel_features_df (pd.DataFrame or None): Preprocessed fuel features, if enabled.
        )
    """
    sources = load_all_sources(config.data_sources)

    target_cfg = config.data_sources["target"]
    target_df = sources["target"]

    raw_hourly_history_df = normalize_to_utc(
        target_df[[target_cfg["timestamp_column"], target_cfg["target_column"]]].copy(),
        timestamp_column=target_cfg["timestamp_column"],
    ).rename(
        columns={
            target_cfg["timestamp_column"]: "timestamp_utc",
            target_cfg["target_column"]: "observed_price",
        }
    )

    demand_features_df = None
    if "demand" in sources and config.data_sources["demand"].get("enabled", False):
        from forecast_platform.preprocessing.demand_preprocessing import (
            preprocess_demand_table,
        )

        demand_features_df = preprocess_demand_table(
            demand_df=sources["demand"],
            market_tz=config.forecasting_setup["timezone"],
        )

    renewables_features_df = None
    if "renewables" in sources and config.data_sources["renewables"].get(
        "enabled", False
    ):
        from forecast_platform.preprocessing.renewables_preprocessing import (
            preprocess_renewables_table,
        )

        renewables_features_df = preprocess_renewables_table(
            rn_df=sources["renewables"],
            market_tz=config.forecasting_setup["timezone"],
        )

    fuel_features_df = None
    if "fuel" in sources and config.data_sources["fuel"].get("enabled", False):
        from forecast_platform.preprocessing.fuel_preprocessing import (
            preprocess_fuel_table,
        )

        fuel_features_df = preprocess_fuel_table(
            fuel_df=sources["fuel"],
            market_tz=config.forecasting_setup["timezone"],
        )

    return (
        target_df,
        raw_hourly_history_df,
        target_cfg,
        demand_features_df,
        renewables_features_df,
        fuel_features_df,
    )


def _build_issue_history_df(config, target_df, target_cfg):
    """
    Build and preprocess the issue history DataFrame for DAM forecasting.

    This function constructs the issue history table from the target DataFrame and applies all configured
    preprocessing steps (except 'filter_complete_targets') to it, handling step-specific configuration adjustments.

    Args:
        config: Configuration object containing pipeline steps and forecasting setup.
        target_df (pd.DataFrame): Raw target DataFrame.
        target_cfg (dict): Target data source configuration.

    Returns:
        pd.DataFrame: Preprocessed issue history DataFrame with reset index.
    """
    issue_history_df = build_dam_issue_table(
        target_df=target_df,
        timestamp_column=target_cfg["timestamp_column"],
        target_column=target_cfg["target_column"],
        market_tz=config.forecasting_setup["timezone"],
        issue_hour_local=config.forecasting_setup["issue_hour_local"],
    )

    for step_cfg in config.pipeline_steps.get("preprocessing", []):
        step_name = step_cfg["step"]

        if step_name == "filter_complete_targets":
            continue

        step_fn = PREPROCESSING_STEPS[step_name]
        runtime_cfg = dict(step_cfg)

        if step_name == "drop_duplicates":
            subset = runtime_cfg.get("subset")
            if subset:
                runtime_cfg["subset"] = [
                    c for c in subset if c in issue_history_df.columns
                ]
                if not runtime_cfg["subset"]:
                    runtime_cfg["subset"] = None

        if step_name == "sort_by_time":
            primary = runtime_cfg.get("timestamp_column", "forecast_time_utc")
            secondary = runtime_cfg.get("secondary_timestamp_column")

            if primary not in issue_history_df.columns:
                runtime_cfg["timestamp_column"] = "forecast_time_utc"

            if secondary and secondary not in issue_history_df.columns:
                runtime_cfg.pop("secondary_timestamp_column", None)

        if step_name == "validate_time_columns":
            required = runtime_cfg.get("required_columns", [])
            runtime_cfg["required_columns"] = [
                c for c in required if c in issue_history_df.columns
            ]

        issue_history_df = step_fn(issue_history_df, runtime_cfg)

    return issue_history_df.reset_index(drop=True)


def _apply_preprocessing_and_features(
    config,
    df,
    raw_hourly_history_df,
    issue_history_df,
    demand_features_df=None,
    renewables_features_df=None,
    fuel_features_df=None,
):
    """
    Apply preprocessing and feature engineering steps to the input DataFrame.

    This function applies all configured preprocessing steps (with special handling for inference mode)
    and then applies feature engineering steps, injecting the appropriate historical and exogenous feature
    DataFrames as needed for each step.

    Args:
        config: Configuration object containing pipeline steps and forecasting setup.
        df (pd.DataFrame): Input DataFrame to be processed.
        raw_hourly_history_df (pd.DataFrame): Hourly history DataFrame for price features.
        issue_history_df (pd.DataFrame): Issue history DataFrame for feature engineering.
        demand_features_df (pd.DataFrame or None): Demand features, if enabled.
        renewables_features_df (pd.DataFrame or None): Renewables features, if enabled.
        fuel_features_df (pd.DataFrame or None): Fuel features, if enabled.

    Returns:
        pd.DataFrame: DataFrame after preprocessing and feature engineering steps.
    """
    for step_cfg in config.pipeline_steps.get("preprocessing", []):
        step_fn = PREPROCESSING_STEPS[step_cfg["step"]]
        runtime_cfg = dict(step_cfg)

        if config.mode == "inference" and step_cfg["step"] == "filter_complete_targets":
            required = runtime_cfg.get("required_columns", [])
            runtime_cfg["required_columns"] = [c for c in required if c != "target"]

        df = step_fn(df, runtime_cfg)

    for step_cfg in config.pipeline_steps.get("feature_engineering", []):
        step_name = step_cfg["step"]
        step_fn = FEATURE_STEPS[step_name]
        runtime_cfg = dict(step_cfg)

        if step_name == "add_hourly_history_features":
            runtime_cfg["raw_hourly_history_df"] = raw_hourly_history_df
            runtime_cfg["market_tz"] = config.forecasting_setup["timezone"]
            runtime_cfg["price_col"] = "observed_price"

        if step_name == "add_issue_history_features":
            runtime_cfg["issue_history_df"] = issue_history_df

        if step_name == "add_demand_features":
            enabled = (
                runtime_cfg.get("enabled", False) and demand_features_df is not None
            )
            runtime_cfg["enabled"] = enabled
            if enabled:
                runtime_cfg["demand_history_df"] = demand_features_df
                runtime_cfg["market_tz"] = config.forecasting_setup["timezone"]

        if step_name == "add_renewables_features":
            enabled = (
                runtime_cfg.get("enabled", False) and renewables_features_df is not None
            )
            runtime_cfg["enabled"] = enabled
            if enabled:
                runtime_cfg["renewables_history_df"] = renewables_features_df
                runtime_cfg["market_tz"] = config.forecasting_setup["timezone"]

        if step_name == "add_fuel_features":
            enabled = runtime_cfg.get("enabled", False) and fuel_features_df is not None
            runtime_cfg["enabled"] = enabled
            if enabled:
                runtime_cfg["fuel_history_df"] = fuel_features_df
                runtime_cfg["market_tz"] = config.forecasting_setup["timezone"]

        df = step_fn(df, runtime_cfg)

    return df


def _build_training_feature_table(config):
    """
    Build the full training feature table for model training.

    This function loads the target and exogenous feature data, constructs the supervised training dataset,
    builds the issue history, and applies all preprocessing and feature engineering steps as configured.

    Args:
        config: Configuration object containing data sources, pipeline steps, and forecasting setup.

    Returns:
        pd.DataFrame: Fully processed training feature table with reset index.
    """
    (
        target_df,
        raw_hourly_history_df,
        target_cfg,
        demand_features_df,
        renewables_features_df,
        fuel_features_df,
    ) = _load_target_and_history(config)

    df = build_dam_supervised_dataset(
        target_df=target_df,
        timestamp_column=target_cfg["timestamp_column"],
        target_column=target_cfg["target_column"],
        market_tz=config.forecasting_setup["timezone"],
        issue_hour_local=config.forecasting_setup["issue_hour_local"],
    )

    issue_history_df = _build_issue_history_df(config, target_df, target_cfg)

    df = _apply_preprocessing_and_features(
        config=config,
        df=df,
        raw_hourly_history_df=raw_hourly_history_df,
        issue_history_df=issue_history_df,
        demand_features_df=demand_features_df,
        renewables_features_df=renewables_features_df,
        fuel_features_df=fuel_features_df,
    )

    return df.reset_index(drop=True)


def _build_inference_feature_table(config):
    """
    Build the full inference feature table for model inference.

    This function loads the target and exogenous feature data, constructs the latest inference dataset,
    builds the issue history, and applies all preprocessing and feature engineering steps as configured.

    Args:
        config: Configuration object containing data sources, pipeline steps, and forecasting setup.

    Returns:
        pd.DataFrame: Fully processed inference feature table with reset index.
    """
    (
        target_df,
        raw_hourly_history_df,
        target_cfg,
        demand_features_df,
        renewables_features_df,
        fuel_features_df,
    ) = _load_target_and_history(config)

    df = build_latest_dam_inference_dataset(
        target_df=target_df,
        timestamp_column=target_cfg["timestamp_column"],
        target_column=target_cfg["target_column"],
        market_tz=config.forecasting_setup["timezone"],
        issue_hour_local=config.forecasting_setup["issue_hour_local"],
    )

    issue_history_df = _build_issue_history_df(config, target_df, target_cfg)

    df = _apply_preprocessing_and_features(
        config=config,
        df=df,
        raw_hourly_history_df=raw_hourly_history_df,
        issue_history_df=issue_history_df,
        demand_features_df=demand_features_df,
        renewables_features_df=renewables_features_df,
        fuel_features_df=fuel_features_df,
    )

    return df.reset_index(drop=True)


def _evaluate_baselines(X_train_all, y_train, X_test_all, y_test):
    """
    Evaluate a set of baseline models on the provided training and test data.

    This function fits several predefined baseline models, makes predictions on the test set,
    and computes evaluation metrics for each. Any errors during model fitting or prediction are captured.

    Args:
        X_train_all (pd.DataFrame): Training features for all candidate columns.
        y_train (pd.Series): Training target values.
        X_test_all (pd.DataFrame): Test features for all candidate columns.
        y_test (pd.Series): Test target values.

    Returns:
        tuple: (
            baseline_results (dict): Mapping of baseline names to their evaluation metrics or error messages.
            baseline_predictions (dict): Mapping of baseline names to their prediction arrays.
        )
    """
    baseline_models = {
        "baseline_prev_2day_same_hour": "baseline_prev_2day_same_hour",
        "baseline_prev_week_same_hour": "baseline_prev_week_same_hour",
        "baseline_avg_2day_week": "baseline_avg_2day_week_same_hour",
        "baseline_fallback_avg_2day_week": "baseline_fallback_avg_2day_week",
    }

    baseline_results = {}
    baseline_predictions = {}

    for display_name, model_type in baseline_models.items():
        try:
            wrapper = build_model(model_type=model_type, model_params={})
            wrapper.fit(X_train_all, y_train)
            preds = wrapper.predict(X_test_all)
            metrics = compute_metrics(y_test.values, preds)

            baseline_results[display_name] = metrics
            baseline_predictions[display_name] = preds

        except Exception as e:
            baseline_results[display_name] = {"error": str(e)}

    return baseline_results, baseline_predictions


def run_training(config):
    setup_mlflow(config.experiment_name)

    use_price_features = bool(
        config.raw.get("feature_toggles", {}).get("use_price_features", True)
    )

    with mlflow.start_run():
        mlflow.log_param("mode", "train")
        mlflow.log_param("model_type", config.training["model_type"])
        mlflow.log_param("use_price_features", use_price_features)
        mlflow.log_param(
            "use_demand_data",
            bool(config.data_sources.get("demand", {}).get("enabled", False)),
        )
        mlflow.log_param(
            "use_renewables_data",
            bool(config.data_sources.get("renewables", {}).get("enabled", False)),
        )
        mlflow.log_param(
            "use_fuel_data",
            bool(config.data_sources.get("fuel", {}).get("enabled", False)),
        )
        log_config_artifact(config.raw)

        df = _build_training_feature_table(config)

        all_feature_cols = _all_candidate_feature_columns(df)
        feature_cols = _get_feature_columns(df, config)

        mlflow.log_param("n_all_candidate_features", len(all_feature_cols))
        mlflow.log_param("n_model_features_before_selection", len(feature_cols))

        split_cfg = config.training["data_split"]
        train_df, val_df, test_df = train_val_test_split_by_issue_time(
            df=df,
            time_col="forecast_time_utc",
            train_days=split_cfg["train_days"],
            val_days=split_cfg["val_days"],
            test_days=split_cfg["test_days"],
        )

        X_train = train_df[feature_cols]
        y_train = train_df["target"]
        X_val = val_df[feature_cols]
        y_val = val_df["target"]
        X_test = test_df[feature_cols]
        y_test = test_df["target"]

        X_train_all = train_df[all_feature_cols]
        X_test_all = test_df[all_feature_cols]

        if y_train.isna().any() or y_val.isna().any() or y_test.isna().any():
            raise ValueError("Target contains NaNs in train/val/test splits.")

        baseline_results, baseline_predictions = _evaluate_baselines(
            X_train_all=X_train_all,
            y_train=y_train,
            X_test_all=X_test_all,
            y_test=y_test,
        )

        for baseline_name, metrics in baseline_results.items():
            if "error" in metrics:
                mlflow.log_param(
                    f"{baseline_name}_status",
                    f"error: {metrics['error']}",
                )
                print(f"Skipping {baseline_name} due to error: {metrics['error']}")
                continue

            for metric_name, metric_value in metrics.items():
                _safe_log_metric(f"{baseline_name}_{metric_name}", metric_value)

            print(f"{baseline_name}: {metrics}")

        tuning_cfg = config.training["hyperparameter_tuning"]
        if tuning_cfg["enabled"]:
            param_sets = generate_param_combinations(
                param_grid=tuning_cfg["param_grid"],
                max_evals=tuning_cfg["max_evals"],
            )
        else:
            param_sets = [{}]

        best_metric_name = tuning_cfg.get("metric", "rmse")
        best_val_score = float("inf")
        best_params = None
        best_wrapper = None

        for params in param_sets:
            wrapper, _, candidate_val_metrics = fit_predict_eval(
                model_type=config.training["model_type"],
                model_params=params,
                X_train=X_train,
                y_train=y_train,
                X_eval=X_val,
                y_eval=y_val,
            )
            score = candidate_val_metrics[best_metric_name]
            if score < best_val_score:
                best_val_score = score
                best_params = params
                best_wrapper = wrapper

        _safe_log_metric(f"best_val_{best_metric_name}", best_val_score)

        fs_cfg = config.training["feature_selection"]
        selected_features = feature_cols
        if fs_cfg["enabled"]:
            selected_features = select_top_features(
                fitted_model=best_wrapper.model,
                X_train=X_train,
                method=fs_cfg["method"],
                top_n_features=fs_cfg["top_n_features"],
            )

        trainval_df = pd.concat([train_df, val_df], ignore_index=True)

        missing_selected = [
            c for c in selected_features if c not in trainval_df.columns
        ]
        if missing_selected:
            raise ValueError(
                f"Selected features missing from training dataframe: {missing_selected}"
            )

        X_trainval = trainval_df[selected_features]
        y_trainval = trainval_df["target"]

        final_wrapper = build_model(
            model_type=config.training["model_type"],
            model_params=best_params,
        )
        final_wrapper.fit(X_trainval, y_trainval)

        test_preds = final_wrapper.predict(X_test[selected_features])
        test_metrics = compute_metrics(y_test.values, test_preds)

        for k, v in test_metrics.items():
            _safe_log_metric(f"test_{k}", v)

        mlflow.log_param("selected_feature_count", len(selected_features))
        mlflow.log_param("selected_features", ",".join(selected_features))

        log_training_artifacts(
            selected_features=selected_features,
            best_params=best_params,
            test_metrics=test_metrics,
        )

        register_sklearn_model(
            sklearn_model=final_wrapper.model,
            model_registry_name=config.model_registry_name,
        )

        pred_df = test_df[
            [
                "forecast_time_utc",
                "forecast_time_local",
                "target_time_utc",
                "target_time_local",
                "horizon_hour",
                "target",
            ]
        ].copy()
        pred_df["model_prediction"] = test_preds

        for baseline_name, preds in baseline_predictions.items():
            pred_df[f"{baseline_name}_prediction"] = preds

        pred_path = Path("artifacts") / "test_predictions.csv"
        pred_path.parent.mkdir(parents=True, exist_ok=True)
        pred_df.to_csv(pred_path, index=False)
        mlflow.log_artifact(str(pred_path))

        comparison = {
            "model": test_metrics,
            "feature_toggles": {
                "use_price_features": use_price_features,
            },
            "baseline_results": baseline_results,
        }
        comp_path = Path("artifacts") / "model_comparison.json"
        comp_path.write_text(json.dumps(comparison, indent=2), encoding="utf-8")
        mlflow.log_artifact(str(comp_path))

        selected_path = Path("artifacts") / "selected_features.txt"
        selected_path.write_text("\n".join(selected_features), encoding="utf-8")
        mlflow.log_artifact(str(selected_path))

        print("\n=== Feature Toggles ===")
        print({"use_price_features": use_price_features})

        print("\n=== Baseline Comparison ===")
        for name, metrics in baseline_results.items():
            print(f"{name}: {metrics}")

        print("\n=== Final Model ===")
        print("Best params:", best_params)
        print("Validation metric:", {best_metric_name: best_val_score})
        print("Test metrics:", test_metrics)
        print("Selected features:", selected_features)


def run_inference(config):
    setup_mlflow(config.experiment_name)

    use_price_features = bool(
        config.raw.get("feature_toggles", {}).get("use_price_features", True)
    )

    with mlflow.start_run():
        mlflow.log_param("mode", "inference")
        mlflow.log_param("use_price_features", use_price_features)
        mlflow.log_param(
            "use_demand_data",
            bool(config.data_sources.get("demand", {}).get("enabled", False)),
        )
        mlflow.log_param(
            "use_renewables_data",
            bool(config.data_sources.get("renewables", {}).get("enabled", False)),
        )
        mlflow.log_param(
            "use_fuel_data",
            bool(config.data_sources.get("fuel", {}).get("enabled", False)),
        )
        log_config_artifact(config.raw)

        inference_df = _build_inference_feature_table(config)

        preds_df = predict_from_registry(
            model_registry_name=config.model_registry_name,
            stage=config.inference["model_stage"],
            feature_df=inference_df,
        )

        out_cols = [
            "forecast_time_utc",
            "forecast_time_local",
            "target_time_utc",
            "target_time_local",
            "horizon_hour",
            "prediction",
        ]
        out = preds_df[out_cols].copy()

        out_path = Path("artifacts") / "inference_predictions.csv"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(out_path, index=False)
        mlflow.log_artifact(str(out_path))

        print("Inference completed.")
        print(out.to_string(index=False))


def main():
    args = parse_args()
    config = load_config(args.config)

    if config.mode == "train":
        run_training(config)
    elif config.mode == "inference":
        run_inference(config)
    else:
        raise ValueError(f"Unsupported mode: {config.mode}")
