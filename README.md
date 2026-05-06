# Day-Ahead Electricity Price Forecasting Pipeline

## Overview

This project develops a modular and configurable pipeline for day-ahead electricity price forecasting in the CAISO market. The goal was not only to build a predictive model, but also to design a reproducible workflow that can integrate multiple heterogeneous datasets, including historical electricity prices, demand, renewable generation, and fuel prices.

A key challenge in this problem is the temporal structure of electricity markets. Forecasts are assumed to be issued at 9 AM Pacific Time, and every feature used by the model must reflect information that would have been available at that time. This requirement shaped the feature engineering process, the train-validation-test split, and the inference design.

The pipeline supports multiple modeling setups, including price-only models, exogenous-only models, and hybrid models that combine historical prices with external system drivers.

---

## Project Structure

```text
energy_forecast/
├── configs/
│   └── caiso_dam_price_forecast.yaml
├── data/
│   └── raw/
│       └── .gitkeep
├── src/
│   └── forecast_platform/
├── artifacts/
├── run_pipeline.py
├── requirements.txt
├── README.md
└── .gitignore
```

The `data/raw/` folder is expected to contain the input CSV files. Raw data files are not committed to the repository.

---

## Running Instructions

### 1. Clean previous experiment artifacts

Before starting a fresh run, remove previous local MLflow and output artifacts:

```bash
rm -f mlflow.db
rm -rf mlruns
rm -rf artifacts/
```

### 2. Create and activate a virtual environment

```bash
python -m venv venv
source venv/bin/activate
```

On Windows:

```bash
python -m venv venv
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
pip install -e .
```

### 4. Add input data

Place all input files under:

```text
data/raw/
```

The expected raw datasets include:

```text
DAM_LMP.csv
demand.csv
renewables.csv
fuel_prices.csv
```

File names can be changed in the YAML configuration file.

### 5. Run the pipeline

```bash
python run_pipeline.py --config configs/caiso_dam_price_forecast.yaml
```

Outputs are saved under:

```text
artifacts/
```

---

## Configuration-Driven Design

The pipeline is controlled through a YAML configuration file:

```text
configs/caiso_dam_price_forecast.yaml
```

The configuration file controls:

- training vs inference mode
- enabled data sources
- whether price-related features are included
- model type
- hyperparameter tuning ranges
- feature selection settings
- MLflow experiment and model registry names

Example:

```yaml
mode: "train"

experiment_name: "CAISO_DAM_With_Exogenous"
model_registry_name: "CAISO_DAM_With_Exogenous_Forecaster"

feature_toggles:
  use_price_features: true

data_sources:
  target:
    type: "local_csv"
    path: "data/raw/DAM_LMP.csv"
    timestamp_column: "timestamp"
    target_column: "Price"

  demand:
    enabled: true
    type: "local_csv"
    path: "data/raw/demand.csv"

  renewables:
    enabled: true
    type: "local_csv"
    path: "data/raw/renewables.csv"

  fuel:
    enabled: true
    type: "local_csv"
    path: "data/raw/fuel_prices.csv"
```

This design allows different experiments to be run without changing code. For example, the same pipeline can be used for:

- price-only forecasting
- exogenous-only forecasting
- hybrid forecasting using price, demand, renewables, and fuel prices

---

## Training

To run training, set:

```yaml
mode: "train"
```

Then execute:

```bash
python run_pipeline.py --config configs/caiso_dam_price_forecast.yaml
```

During training, the pipeline:

1. loads the configured datasets
2. normalizes timestamps
3. applies preprocessing
4. builds leakage-safe features
5. splits data chronologically into training, validation, and test sets
6. tunes hyperparameters using validation performance
7. selects the top features
8. retrains the final model on training plus validation data
9. evaluates the final model on the test set
10. compares model performance against baselines
11. logs parameters, metrics, artifacts, and the trained model to MLflow

---

## Inference

To run inference, set:

```yaml
mode: "inference"

inference:
  model_stage: null
```

Then run:

```bash
python run_pipeline.py --config configs/caiso_dam_price_forecast.yaml
```

Inference loads the registered model from MLflow and also loads the selected feature list from the same training run. This ensures that inference uses the same model and same feature set used during training.

The prediction output is saved to:

```text
artifacts/inference_predictions.csv
```

---

## Architecture

The pipeline is organized as a sequence of modular stages:

```text
Raw Data Sources
        |
        v
Preprocessing
        |
        v
Feature Engineering
        |
        v
Chronological Train / Validation / Test Split
        |
        v
Model Training and Hyperparameter Tuning
        |
        v
Feature Selection
        |
        v
Evaluation and Baseline Comparison
        |
        v
MLflow Tracking and Model Registry
        |
        v
Inference
```

Each dataset is processed independently before being merged into the supervised forecasting table.

---

## Time Handling

The pipeline separates two time concepts:

- **UTC time** is used for storage, joins, sorting, and leakage checks.
- **Local Pacific time** is used for market logic, operating days, hour-of-day features, and daylight saving time handling.

This distinction is important because the CAISO market day is defined in local time, while UTC provides an unambiguous representation of each timestamp.

---

## Daylight Saving Time Handling

The target builder does not assume every operating day has exactly 24 hours. Instead, it constructs targets based on the actual timestamps belonging to the next local operating day.

Therefore:

- normal days produce 24 target hours
- spring daylight saving transition days may produce 23 target hours
- fall daylight saving transition days may produce 25 target hours

This avoids errors caused by forcing every local day into a fixed 24-hour structure.

---

## Leakage Prevention

All features are constructed so that they would have been known at the forecast issue time.

Conceptually, every feature must satisfy:

```text
feature_timestamp < forecast_time
```

Same-local-hour features are checked against the forecast issue time, and rolling features are shifted before aggregation so that the current or future observation is not included.

This is especially important because forecasts are assumed to be issued at 9 AM Pacific Time.

---

## Feature Engineering

### Price Features

Price-related features include:

- price observed at the forecast issue time
- issue-level lag features
- rolling price features
- same-local-hour historical price features

These features are useful because electricity prices are often autocorrelated and exhibit daily and weekly structure.

The pipeline includes a toggle:

```yaml
feature_toggles:
  use_price_features: false
```

When this is set to `false`, price-related predictors are excluded before feature selection. This allows the model to be trained using only demand, renewable generation, fuel price, calendar, and horizon features.

---

### Demand Features

Demand data is processed into hourly UTC-aligned features for selected TAC areas:

```text
CA ISO-TAC, PGE-TAC, SCE-TAC, SDGE-TAC,
AZPS, SRP, NEVP, PACW
```

These areas were selected because they represent major CAISO load regions and relevant neighboring systems. The goal was to capture meaningful demand variation without introducing unnecessary noise from less relevant regions.

---

### Renewable Generation Features

Renewable generation features are created from distinct combinations of trading hub and renewable type.

These features help capture the effect of solar and wind generation on market prices, especially during periods when renewable output changes the marginal generation mix.

---

### Fuel Price Features

Fuel price features are created for selected fuel regions:

```text
FRPGE, FRSCE, FRSDG, FRLDWP,
FRSRP, FRNEVP, FRPACW, FRBPA
```

These regions were selected because they are geographically and economically relevant to CAISO price formation. Fuel prices are important because they influence marginal generation costs, especially for gas-fired units.

---

### Feature Design Philosophy

The goal was not to maximize the number of features, but to include features with clear economic and operational relevance.

The guiding principle was:

```text
Relevance > Quantity
```

This helps improve interpretability and reduce overfitting.

---

## Baseline Models

Several simple baseline models were implemented to provide meaningful performance benchmarks.

### Two-Day Same-Hour Baseline

For a target timestamp `t`, this baseline predicts the price from the same local hour two days earlier:

```text
y_hat(t) = y(t - 2 days)
```

The two-day lag is used instead of the previous-day same-hour value because the previous-day same-hour value may not always be available at the 9 AM forecast issue time for all target hours.

### One-Week Same-Hour Baseline

This baseline uses the price from the same local hour one week earlier:

```text
y_hat(t) = y(t - 7 days)
```

This captures weekly patterns such as weekday/weekend effects.

### Average Persistence Baseline

This baseline averages the two-day and one-week same-hour values:

```text
y_hat(t) = 0.5 * (y(t - 2 days) + y(t - 7 days))
```

A fallback version was also implemented:

- if both historical values are available, average them
- if only the two-day value is available, use it
- if only the one-week value is available, use it
- if neither is available, use the training median

These baselines establish whether the trained LightGBM/XGBoost model adds value beyond simple historical persistence and seasonal patterns.

---

## Modeling and Evaluation

The pipeline supports:

- LightGBM
- XGBoost

Hyperparameter tuning is performed on the validation set, while the test set is reserved for final evaluation. This avoids using test performance for model selection.

The final model is trained on the combined training and validation sets using the best hyperparameters, then evaluated on the test set.

The models are evaluated using a rolling time-based split:

```text
training:   365 days
validation: 30 days
test:       30 days
```

This setup reflects a realistic deployment scenario where models are trained on historical data and assessed on the most recent unseen periods.

---

## Results

### Performance Comparison

| Model / Setting | MAE | RMSE | MAPE |
|---|---:|---:|---:|
| **Full Feature Set (Price + Exogenous)** | | | |
| XGBoost | 5.08 | 6.37 | 56.98 |
| LightGBM | 4.973 | 6.49 | 54.36 |
| **Exogenous Only (Demand + Renewables + Fuel)** | | | |
| XGBoost | 7.548 | 9.10 | 66.89 |
| LightGBM | 7.22 | 8.65 | 56.66 |
| **Price Only** | | | |
| XGBoost | 6.36 | 8.20 | 61.40 |
| LightGBM | 6.36 | 8.51 | 61.18 |
| Previous 2-day same hour baseline | 5.649 | 7.88 | 73.19 |
| Previous week same hour baseline | 6.85 | 8.25 | 86.83 |
| Fallback average 2-day/week baseline | 5.35 | 6.80 | 77.23 |

### Interpretation

The best overall performance is achieved using the full feature set, where models use both historical price features and external variables. In this setting, LightGBM slightly outperforms XGBoost in MAE and MAPE, while maintaining comparable RMSE.

When price information is removed, performance degrades significantly for both models. This confirms that historical price data is a critical predictor and that exogenous variables alone are insufficient to capture the full dynamics of the market.

In the price-only configuration, both models achieve moderate performance, outperforming the exogenous-only setup but underperforming the full feature model. This indicates that price history is highly informative, but external system conditions such as demand, renewables, and fuel prices still add value.

The strongest baseline is the fallback average of the two-day and one-week same-hour prices. The best model improves MAE and MAPE relative to this baseline, while RMSE is similar. This suggests that the model improves typical-case performance but still has room to improve on larger errors.

MAPE should be interpreted carefully because electricity prices can approach zero or become negative, which inflates percentage-based error metrics. MAE and RMSE are more reliable indicators in this setting.

---

## MLflow Setup and Usage

MLflow is used to track experiments, compare runs, store artifacts, and register trained models for inference.

### Start MLflow UI

After running training, launch MLflow locally with:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Then open:

```text
http://127.0.0.1:5000
```

The experiment name is configured in the YAML file:

```yaml
experiment_name: "CAISO_DAM_With_Exogenous"
```

### What MLflow Tracks

Each MLflow run stores:

- configuration
- parameters
- metrics
- artifacts
- registered model

Tracked parameters include:

- model type
- feature toggles
- enabled datasets
- selected feature count

Tracked metrics include:

- validation RMSE
- test MAE
- test RMSE
- test MAPE
- baseline metrics

Logged artifacts include:

- selected features
- best hyperparameters
- test predictions
- model comparison outputs

The model registry stores versioned trained models that can be reused during inference.

---

## How Inference Uses the Best Model

During training, the pipeline logs the trained model and the selected feature list.

During inference, the pipeline loads:

- the registered model from MLflow
- the selected feature artifact from the same training run

This ensures inference uses the same trained model and the same selected features that were used during training.

---

## Reset MLflow Tracking

To reset tracking, run:

```bash
rm -f mlflow.db
rm -rf mlruns
rm -rf artifacts
```

Then rerun training and restart MLflow UI:

```bash
python run_pipeline.py --config configs/caiso_dam_price_forecast.yaml
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

---

## Limitations and Future Work

The current implementation focuses on hourly day-ahead forecasting and does not include real-time or near-real-time forecasting. Extending the pipeline to support rolling or real-time predictions would be a natural next step.

While a broad set of features was incorporated from multiple datasets, the feature engineering and selection process could be further refined. More systematic exploration, including expanded hyperparameter tuning, feature importance analysis, and dimensionality reduction, could improve performance and robustness.

The modeling approach is limited to tree-based methods such as LightGBM and XGBoost. Although effective, these models may not fully capture temporal dependencies. Sequence-based deep learning models, such as LSTM networks or Temporal Fusion Transformers, could be explored in future work.

Finally, while the codebase is structured and modular, it is not fully production-ready. Enhancements such as comprehensive logging, Docker containerization, and CI/CD integration would improve portability, reproducibility, and deployment readiness.

---

## Recommended `.gitignore`

The repository should not include local data, MLflow runs, model artifacts, or virtual environments.

Recommended entries:

```gitignore
# Python
__pycache__/
*.py[cod]
.pytest_cache/
.mypy_cache/
.ruff_cache/

# Virtual environments
venv/
.venv/
env/

# Local data
data/raw/*
!data/raw/.gitkeep
data/processed/
data/interim/

# Artifacts and outputs
artifacts/
outputs/

# MLflow
mlflow.db
mlruns/

# Models
*.pkl
*.joblib
*.model
models/

# Jupyter
.ipynb_checkpoints/

# OS / editor
.DS_Store
.vscode/
.idea/

# Environment files
.env
.env.*
```

---

## Conclusion

This project demonstrates a configurable and reproducible forecasting pipeline for day-ahead electricity prices. It integrates multiple data sources, handles time and daylight saving issues explicitly, prevents data leakage, evaluates against meaningful baselines, and uses MLflow to track experiments and manage trained models.

The resulting system provides a strong foundation for experimentation and future productionization.

---

## Author

Hamidreza Zoraghein
