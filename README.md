# Machine Learning on Options Data — Delta-Hedged Return Prediction

This repository contains the code for a research project that trains and evaluates
machine learning models on intraday options data (30-minute intervals) to predict
**delta-hedged returns**.

It is organised in two parts:

- **`baseline/`** — the main study on real options data: hyperparameter tuning,
  prediction, long-short portfolio performance, SHAP feature importance, and
  descriptive statistics.
- **`augmentation/`** — a data-augmentation study: synthetic options data is
  generated with two generators (Gaussian Copula and CTGAN), mixed with real data
  on an (N, r) grid, used to train a fixed RF/GBR/Dart ensemble, and evaluated on
  real test data, including a synthetic-data quality check.

## Overview

- **Target:** delta-hedged return
- **Data:** ~300 features, 30-minute frequency, full year 2015 (~11M rows)
- **Baseline models:** Lasso, Ridge, ElasticNet, PLS, PCR, RF, GBR, Dart, FFN, and an ensemble of RF, Dart and GBR
- **Augmentation ensemble:** RF, GBR and Dart (LightGBM boosters), equally weighted

### Training windows

Both parts use two rolling windows (all within 2015):

| Window | Train     | Validation | Test     |
|--------|-----------|------------|----------|
| 1      | Jan–Jun   | Jul–Aug    | Sep–Oct  |
| 2      | Jan–Aug   | Sep–Oct    | Nov–Dec  |

In the baseline study, a hyperparameter search is run per window and the top 5
models are saved (10 submodels per model). Predictions are averaged window-wise
over the 5 submodels.

## Repository structure

```
.
├── baseline/
├── augmentation/
├── requirements.txt
└── README.md
```

### `baseline/`

| File             | Description                                                                                  |
|------------------|----------------------------------------------------------------------------------------------|
| `train.py`       | Hyperparameter tuning and training (Ray Tune + Optuna). Saves the top-5 models and scaler per window. |
| `config.py`      | Hyperparameter search spaces for all models.                                                 |
| `models.py`      | Model definitions (feed-forward network).                                                    |
| `prediction.py`  | Predictions and metrics: R², out-of-sample R², Clark-West and Diebold-Mariano tests.         |
| `performance.py` | Long-short decile portfolio performance, with and without transaction costs (spread up to 5%). |
| `shap.py`        | SHAP feature-importance values and summary plots.                                            |
| `statistics.py`  | Descriptive summary statistics per window (All / Train / Val / Test panels).                 |

### `augmentation/`

| File                    | Description                                                                          |
|-------------------------|--------------------------------------------------------------------------------------|
| `generate_copula_grid.py` | Gaussian-Copula generator; builds the (N, r) grid of real + synthetic data.        |
| `generate_ctgan_grid.py`  | CTGAN generator; same pipeline as the copula variant, only the generator differs.  |
| `train.py`              | Trains the fixed RF/GBR/Dart ensemble on each grid scenario (parameters from JSON).  |
| `prediction.py`         | Evaluates the trained scenarios on real test data (months 9–12); same metrics as the baseline. |
| `generator_quality.py`  | Synthetic-data quality check: detector AUC (real vs. synthetic) and TSTR/TRTR gap.   |

## Requirements

- Python 3.10+
- Install everything with `pip install -r requirements.txt`

## Data

- **Baseline** expects monthly CSV files `data_month_1.csv` … `data_month_12.csv`.
- **Augmentation generators** expect real baseline files `baseline_{size}_window{w}.csv`
  (e.g. `baseline_10k_window1.csv`) and write the grid files `n{size}_r{ratio}_window{w}.csv`.
- **Augmentation training** consumes those grid files; **augmentation evaluation** uses the
  real test months `data_month_9.csv` … `data_month_12.csv`.

## Usage

Each part is self-contained; run the scripts from inside their folder so the local
imports resolve. Model groups are comma-separated; ensembles are written in brackets,
e.g. `RF,GBR,[RF,GBR]`. A matching list of booleans indicates whether scaled inputs
were used per model.

### Part A — baseline (`cd baseline`)

```bash
# 1. Hyperparameter tuning + training (one model at a time)
python train.py <MODEL_NAME> <data_path> <output_path>

# 2. Prediction and statistical evaluation
python prediction.py <model_path> <data_path> <output_path> <models> <scalers>

# 3. Long-short portfolio performance (uses the prediction .parquet files)
python performance.py <data_path> <output_path> <models>

# 4. SHAP feature importance
python shap.py <model_path> <data_path> <output_path> <models> <scalers>

# Descriptive summary statistics (independent of the steps above)
python statistics.py <data_path> <output_csv_path>
```

Example:

```bash
python prediction.py ./models ./data ./output RF,GBR,[RF,GBR] False,False,[False,False]
```

### Part B — augmentation (`cd augmentation`)

```bash
# 1. Generate the (N, r) grid of real + synthetic data (pick a generator)
python generate_copula_grid.py --baseline_dir <dir> --output_dir <dir> --gen_dir <dir>
python generate_ctgan_grid.py  --baseline_dir <dir> --output_dir <dir> --gen_dir <dir> [--epochs 300]

# 2. Train the RF/GBR/Dart ensemble on the grid scenarios
python train.py <data_path> <output_path> <parameter_file> [scenario]

# 3. Evaluate the trained scenarios on real test data
python prediction.py <data_path> <model_path> <output_path>

# Synthetic-data quality check
python generator_quality.py --baseline_dir <dir> --gen_dir <dir> --data_dir <dir> \
    --output_dir <dir> [--gen_prefix copula]
```

The generators accept optional `--anchors`, `--ratios`, `--train_sample`, `--seed`
and `--windows` arguments (see each script's header for defaults).

## Evaluation metrics

- R² and out-of-sample R²
- Clark-West test (nested model comparison)
- Diebold-Mariano test (pairwise predictive accuracy)
- Long-short performance, with and without transaction costs / spread
- SHAP values for feature importance and model interpretation
- Synthetic-data quality: detector AUC and TSTR/TRTR gap (augmentation part)