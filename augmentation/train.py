"""
Model training for the data-augmentation study (FDS).

Uses the best setup from the prior project work: an ensemble of RF, GBR and Dart (all LightGBM
boosters) with fixed hyperparameters from the previous hyperparameter optimization (parameter_file).
No hyperparameter optimization is performed and training runs without validation (no early stopping,
fixed num_iterations) so all scenarios stay comparable under identical conditions.

Per scenario and window, one submodel per algorithm is trained (window1 -> *_window1 params,
window2 -> *_window2 params). The equally weighted ensemble averaging happens only in the
evaluation; here the three boosters are stored separately.

Usage:
    python train.py <data_path> <output_path> <parameter_file> [scenario]

    data_path       folder with the training CSVs (e.g. n100k_r0.1_window1.csv, n10k_r0_window2.csv ...)
    output_path     output folder; one subfolder per scenario is created
    parameter_file  JSON with the hyperparameters, key "{model}_window{step}" (e.g. "gbr_window1")
    scenario        optional. Allowed: "10k", "100k" or "1M". Trains only the ratios of that dataset
                    size. Without it, all 15 scenarios are trained.
"""

import gc
import json
import os
import random
import sys
import time

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd


SEED = 42
random.seed(SEED)
np.random.seed(SEED)
os.environ["PYTHONHASHSEED"] = str(SEED)


# Training features (top 30 SHAP features). Target: "Returns".
FEATURES = [
    "daystomaturity",
    "underlyingprice",
    "implVol",
    "riskfree",
    "delta",
    "gamma",
    "rho",
    "theta",
    "vega",
    "normalizedMoneyness",
    "time",
    "bid_size",
    "ask_size",
    "embedlev",
    "optspread",
    "bolTod_alpha_minus",
    "bolTod_RJV_7_5_annual",
    "bolTod_MLJI_10",
    "bolTod_MRJI_10",
    "bolTod_implCrashFearVol_20_annual",
    "bolTod_EQV_relTail_10",
    "P_implQ_moments_5",
    "P_mu",
    "P_moments_1",
    "P_moments_3",
    "P_moments_5",
    "P_cumulants_3",
    "P_cumulants_5",
    "P_cumulants_7",
    "P_cumulants_sys_5",
]
TARGET = "Returns"

# Ensemble models (all LightGBM); order only matters for logging.
MODELS = ["rf", "gbr", "dart"]

# The two training windows.
WINDOWS = [1, 2]

# Naming scheme: size x ratio (e.g. n10k_r0.25).
SIZES = ["10k", "100k", "1M"]
RATIOS = ["0", "0.1", "0.25", "0.5", "1"]
SCENARIOS = [f"n{size}_r{ratio}" for size in SIZES for ratio in RATIOS]

# num_iterations aliases pulled from params and passed explicitly as num_boost_round
# (avoids the LightGBM conflict warning).
NUM_ITER_ALIASES = [
    "num_iterations",
    "num_iteration",
    "n_iter",
    "num_tree",
    "num_trees",
    "num_round",
    "num_rounds",
    "nrounds",
    "num_boost_round",
    "n_estimators",
    "max_iter",
]


def load_params(parameter_file: str) -> dict:
    """Read the hyperparameter JSON and check that all required keys ('{model}_window{step}') exist."""
    if not os.path.isfile(parameter_file):
        raise FileNotFoundError(f"parameter_file not found: {parameter_file}")

    with open(parameter_file, "r") as f:
        params = json.load(f)

    required = [f"{model}_window{step}" for model in MODELS for step in WINDOWS]
    missing = [key for key in required if key not in params]
    if missing:
        raise KeyError(
            "The following keys are missing in parameter_file: "
            + ", ".join(missing)
        )
    return params


def load_training_data(data_path: str, scenario: str, step: int):
    """Load the training CSV of a scenario/window, select the training features + target and
    downcast dtypes (memory). Returns (X, y)."""
    csv_path = os.path.join(data_path, f"{scenario}_window{step}.csv")
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"Training file not found: {csv_path}")

    needed = FEATURES + [TARGET]

    # check header first for a clear error message
    header = pd.read_csv(csv_path, nrows=0).columns.tolist()
    missing = [c for c in needed if c not in header]
    if missing:
        raise ValueError(
            f"The following columns are missing in {csv_path}: " + ", ".join(missing)
        )

    # load only the needed columns (saves memory/time on large files)
    df = pd.read_csv(csv_path, usecols=needed)

    # downcast dtypes
    float_cols = df.select_dtypes(include=["float"]).columns
    df[float_cols] = df[float_cols].astype(np.float32)
    int_cols = df.select_dtypes(include=["int"]).columns
    df[int_cols] = df[int_cols].astype(np.int32)

    # fix column order so all submodels see identical feature order
    X = df[FEATURES]
    y = df[TARGET]
    return X, y


def train_one(X: pd.DataFrame, y: pd.Series, model_params: dict) -> lgb.Booster:
    """Train a single LightGBM booster with the fixed parameters. num_iterations is pulled from
    the params and passed explicitly as num_boost_round."""
    params = dict(model_params)  # copy; do not mutate original

    # determine round count and remove all aliases from params to avoid a duplicate/warning
    num_boost_round = None
    for alias in NUM_ITER_ALIASES:
        if alias in params:
            value = params.pop(alias)
            if num_boost_round is None:
                num_boost_round = int(value)
    if num_boost_round is None:
        num_boost_round = 100  # LightGBM default fallback

    # build Dataset with the same params so binning-relevant settings
    # (max_bin, min_data_in_bin, feature_pre_filter, ...) apply consistently
    train_set = lgb.Dataset(X, label=y, params=params, free_raw_data=False)

    booster = lgb.train(
        params,
        train_set,
        num_boost_round=num_boost_round,
    )
    return booster


def train_scenario(scenario: str, data_path: str, output_path: str, all_params: dict):
    """Train all models (RF/GBR/Dart) for both windows of a scenario and save them as .pkl in a
    scenario subfolder."""
    scenario_dir = os.path.join(output_path, scenario)
    os.makedirs(scenario_dir, exist_ok=True)

    print(f"\n=== Scenario: {scenario} ===")
    for step in WINDOWS:
        X, y = load_training_data(data_path, scenario, step)
        print(f"[window{step}] loaded: {len(X):,} rows, {X.shape[1]} features")

        for model in MODELS:
            param_key = f"{model}_window{step}"
            model_params = all_params[param_key]

            t0 = time.time()
            booster = train_one(X, y, model_params)
            elapsed = time.time() - t0

            model_path = os.path.join(scenario_dir, f"{model}_window{step}.pkl")
            joblib.dump(booster, model_path)
            print(
                f"[window{step}] {model:>4} trained "
                f"({booster.num_trees()} trees, {elapsed:.1f}s) "
                f"-> {model_path}"
            )

        # free memory between windows
        del X, y
        gc.collect()


def main(data_path: str, output_path: str, parameter_file: str, scenario_arg: str):
    all_params = load_params(parameter_file)
    os.makedirs(output_path, exist_ok=True)

    # select scenarios based on the argument
    if scenario_arg == "":
        scenarios = SCENARIOS
        print(f"No scenario given -> training all {len(scenarios)} scenarios.")
    elif scenario_arg in SIZES:
        # filter all scenarios starting with the size prefix (e.g. "n10k_")
        scenarios = [sc for sc in SCENARIOS if sc.startswith(f"n{scenario_arg}_")]
        print(f"Size filter '{scenario_arg}' active -> training {len(scenarios)} corresponding ratios.")
    elif scenario_arg in SCENARIOS:
        # in case an exact name (e.g. n10k_r0.25) is passed
        scenarios = [scenario_arg]
    else:
        raise ValueError(
            f"Unknown argument '{scenario_arg}'. "
            f"Allowed: {', '.join(SIZES)} or an exact name from {SCENARIOS}"
        )

    t_start = time.time()
    for sc in scenarios:
        train_scenario(sc, data_path, output_path, all_params)

    print(
        f"\nDone. {len(scenarios)} scenario(s) trained "
        f"in {time.time() - t_start:.1f}s. Models under: {output_path}"
    )


if __name__ == "__main__":
    if len(sys.argv) < 4:
        print(
            "Usage: python train.py <data_path> <output_path> "
            "<parameter_file> [scenario]"
        )
        sys.exit(1)

    data_path = sys.argv[1]
    output_path = sys.argv[2]
    parameter_file = sys.argv[3]
    scenario_arg = sys.argv[4] if len(sys.argv) > 4 else ""

    main(data_path, output_path, parameter_file, scenario_arg)