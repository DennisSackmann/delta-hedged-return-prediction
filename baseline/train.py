"""
Hyperparameter tuning + training of the FDS base models via Ray Tune.

For each model family (linear, tree, neural net) two rolling windows are tuned with Optuna; the
five best trials per window are saved as the ensemble members for that window (plus the fitted
scaler for the families that need scaled inputs).

Usage:
    python train.py <model_name> <data_path> <output_path>
"""

import copy
import os
import random
import sys
import tempfile
import time

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import ray
import torch
import torch.nn as nn
from ray.air import session
from ray.train import Checkpoint
from ray.tune.integration.lightgbm import TuneReportCheckpointCallback
from ray.tune.search.optuna import OptunaSearch
from ray import tune
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, Ridge, SGDRegressor
from sklearn.metrics import mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch.optim import Adam
from torch.utils.data import DataLoader, TensorDataset

from config import Config
from models import FFN

# Ensure reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
os.environ["PYTHONHASHSEED"] = str(SEED)

# Model families, each with its own tuning routine below.
LINEAR_TUNING = ["Lasso", "Ridge", "ElasticNet", "PLS", "PCR"]
TREE_TUNING = ["RF", "GBR", "Dart"]
NN_TUNING = ["FFN"]


def preprocess(data_path: str):
    dfs = []
    for i in range(1, 13):
        df = pd.read_csv(f"{data_path}/data_month_{i}.csv")
        df = df.drop(
            columns=[
                "loctimestamp", "instrumentid", "price_nex",
                "underlyingprice_nex", "optspread_nex", "undspread_nex",
                "delta_nex",
            ],
            errors="ignore",
        )

        float_cols = df.select_dtypes(include=["float"]).columns
        df[float_cols] = df[float_cols].astype(np.float32)

        int_cols = df.select_dtypes(include=["int"]).columns
        df[int_cols] = df[int_cols].astype(np.int32)

        dfs.append(df)
    return dfs


def main(model_name, data_path, output_path):
    dfs = preprocess(data_path)

    # Two rolling windows: (train months, validation months) as indices into dfs (months 1-12).
    windows = [
        (range(0, 6), range(6, 8)),
        (range(0, 8), range(8, 10)),
    ]

    for step, (train_idx, val_idx) in enumerate(windows, 1):
        X_train = pd.concat([dfs[i] for i in train_idx])
        X_val = pd.concat([dfs[i] for i in val_idx])

        y_train = X_train["Returns"]
        y_val = X_val["Returns"]
        X_train = X_train.drop(columns=["Returns"])
        X_val = X_val.drop(columns=["Returns"])

        # Dispatch to the tuning routine matching the model family.
        if model_name in LINEAR_TUNING:
            linear_tuning(X_train, y_train, X_val, y_val, output_path, model_name, step)
        elif model_name in TREE_TUNING:
            tree_tuning(X_train, y_train, X_val, y_val, output_path, model_name, step)
        elif model_name in NN_TUNING:
            nn_tuning(X_train, y_train, X_val, y_val, output_path, model_name, step)


def linear_tuning(X_train, y_train, X_val, y_val, output_path, model_name, step):
    # Linear models need standardized inputs; the scaler is fit on train only.
    scaler = StandardScaler()
    X_train = pd.DataFrame(
        scaler.fit_transform(X_train),
        columns=X_train.columns,
    )
    X_val = pd.DataFrame(
        scaler.transform(X_val),
        columns=X_train.columns,
    )

    config, num_samples = Config.get_config(model_name)

    # Cheap CPU trials: run several in parallel, leaving some CPUs for Ray overhead (cap at 5).
    n_cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", 24))

    ray_overhead_cpus = 2
    cpus_per_trial = 4
    max_concurrent_trials = min(
        (n_cpus - ray_overhead_cpus) // cpus_per_trial,
        5,
    )

    # Restart Ray fresh for this model/window.
    ray.shutdown()
    time.sleep(5)
    ray.init(
        num_cpus=n_cpus,
        ignore_reinit_error=True,
    )

    # Put the data in the object store once so all trials share it.
    X_train_ref = ray.put(X_train)
    y_train_ref = ray.put(y_train)
    X_val_ref = ray.put(X_val)
    y_val_ref = ray.put(y_val)

    search_alg = OptunaSearch(
        metric="loss",
        mode="min",
        seed=SEED,
    )

    tuner = tune.Tuner(
        tune.with_resources(
            tune.with_parameters(
                run_linear_tuning,
                model_name=model_name,
                X_train=X_train_ref,
                y_train=y_train_ref,
                X_val=X_val_ref,
                y_val=y_val_ref,
            ),
            resources={"cpu": cpus_per_trial},
        ),
        tune_config=tune.TuneConfig(
            metric="loss",
            mode="min",
            num_samples=num_samples,
            search_alg=search_alg,
            max_concurrent_trials=max_concurrent_trials,
        ),
        param_space=config,
    )

    results = tuner.fit()

    # Errored trials have no "loss"; give them inf so they sort last.
    all_results = list(results)
    for el in all_results:
        if "loss" not in el.metrics:
            el.metrics["loss"] = float("inf")
    sorted_results = sorted(all_results, key=lambda r: r.metrics["loss"])

    dir_path = f"{output_path}/{model_name.lower()}"
    os.makedirs(dir_path, exist_ok=True)

    # Persist the 5 best trials as this window's ensemble members.
    for i in range(5):
        with sorted_results[i].checkpoint.as_directory() as checkpoint_dir:
            model = joblib.load(os.path.join(checkpoint_dir, "model.pkl"))
            model_path = f"{dir_path}/{model_name.lower()}_{step}_{i}.pkl"
            joblib.dump(model, model_path)

    print(f"[WINDOW {step}] Top 5 models for {model_name} saved.")

    # Save the scaler too; prediction must reuse the exact training scaling.
    scaler_path = f"{dir_path}/{model_name.lower()}_{step}_scaler.pkl"
    joblib.dump(scaler, scaler_path)


def tree_tuning(X_train, y_train, X_val, y_val, output_path, model_name, step):
    config, num_samples = Config.get_config(model_name)

    # Tree trials are memory-heavy: a single trial uses the whole CPU budget, no GPU.
    ray_overhead_cpus = 2
    total_num_cpu = int(os.environ.get("SLURM_CPUS_PER_TASK", 23))
    num_cpu = total_num_cpu - ray_overhead_cpus
    num_gpu = 0

    # Restart Ray fresh for this model/window.
    ray.shutdown()
    time.sleep(5)
    ray.init(
        num_cpus=num_cpu,
        num_gpus=num_gpu,
    )

    X_train = ray.put(X_train)
    y_train = ray.put(y_train)
    X_val = ray.put(X_val)
    y_val = ray.put(y_val)

    search_alg = OptunaSearch(
        metric="loss",
        mode="min",
        seed=SEED,
    )

    tuner = tune.Tuner(
        tune.with_resources(
            tune.with_parameters(
                run_tree_tuning,
                model_name=model_name,
                X_train=X_train,
                y_train=y_train,
                X_val=X_val,
                y_val=y_val,
            ),
            resources={"cpu": num_cpu, "gpu": num_gpu},
        ),
        tune_config=tune.TuneConfig(
            metric="loss",
            mode="min",
            search_alg=search_alg,
            num_samples=num_samples,
            max_concurrent_trials=1,
        ),
        param_space=config,
    )

    results = tuner.fit()

    # Errored trials have no "loss"; give them inf so they sort last.
    all_results = list(results)
    for el in all_results:
        if "loss" not in el.metrics:
            el.metrics["loss"] = float("inf")
    sorted_results = sorted(all_results, key=lambda r: r.metrics["loss"])

    dir_path = f"{output_path}/{model_name.lower()}"
    os.makedirs(dir_path, exist_ok=True)

    # Persist the 5 best trials as this window's ensemble members.
    for i in range(5):
        with sorted_results[i].checkpoint.as_directory() as checkpoint_dir:
            model = lgb.Booster(model_file=os.path.join(checkpoint_dir, "model.txt"))
            model_path = f"{dir_path}/{model_name.lower()}_{step}_{i}.pkl"
            joblib.dump(model, model_path)

    print(f"[WINDOW {step}] Top 5 models for {model_name} saved.")


def nn_tuning(X_train, y_train, X_val, y_val, output_path, model_name, step):
    # The FFN needs standardized inputs; the scaler is fit on train only.
    scaler = StandardScaler()
    X_train = pd.DataFrame(
        scaler.fit_transform(X_train),
        columns=X_train.columns,
    )
    X_val = pd.DataFrame(
        scaler.transform(X_val),
        columns=X_train.columns,
    )

    X_train = torch.from_numpy(X_train.to_numpy()).float()
    X_val = torch.from_numpy(X_val.to_numpy()).float()
    y_train = torch.from_numpy(y_train.to_numpy()).float()
    y_val = torch.from_numpy(y_val.to_numpy()).float()

    config, num_samples = Config.get_config(model_name)

    # GPU trials: one trial at a time, with a fractional GPU share per trial.
    ray_overhead_cpus = 10
    max_concurrent_trials = 1
    total_num_cpu = int(os.environ.get("SLURM_CPUS_PER_TASK", 20))
    num_cpu = (total_num_cpu - ray_overhead_cpus) // max_concurrent_trials
    num_gpu = 1 / max_concurrent_trials

    # Restart Ray fresh for this model/window.
    ray.shutdown()
    time.sleep(5)
    ray.init(
        num_cpus=num_cpu,
        num_gpus=num_gpu,
    )

    X_train = ray.put(X_train)
    y_train = ray.put(y_train)
    X_val = ray.put(X_val)
    y_val = ray.put(y_val)

    search_alg = OptunaSearch(
        metric="loss",
        mode="min",
        seed=SEED,
    )

    tuner = tune.Tuner(
        tune.with_resources(
            tune.with_parameters(
                run_nn_tuning,
                model_name=model_name,
                X_train=X_train,
                y_train=y_train,
                X_val=X_val,
                y_val=y_val,
            ),
            resources={"cpu": num_cpu, "gpu": num_gpu},
        ),
        tune_config=tune.TuneConfig(
            metric="loss",
            mode="min",
            num_samples=num_samples,
            search_alg=search_alg,
            max_concurrent_trials=max_concurrent_trials,
        ),
        param_space=config,
    )

    results = tuner.fit()

    # Errored trials have no "loss"; give them inf so they sort last.
    all_results = list(results)
    for el in all_results:
        if "loss" not in el.metrics:
            el.metrics["loss"] = float("inf")
    sorted_results = sorted(all_results, key=lambda r: r.metrics["loss"])

    dir_path = f"{output_path}/{model_name.lower()}"
    os.makedirs(dir_path, exist_ok=True)

    # Persist the 5 best trials as this window's ensemble members.
    for i in range(5):
        with sorted_results[i].checkpoint.as_directory() as checkpoint_dir:
            model = torch.load(
                os.path.join(checkpoint_dir, "model.pt"),
                weights_only=False,
            )
            model_path = f"{dir_path}/{model_name.lower()}_{step}_{i}.pt"
            torch.save(model, model_path)

    # Save the scaler too; prediction must reuse the exact training scaling.
    scaler_path = f"{dir_path}/{model_name.lower()}_{step}_scaler.pkl"
    joblib.dump(scaler, scaler_path)

    print(f"[WINDOW {step}] Top 5 models for {model_name} saved.")


def run_linear_tuning(config, model_name: str, X_train: pd.DataFrame,
                      y_train: np.ndarray, X_val: pd.DataFrame,
                      y_val: np.ndarray):
    if model_name == "Lasso":
        model = SGDRegressor(
            penalty=config["penalty"],
            alpha=config["alpha"],
            learning_rate=config["learning_rate"],
            eta0=config["eta0"],
            max_iter=config["max_iter"],
            random_state=config["random_state"],
        )
    elif model_name == "Ridge":
        model = Ridge(alpha=config["alpha"], random_state=config["random_state"])
    elif model_name == "ElasticNet":
        model = SGDRegressor(
            penalty=config["penalty"],
            alpha=config["alpha"],
            learning_rate=config["learning_rate"],
            eta0=config["eta0"],
            max_iter=config["max_iter"],
            random_state=config["random_state"],
            l1_ratio=config["l1_ratio"],
        )
    elif model_name == "PCR":
        model = Pipeline([
            ("pca", PCA(n_components=config["n_components"], random_state=SEED)),
            ("lr", LinearRegression()),
        ])
    elif model_name == "PLS":
        model = PLSRegression(n_components=config["n_components"])

    model.fit(X_train, y_train)

    y_pred = model.predict(X_val)
    loss = mean_squared_error(y_val, y_pred)

    # Checkpoint the fitted model and report its validation loss back to Tune.
    with tempfile.TemporaryDirectory() as checkpoint_dir:
        model_path = os.path.join(checkpoint_dir, "model.pkl")
        joblib.dump(model, model_path)

        checkpoint = Checkpoint.from_directory(checkpoint_dir)
        session.report({"loss": float(loss)}, checkpoint=checkpoint)


def run_tree_tuning(config, model_name: str, X_train: pd.DataFrame,
                    y_train: np.ndarray, X_val: pd.DataFrame,
                    y_val: np.ndarray):
    # max_bin must match between the train and val Datasets; 63 keeps memory/speed in check.
    train_data = lgb.Dataset(X_train, label=y_train, params={"max_bin": 63})
    val_data = lgb.Dataset(
        X_val, label=y_val, params={"max_bin": 63}, reference=train_data
    )

    if model_name == "RF":
        lgbm_params = {
            "boosting_type": config["boosting_type"],
            "objective": config["objective"],
            "metric": config["metric"],
            "bagging_freq": config["bagging_freq"],
            "verbose": config["verbose"],
            "n_estimators": config["n_estimators"],
            "num_leaves": config["num_leaves"],
            "max_depth": config["max_depth"],
            "min_child_samples": config["min_child_samples"],
            "feature_fraction": config["feature_fraction"],
            "bagging_fraction": config["bagging_fraction"],
            "lambda_l1": config["lambda_l1"],
            "lambda_l2": config["lambda_l2"],
            "seed": config["seed"],
        }
    elif model_name == "GBR":
        lgbm_params = {
            "boosting_type": config["boosting_type"],
            "objective": config["objective"],
            "metric": config["metric"],
            "verbose": config["verbose"],
            "n_estimators": config["n_estimators"],
            "learning_rate": config["learning_rate"],
            "num_leaves": config["num_leaves"],
            "max_depth": config["max_depth"],
            "min_child_samples": config["min_child_samples"],
            "feature_fraction": config["feature_fraction"],
            "bagging_fraction": config["bagging_fraction"],
            "bagging_freq": config["bagging_freq"],
            "lambda_l1": config["lambda_l1"],
            "lambda_l2": config["lambda_l2"],
            "seed": config["seed"],
        }
    elif model_name == "Dart":
        lgbm_params = {
            "boosting_type": config["boosting_type"],
            "objective": config["objective"],
            "metric": config["metric"],
            "verbose": config["verbose"],
            "n_estimators": config["n_estimators"],
            "learning_rate": config["learning_rate"],
            "num_leaves": config["num_leaves"],
            "max_depth": config["max_depth"],
            "min_child_samples": config["min_child_samples"],
            "feature_fraction": config["feature_fraction"],
            "bagging_fraction": config["bagging_fraction"],
            "bagging_freq": config["bagging_freq"],
            "lambda_l1": config["lambda_l1"],
            "lambda_l2": config["lambda_l2"],
            "drop_rate": config["drop_rate"],
            "skip_drop": config["skip_drop"],
            "max_drop": config["max_drop"],
            "seed": config["seed"],
        }

    model = lgb.train(
        lgbm_params,
        train_data,
        valid_sets=[val_data],
        valid_names=["eval"],
        callbacks=[
            # Stop early on the val L2 and stream that metric + a checkpoint to Tune.
            lgb.early_stopping(stopping_rounds=25),
            TuneReportCheckpointCallback(
                {"loss": "eval-l2"},
                frequency=1,
                checkpoint_at_end=True,
            ),
        ],
    )

    y_pred = model.predict(X_val)
    loss = mean_squared_error(y_val, y_pred)

    with tempfile.TemporaryDirectory() as temp_checkpoint_dir:
        path = os.path.join(temp_checkpoint_dir, "model.txt")
        model.save_model(path)
        checkpoint = Checkpoint.from_directory(temp_checkpoint_dir)
        session.report({"loss": loss, "done": True}, checkpoint=checkpoint)


def run_nn_tuning(config, model_name: str, X_train: pd.DataFrame,
                  y_train: np.ndarray, X_val: pd.DataFrame,
                  y_val: np.ndarray):
    if not torch.cuda.is_available():
        raise ValueError("gpu not found")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device: gpu in use" if torch.cuda.is_available() else "device: cpu in use")

    train_loader = DataLoader(
        TensorDataset(X_train, y_train),
        batch_size=config["batch_size"],
        shuffle=True,
        drop_last=True,
        num_workers=4,
        pin_memory=False,
        persistent_workers=True,
    )

    val_loader = DataLoader(
        TensorDataset(X_val, y_val),
        batch_size=8192,
        shuffle=False,
        num_workers=4,
        pin_memory=False,
    )

    model = FFN(
        input_size=X_train.shape[1],
        n_layers=config["n_layers"],
        hidden_size=config["hidden_size"],
        activation=config["activation"],
        dropout_rate=config["dropout_rate"],
    ).to(device)


    optimizer = Adam(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"],
    )
    criterion = nn.MSELoss()

    scaler = torch.cuda.amp.GradScaler()  # mixed-precision training

    best_val_loss = float("inf")
    best_model_state = None
    patience = 5
    counter = 0

    for epoch in range(config["max_epochs"]):
        model.train()
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()

            with torch.cuda.amp.autocast():
                loss = criterion(model(X_batch), y_batch)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                with torch.cuda.amp.autocast():
                    preds = model(X_batch)
                val_loss += criterion(preds, y_batch).item() * X_batch.size(0)
        val_loss /= len(val_loader.dataset)
        torch.cuda.empty_cache()

        print(f"Epoch {epoch + 1} with loss: {val_loss}")

        # Count only a >0.1% relative improvement as progress; otherwise grow the patience counter.
        if val_loss < best_val_loss * 0.999:
            best_val_loss = val_loss
            best_model_state = copy.deepcopy(model.state_dict())
            counter = 0
        else:
            counter += 1

        if counter >= patience:
            print(f"Early stopping after epoch {epoch + 1}")
            break

    # Restore the best epoch's weights before checkpointing back to Tune.
    model.load_state_dict(best_model_state)
    with tempfile.TemporaryDirectory() as tmpdir:
        torch.save(model, os.path.join(tmpdir, "model.pt"))
        checkpoint = Checkpoint.from_directory(tmpdir)
        session.report({"loss": best_val_loss}, checkpoint=checkpoint)


if __name__ == "__main__":
    model_name = sys.argv[1]
    data_path = sys.argv[2]
    output_path = sys.argv[3]

    main(model_name, data_path, output_path)