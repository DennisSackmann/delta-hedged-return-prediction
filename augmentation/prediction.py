"""
Evaluating data augmentation part.

Usage:
    python prediction.py <data_path> <model_path> <output_path>
"""

import itertools
import os
import sys

import joblib
import numpy as np
import pandas as pd
import statsmodels.api as sm


# Equally weighted ensemble; all LightGBM boosters.
MODELS = ["rf", "gbr", "dart"]

# Two rolling windows, WINDOW_SIZE test months each.
N = 2
WINDOW_SIZE = 2

# Naming scheme from train.py: size x ratio (e.g. n10k_r0.25).
SIZES = ["10k", "100k", "1M"]
RATIOS = ["0", "0.1", "0.25", "0.5", "1"]
SCENARIOS = [f"n{size}_r{ratio}" for size in SIZES for ratio in RATIOS]

# Prediction features (top 30 SHAP features).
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

# Target column; becomes "y_true" in the output.
TARGET = "Returns"

# Extra columns kept in the predictions for later evaluations (instrumentid is dropped in load_data).
KEEP_COLS = [
    "loctimestamp",
    "time",
    "price_nex",
    "underlyingprice_nex",
    "optspread_nex",
    "undspread_nex",
    "delta_nex",
]


def load_data(data_path):
    """Load the original test data for months 9-12 (window1: 9-10, window2: 11-12);
    drop instrumentid and downcast numeric columns to float32."""
    dfs = []
    for i in range(9, 13):
        df = pd.read_csv(f"{data_path}/data_month_{i}.csv")
        df = df.drop(columns=["instrumentid"], errors="ignore")

        numeric_cols = df.select_dtypes(include=["number"]).columns
        df[numeric_cols] = df[numeric_cols].astype(np.float32)

        dfs.append(df)
    return dfs


def check_columns(dfs):
    """Ensure all required columns are present in the test data."""
    needed = [TARGET] + FEATURES + KEEP_COLS
    have = set(dfs[0].columns)
    missing = [c for c in needed if c not in have]
    if missing:
        raise ValueError(
            "The following columns are missing in the test data: " + ", ".join(missing)
        )


class ScenarioEnsemble:
    """RF/GBR/Dart ensemble for one scenario. One submodel per model type per window;
    the ensemble is the equally weighted mean of the three."""

    def __init__(self, model_path, scenario, output_path, dfs):
        self.model_path = model_path
        self.scenario = scenario
        self.model_name_str = scenario  # identifier for output/filenames
        self.output_path = output_path
        self.dfs = dfs

        # structure: {'rf': [booster_w1, booster_w2], 'gbr': [...], 'dart': [...]}
        self.sub_models = {}
        for model in MODELS:
            self.sub_models[model] = []
            for step in range(1, N + 1):
                path = f"{self.model_path}/{scenario}/{model}_window{step}.pkl"
                if not os.path.isfile(path):
                    raise FileNotFoundError(f"Model not found: {path}")
                self.sub_models[model].append(joblib.load(path))

    def predict(self):
        all_preds = []

        for i in range(N):
            start = i * WINDOW_SIZE
            end = start + WINDOW_SIZE
            df_windows = pd.concat(self.dfs[start:end], ignore_index=True)

            # keep extra columns + target for the output
            df_target = df_windows[[TARGET] + KEEP_COLS].copy()
            df_target = df_target.rename(columns={TARGET: "y_true"})

            # training features only, exact training order
            X = df_windows[FEATURES]

            # ensemble = equally weighted mean of the three models for this window
            ensemble_sum = np.zeros(len(df_windows))
            for model in MODELS:
                booster = self.sub_models[model][i]
                ensemble_sum += booster.predict(X)
            y_pred = ensemble_sum / len(MODELS)

            df_target["y_pred"] = y_pred
            df_target["rolling_window"] = i + 1
            all_preds.append(df_target)

        final_df = pd.concat(all_preds, ignore_index=True)

        out_dir = f"{self.output_path}/{self.model_name_str}"
        os.makedirs(out_dir, exist_ok=True)
        final_df.to_parquet(f"{out_dir}/{self.model_name_str}_prediction.parquet")

        return final_df

    def standard_oos_r2(self, df):
        ss_res = ((df["y_true"] - df["y_pred"]) ** 2).sum()
        ss_tot = (df["y_true"] ** 2).sum()
        return np.nan if ss_tot == 0 else 1 - ss_res / ss_tot

    def cross_sectional_oos_r2(self, df):
        numerator = 0.0
        denominator = 0.0

        for _, group in df.groupby(["loctimestamp", "time"]):
            if len(group) < 2:
                continue

            r = group["y_true"].values
            r_hat = group["y_pred"].values

            r_mean = r.mean()
            r_hat_mean = r_hat.mean()

            numerator += (((r - r_mean) - (r_hat - r_hat_mean)) ** 2).sum()
            denominator += ((r - r_mean) ** 2).sum()

        return np.nan if denominator == 0 else 1 - (numerator / denominator)

    def clark_west(self, df, lags=12):
        c = []
        for _, group in df.groupby(["loctimestamp", "time"]):
            if len(group) < 2:
                continue

            c_t = (
                (group["y_true"] ** 2)
                - ((group["y_true"] - group["y_pred"]) ** 2)
            ).mean()
            c.append(c_t)

        if len(c) < lags + 2:
            return float("nan"), float("nan")

        c = np.array(c)
        X = np.ones(len(c))
        res = sm.OLS(c, X).fit(cov_type="HAC", cov_kwds={"maxlags": lags})

        cw_stat = res.tvalues[0]
        p_value = res.pvalues[0] / 2  # one-sided test

        return round(cw_stat, 4), round(p_value, 4)

    def evaluate(self, df):
        cw_stat, cw_p = self.clark_west(df)

        results = {
            "model": self.model_name_str,
            "r2_oos": self.standard_oos_r2(df),
            "r2_sx": self.cross_sectional_oos_r2(df),
            "cw_stat": cw_stat,
            "cw_p": cw_p,
        }

        out_dir = f"{self.output_path}/{self.model_name_str}"
        os.makedirs(out_dir, exist_ok=True)
        pd.DataFrame([results]).to_csv(
            f"{out_dir}/evaluation_summary_{self.model_name_str}.csv",
            index=False,
        )

        return results


# Diebold-Mariano test (pairwise, cross-sectional, HAC).
def diebold_mariano(df_a: pd.DataFrame, df_b: pd.DataFrame, lags: int = 12):
    key_cols = ["loctimestamp", "time"]

    groups_a = df_a.groupby(key_cols)
    groups_b = df_b.groupby(key_cols)

    common_keys = set(groups_a.groups.keys()) & set(groups_b.groups.keys())

    d = []
    for key in sorted(common_keys):
        grp_a = groups_a.get_group(key)
        grp_b = groups_b.get_group(key)

        if len(grp_a) < 2 or len(grp_b) < 2:
            continue

        loss_a = ((grp_a["y_true"].values - grp_a["y_pred"].values) ** 2).mean()
        loss_b = ((grp_b["y_true"].values - grp_b["y_pred"].values) ** 2).mean()

        d.append(loss_a - loss_b)

    if len(d) < lags + 2:
        return float("nan"), float("nan")

    d = np.array(d)
    X = np.ones(len(d))
    res = sm.OLS(d, X).fit(cov_type="HAC", cov_kwds={"maxlags": lags})

    dm_stat = res.tvalues[0]
    p_two_sided = res.pvalues[0]

    return round(dm_stat, 4), round(p_two_sided, 4)


def run_all_diebold_mariano(predictions: dict, output_path: str, lags: int = 12):
    model_names = list(predictions.keys())
    rows = []

    for name_a, name_b in itertools.combinations(model_names, 2):
        dm_stat, p_val = diebold_mariano(predictions[name_a], predictions[name_b], lags=lags)

        rows.append({
            "model_a": name_a,
            "model_b": name_b,
            "dm_stat": dm_stat,
            "p_value_two_sided": p_val,
        })

        print(
            f"  DM test  {name_a:>20} vs {name_b:<20} | "
            f"stat = {dm_stat:+.4f}  p = {p_val:.4f}"
        )

    if not rows:
        print("No model pairs available for the DM test.")
        return None

    dm_df = pd.DataFrame(rows)
    os.makedirs(output_path, exist_ok=True)
    out_path = os.path.join(output_path, "diebold_mariano_results.csv")
    dm_df.to_csv(out_path, index=False)
    print(f"\nDM results saved: {out_path}")

    return dm_df


if __name__ == "__main__":
    if len(sys.argv) < 4:
        print(
            "Usage: python prediction.py <data_path> <model_path> <output_path>"
        )
        sys.exit(1)

    data_path = sys.argv[1]
    model_path = sys.argv[2]
    output_path = sys.argv[3]

    dfs = load_data(data_path)
    check_columns(dfs)

    # only evaluate scenarios that have a model folder
    scenarios = [s for s in SCENARIOS if os.path.isdir(os.path.join(model_path, s))]
    missing = [s for s in SCENARIOS if s not in scenarios]
    if missing:
        print(
            f"Note: no models for {len(missing)} scenario(s), "
            f"skipping: {', '.join(missing)}"
        )
    if not scenarios:
        print(f"No scenario model folders found under {model_path}.")
        sys.exit(1)

    os.makedirs(output_path, exist_ok=True)

    all_results = []        # evaluation dicts of all scenarios
    all_predictions = {}    # {scenario: DataFrame}

    for scenario in scenarios:
        print(f"\n{'=' * 60}")
        print(f"  Scenario: {scenario}  (ensemble: {', '.join(MODELS)})")
        print(f"{'=' * 60}")

        model = ScenarioEnsemble(
            model_path=model_path,
            scenario=scenario,
            output_path=output_path,
            dfs=dfs,
        )

        preds = model.predict()
        all_predictions[scenario] = preds

        eval_result = model.evaluate(preds)
        all_results.append(eval_result)
        print(eval_result)

    # combined evaluation summary across all scenarios
    summary_df = pd.DataFrame(all_results)
    summary_path = os.path.join(output_path, "evaluation_summary_all.csv")
    summary_df.to_csv(summary_path, index=False)
    print(f"\nFull evaluation saved: {summary_path}")
    print(summary_df.to_string(index=False))

    # Diebold-Mariano test (only meaningful with >= 2 scenarios).
    if len(all_predictions) >= 2:
        print(f"\n{'=' * 60}")
        print("  Diebold-Mariano tests")
        print(f"{'=' * 60}")
        run_all_diebold_mariano(all_predictions, output_path)