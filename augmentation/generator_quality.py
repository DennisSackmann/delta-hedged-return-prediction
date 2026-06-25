"""
Synthetic-quality check for the copula and CTGAN generators (FDS).

There is one generator per window (`{prefix}_window{w}.pkl`), stored as a joblib bundle
{"generator", "move_pool", "cap_floor", "ret_lo", "ret_hi"}. Synthetic data is produced via
the same pipeline as during generation (generate_pool: sampling -> filter -> returns
reconstruction + guards).

Two complementary quality measures per window:
  1. Detector AUC (real vs. synthetic) + top "tell" features. ~0.5 = indistinguishable (good),
     ~1.0 = trivially separable (bad).
  2. TSTR vs. TRTR: train-on-synthetic vs. train-on-real, test on real (real months 9-12) at
     equal training size. The gap (TRTR-TSTR) measures whether the synthetic data preserves the
     predictive structure.

Usage:
    python synthetic_quality_check.py --baseline_dir <dir> --gen_dir <dir>
        --data_dir <dir> --output_dir <dir> [--gen_prefix copula]
        [--n_synth 50000] [--seed 42] [--windows 1 2]

    gen_prefix: 'copula', 'sdvcopula' (SDV variant) or 'ctgan'.
"""

import argparse
import os

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

# Module imports are needed so joblib.load can map the pickled generator objects to their classes.
import generate_copula_grid  # noqa: F401  (provides GaussianCopulaGenerator)
from generate_copula_grid import generate_pool as copula_generate_pool

try:
    import generate_sdv_copula_grid  # noqa: F401  (provides SDVCopulaGenerator)
except Exception:
    pass

try:
    import generate_ctgan_grid  # provides CTGANGenerator for ctgan bundles
except Exception:
    pass


FEATURES = [
    "daystomaturity", "underlyingprice", "implVol", "riskfree", "delta", "gamma",
    "rho", "theta", "vega", "normalizedMoneyness", "time", "bid_size", "ask_size",
    "embedlev", "optspread", "bolTod_alpha_minus", "bolTod_RJV_7_5_annual",
    "bolTod_MLJI_10", "bolTod_MRJI_10", "bolTod_implCrashFearVol_20_annual",
    "bolTod_EQV_relTail_10", "P_implQ_moments_5", "P_mu", "P_moments_1",
    "P_moments_3", "P_moments_5", "P_cumulants_3", "P_cumulants_5",
    "P_cumulants_7", "P_cumulants_sys_5",
]
TARGET = "Returns"
WINDOWS = [1, 2]

# Preferred real reference for detector/TRTR (large enough, not too heavy to load).
REAL_REF_PREFERENCE = ["500k", "1M", "100k", "3M", "all", "10k"]


# Metrics (consistent with prediction.py).
def standard_oos_r2(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum(y_true ** 2)
    return np.nan if ss_tot == 0 else 1 - ss_res / ss_tot


def cross_sectional_oos_r2(df):
    numerator = 0.0
    denominator = 0.0
    for _, group in df.groupby(["loctimestamp", "time"]):
        if len(group) < 2:
            continue
        r = group["y_true"].values
        r_hat = group["y_pred"].values
        numerator += (((r - r.mean()) - (r_hat - r_hat.mean())) ** 2).sum()
        denominator += ((r - r.mean()) ** 2).sum()
    return np.nan if denominator == 0 else 1 - (numerator / denominator)


def load_bundle(path):
    return joblib.load(path)


def generate_synthetic(bundle, n_synth, seed, gen_prefix):
    """Generate synthetic rows via the generator's pipeline (sampling -> filter -> returns
    reconstruction + guards)."""
    if gen_prefix == "ctgan":
        try:
            return generate_ctgan_grid.generate_pool(
                bundle["generator"], n_synth, seed,
                bundle["move_pool"], bundle["cap_floor"], bundle["ret_lo"], bundle["ret_hi"],
            )
        except NameError:
            raise ImportError(
                "Error: 'generate_ctgan_grid.py' could not be found or imported. "
                "Please make sure the file is in the same directory."
            )
    else:
        return copula_generate_pool(
            bundle["generator"], n_synth, seed,
            bundle["move_pool"], bundle["cap_floor"], bundle["ret_lo"], bundle["ret_hi"],
        )


def detector_check(real_df, syn_df, seed, top_k=5):
    cols = FEATURES + [TARGET]
    n = min(len(real_df), len(syn_df))
    if n < 50:
        return np.nan, []

    real_x = real_df[cols].sample(n=n, random_state=seed).reset_index(drop=True)
    syn_x = syn_df[cols].sample(n=n, random_state=seed).reset_index(drop=True)

    X = pd.concat([real_x, syn_x], ignore_index=True)
    y = np.concatenate([np.zeros(n), np.ones(n)])  # 0 = real, 1 = synthetic

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.3, random_state=seed, stratify=y
    )
    clf = lgb.LGBMClassifier(
        n_estimators=300, num_leaves=31, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, n_jobs=-1,
        random_state=seed, verbose=-1, importance_type="gain",
    )
    clf.fit(X_tr, y_tr)
    auc = roc_auc_score(y_te, clf.predict_proba(X_te)[:, 1])

    importances = np.asarray(clf.feature_importances_, dtype="float64")
    total = importances.sum()
    shares = importances / total if total > 0 else importances
    order = np.argsort(shares)[::-1][:top_k]
    tells = [(cols[i], float(shares[i])) for i in order]
    return float(auc), tells


def _fit_predict(train_X, train_y, test_X, seed):
    reg = lgb.LGBMRegressor(
        n_estimators=300, num_leaves=31, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, n_jobs=-1,
        random_state=seed, verbose=-1,
    )
    reg.fit(train_X, train_y)
    return reg.predict(test_X)


def tstr_trtr_check(real_df, syn_df, test_df, seed, n_train):
    test_X = test_df[FEATURES]
    test_y = test_df[TARGET].to_numpy()

    def metrics(pred):
        d = pd.DataFrame({
            "y_true": test_y, "y_pred": pred,
            "loctimestamp": test_df["loctimestamp"].values,
            "time": test_df["time"].values,
        })
        return standard_oos_r2(test_y, pred), cross_sectional_oos_r2(d)

    n_real = min(n_train, len(real_df))
    real_train = real_df.sample(n=n_real, random_state=seed)
    trtr_oos, trtr_sx = metrics(_fit_predict(real_train[FEATURES], real_train[TARGET], test_X, seed))
    tstr_oos, tstr_sx = metrics(_fit_predict(syn_df[FEATURES], syn_df[TARGET], test_X, seed))
    return trtr_oos, tstr_oos, trtr_sx, tstr_sx


def load_test_windows(data_dir):
    usecols = list(dict.fromkeys(FEATURES + [TARGET, "loctimestamp", "time"]))
    months = {1: [9, 10], 2: [11, 12]}
    test = {}
    for window, ms in months.items():
        parts = []
        for m in ms:
            path = os.path.join(data_dir, f"data_month_{m}.csv")
            if not os.path.isfile(path):
                raise FileNotFoundError(f"Test file not found: {path}")
            header = pd.read_csv(path, nrows=0).columns.tolist()
            missing = [c for c in usecols if c not in header]
            if missing:
                raise ValueError(f"Columns missing in {path}: {', '.join(missing)}")
            df = pd.read_csv(path, usecols=usecols)
            num = df.select_dtypes(include=["number"]).columns
            df[num] = df[num].astype(np.float32)
            parts.append(df)
        test[window] = pd.concat(parts, ignore_index=True)
    return test


def load_real_reference(baseline_dir, window):
    """Load a real baseline as reference for detector/TRTR (first matching size from
    REAL_REF_PREFERENCE)."""
    for size in REAL_REF_PREFERENCE:
        path = os.path.join(baseline_dir, f"baseline_{size}_window{window}.csv")
        if os.path.isfile(path):
            return pd.read_csv(path), size
    raise FileNotFoundError(f"No baseline for window{window} found in {baseline_dir}.")


def run_window(window, baseline_dir, gen_dir, gen_prefix, test_df, n_synth, seed):
    bundle_path = os.path.join(gen_dir, f"{gen_prefix}_window{window}.pkl")
    if not os.path.isfile(bundle_path):
        print(f"  [skip] generator not found: {bundle_path}")
        return None

    print(f"\n--- window{window}  ({gen_prefix}) ---")
    bundle = load_bundle(bundle_path)

    syn_df = generate_synthetic(bundle, n_synth, seed, gen_prefix)
    print(f"  synthetic rows generated: {len(syn_df):,} (target {n_synth:,})")

    real_df, ref_size = load_real_reference(baseline_dir, window)
    print(f"  real reference: baseline_{ref_size}_window{window} ({len(real_df):,} rows)")

    auc, tells = detector_check(real_df, syn_df, seed)
    trtr_oos, tstr_oos, trtr_sx, tstr_sx = tstr_trtr_check(
        real_df, syn_df, test_df, seed, n_train=len(syn_df)
    )

    tell_str = ", ".join(f"{f}({s:.0%})" for f, s in tells[:3])
    print(f"  detector AUC = {auc:.3f}   top tells: {tell_str}")
    print(f"  TRTR r2_oos={trtr_oos:+.4f}  TSTR r2_oos={tstr_oos:+.4f}  gap={trtr_oos - tstr_oos:+.4f}")
    print(f"  TRTR r2_sx ={trtr_sx:+.4f}  TSTR r2_sx ={tstr_sx:+.4f}  gap={trtr_sx - tstr_sx:+.4f}")

    return {
        "generator": gen_prefix,
        "window": window,
        "n_synth": len(syn_df),
        "real_ref": ref_size,
        "detector_auc": round(auc, 4),
        "top_tells": tell_str,
        "trtr_r2_oos": round(trtr_oos, 5), "tstr_r2_oos": round(tstr_oos, 5),
        "gap_oos": round(trtr_oos - tstr_oos, 5),
        "trtr_r2_sx": round(trtr_sx, 5), "tstr_r2_sx": round(tstr_sx, 5),
        "gap_sx": round(trtr_sx - tstr_sx, 5),
    }


def main():
    parser = argparse.ArgumentParser(description="Synthetic-quality check (copula and CTGAN generators).")
    parser.add_argument("--baseline_dir", required=True, help="folder with baseline_*.csv")
    parser.add_argument("--gen_dir", required=True, help="folder with the generators ({prefix}_window{w}.pkl)")
    parser.add_argument("--data_dir", required=True, help="folder with the test data data_month_9..12.csv")
    parser.add_argument("--output_dir", required=True, help="output folder for the result CSV")
    parser.add_argument("--gen_prefix", default="copula", help="'copula', 'sdvcopula' or 'ctgan'")
    parser.add_argument("--n_synth", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--windows", nargs="+", type=int, default=WINDOWS)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    test_windows = load_test_windows(args.data_dir)

    rows = []
    for w in args.windows:
        row = run_window(w, args.baseline_dir, args.gen_dir, args.gen_prefix,
                         test_windows[w], args.n_synth, args.seed)
        if row is not None:
            rows.append(row)

    if not rows:
        print(f"No generators with prefix '{args.gen_prefix}' found in {args.gen_dir}.")
        return

    summary = pd.DataFrame(rows)
    out_path = os.path.join(args.output_dir, f"synthetic_quality_{args.gen_prefix}.csv")
    summary.to_csv(out_path, index=False)
    print(f"\nSaved: {out_path}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()