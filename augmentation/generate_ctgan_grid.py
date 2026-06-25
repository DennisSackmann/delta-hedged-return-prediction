"""
CTGAN generator + (N, r) grid generation for the augmentation study (FDS).

CTGAN counterpart to generate_copula_grid.py. It uses the exact same pipeline (plausibility
filter, returns reconstruction + guards, master pool, nesting, grid naming) and only swaps the
generator for a CTGAN, so the comparison isolates the generator alone.

One CTGAN per window (trained on a fixed 200k stratified sample) is reused across the grid.
putcall_P is passed to CTGAN natively as a discrete column, so no manual call/put split is
needed; time stays continuous and is rounded/clipped on output.

Requires `pip install ctgan`. Writes the grid with the SAME naming (`n{N}_r{r}_window{w}.csv`);
use a SEPARATE --output_dir for the comparison so the two generators' files do not collide.

Usage:
    python generate_ctgan_grid.py --baseline_dir <dir> --output_dir <dir>
        --gen_dir <dir> [--anchors 10k 100k 1M] [--ratios 0 0.1 0.25 0.5 1.0]
        [--train_sample 200000] [--seed 42] [--windows 1 2] [--epochs 300]
"""

import argparse
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.utils import shuffle


# Columns modeled by the generator (train_cols).
GENERATOR_COLS = [
    "theta", "bid_size", "ask_size", "vega", "time", "delta", "implVol", "optspread",
    "rho", "P_cumulants_5", "underlyingprice", "P_mu", "P_cumulants_7", "P_moments_5",
    "gamma", "P_moments_1", "daystomaturity", "bolTod_RJV_7_5_annual",
    "bolTod_implCrashFearVol_20_annual", "bolTod_EQV_relTail_10", "bolTod_MRJI_10",
    "P_cumulants_sys_5", "bolTod_alpha_minus", "normalizedMoneyness", "P_cumulants_3",
    "riskfree", "P_moments_3", "bolTod_MLJI_10", "P_implQ_moments_5", "embedlev",
    "price", "putcall_P", "Return_Bucket",
]
CLASS_COL = "putcall_P"           # passed to CTGAN natively as a discrete column
DROP_FOR_GEN = ["Return_Bucket"]  # stratification only; not generated
TIME_COL = "time"                 # discrete; rounded/clipped on output

ANCHOR_SIZES = {"10k": 10_000, "100k": 100_000, "500k": 500_000,
                "1M": 1_000_000, "3M": 3_000_000, "all": None}

CAPITAL_FLOOR_Q = 0.005      # lower quantile for |price - delta*S|
RETURNS_LOW_Q = 0.001        # lower bound of allowed returns range
RETURNS_HIGH_Q = 0.999       # upper bound of allowed returns range
DT = 1.0 / 48.0              # one 30-minute interval (48 slots/day)
RISKFREE_INTERVALS = 3276.0  # intervals/year for carry scaling


def reconstruct_and_filter(df_syn, move_pool, cap_floor, ret_lo, ret_hi, rng):
    """Reconstruct the next state and delta-hedged return for already plausibility-filtered
    synthetic options; drop rows with too small a capital base or returns outside the real range."""
    out = df_syn.copy()
    n = len(out)
    if n == 0:
        return out

    # Draw real relative move and scale to the respective underlying.
    r_s = rng.choice(move_pool, size=n, replace=True)
    underlying = out["underlyingprice"].to_numpy()
    dS = underlying * r_s

    out["underlyingprice_nex"] = underlying + dS

    # Greeks-consistent next option price (delta*dS cancels in the returns formula).
    price = out["price"].to_numpy()
    delta = out["delta"].to_numpy()
    gamma = out["gamma"].to_numpy()
    theta = out["theta"].to_numpy()
    riskfree = out["riskfree"].to_numpy()

    price_nex = price + delta * dS + 0.5 * gamma * dS**2 + theta * DT
    price_nex = np.clip(price_nex, 0.0001, None)
    out["price_nex"] = price_nex

    out["delta_nex"] = delta + gamma * dS  # next delta (eval column only)

    capital = price - delta * underlying
    returns = (
        price_nex - price
        - delta * (out["underlyingprice_nex"].to_numpy() - underlying)
        - (riskfree / RISKFREE_INTERVALS) * capital
    ) / np.abs(capital)
    out["Returns"] = returns

    # Guards: drop tiny capital base and out-of-range returns.
    mask = (
        (np.abs(capital) >= cap_floor)
        & np.isfinite(returns)
        & (returns >= ret_lo)
        & (returns <= ret_hi)
    )
    return out[mask]


def build_real_move_and_bounds(real_df):
    """Derive move_pool (empirical relative 30-min underlying moves), cap_floor and the
    allowed returns range (ret_lo, ret_hi) from the real baseline data."""
    required = ["underlyingprice", "underlyingprice_nex", "price", "delta", "Returns"]
    missing = [c for c in required if c not in real_df.columns]
    if missing:
        raise ValueError(
            "Baseline is missing the following columns for move reconstruction: "
            + ", ".join(missing)
        )

    rel = real_df["underlyingprice_nex"].to_numpy() / real_df["underlyingprice"].to_numpy() - 1.0
    move_pool = rel[np.isfinite(rel)]
    if move_pool.size == 0:
        raise ValueError("No valid underlying move found in the baseline.")

    cap_real = np.abs(real_df["price"].to_numpy() - real_df["delta"].to_numpy() * real_df["underlyingprice"].to_numpy())
    cap_real = cap_real[np.isfinite(cap_real)]
    cap_floor = float(np.quantile(cap_real, CAPITAL_FLOOR_Q)) if cap_real.size else 0.0

    ret_real = real_df["Returns"].to_numpy()
    ret_real = ret_real[np.isfinite(ret_real)]
    ret_lo = float(np.quantile(ret_real, RETURNS_LOW_Q))
    ret_hi = float(np.quantile(ret_real, RETURNS_HIGH_Q))

    return move_pool, cap_floor, ret_lo, ret_hi


def financial_filter(df):
    """Keep only structurally valid options (constraints that hold ~100% in real data).
    'theta <= 0' is intentionally NOT enforced (~19% positive in real data)."""
    v = df[
        (df["price"] > 0)
        & (df["underlyingprice"] > 0)
        & (df["price"] < df["underlyingprice"])
        & (df["gamma"] >= 0)
        & (df["vega"] >= 0)
        & (df["daystomaturity"] >= 0)
    ]

    if CLASS_COL in v.columns:
        # Compute all masks on the same filtered v and apply in one step.
        call = v[CLASS_COL] == 0
        put = v[CLASS_COL] == 1
        delta = v["delta"]
        # call: delta in [0, 1.05]; put: delta in [-1.05, 0] (small sampling tolerance)
        bad_call = call & ((delta < 0) | (delta > 1.05))
        bad_put = put & ((delta > 0) | (delta < -1.05))
        v = v[~(bad_call | bad_put)]
    return v


def _lazy_ctgan():
    """Return the CTGAN class (compatible with newer and older ctgan versions)."""
    try:
        from ctgan import CTGAN
        return CTGAN
    except ImportError:
        from ctgan import CTGANSynthesizer
        return CTGANSynthesizer


def _set_seed(seed):
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


class CTGANGenerator:
    """One CTGAN per window. Exposes the same `sample(n, rng)` interface as the copula
    generator so `generate_pool` works unchanged. putcall_P is a discrete column."""

    def __init__(self, cont_cols, class_col=CLASS_COL, time_col=TIME_COL,
                 seed=42, epochs=300, batch_size=500):
        self.cont_cols = list(cont_cols)
        self.class_col = class_col
        self.time_col = time_col
        self.seed = seed
        self.epochs = epochs
        self.batch_size = batch_size
        self.model = None
        self.classes_ = None        
        self.class_probs_ = None
        self.time_bounds_ = None

    def fit(self, df):
        CTGAN = _lazy_ctgan()
        cols = self.cont_cols + [self.class_col]
        data = df[cols].copy()

        # Class shares for logging (CTGAN learns them itself).
        classes, counts = np.unique(data[self.class_col].to_numpy(), return_counts=True)
        self.classes_ = classes
        self.class_probs_ = counts / counts.sum()

        if self.time_col in self.cont_cols:
            t = data[self.time_col].to_numpy(dtype="float64")
            self.time_bounds_ = (int(np.nanmin(t)), int(np.nanmax(t)))

        _set_seed(self.seed)
        self.model = CTGAN(epochs=self.epochs, batch_size=self.batch_size, verbose=True)
        # putcall_P is the only discrete column; time stays continuous (rounded on sampling).
        self.model.fit(data, discrete_columns=[self.class_col])
        return self

    def sample(self, n, rng):
        _set_seed(int(rng.integers(0, 2**31 - 1)))
        out = self.model.sample(int(n))
        out = out[self.cont_cols + [self.class_col]].copy()

        if self.time_col in out.columns and self.time_bounds_ is not None:
            lo, hi = self.time_bounds_
            out[self.time_col] = out[self.time_col].round().clip(lo, hi)

        return out


def generate_pool(generator, n_target, seed, move_pool, cap_floor, ret_lo, ret_hi,
                  max_attempts=40):
    rng = np.random.default_rng(seed)
    chunks, have, attempts = [], 0, 0

    while have < n_target and attempts < max_attempts:
        batch = int((n_target - have) * 1.6) + 100
        raw = generator.sample(batch, rng)
        plausible = financial_filter(raw)
        clean = reconstruct_and_filter(plausible, move_pool, cap_floor, ret_lo, ret_hi, rng)
        if len(clean):
            chunks.append(clean)
            have += len(clean)
        attempts += 1

    if attempts >= max_attempts and have < n_target:
        print(f"    [WARNING] target size {n_target:,} not reached ({have:,}). "
              f"Filter/reject rate very high.")
    if not chunks:
        return pd.DataFrame()

    pool = pd.concat(chunks, ignore_index=True)
    pool = shuffle(pool, random_state=seed).reset_index(drop=True)
    return pool.iloc[:n_target].reset_index(drop=True)


def finalize_synthetic_columns(syn_df):
    """Set the remaining eval/metadata columns (as in train_ctgan)."""
    syn_df = syn_df.copy()
    syn_df["optspread_nex"] = syn_df["optspread"]
    syn_df["undspread_nex"] = 0.02
    syn_df["instrumentid"] = "USOPT0011156D1"
    syn_df["loctimestamp"] = "2000-01-01"
    return syn_df


def stratified_sample(df, n, by="Return_Bucket", seed=42):
    if by in df.columns and df[by].nunique() > 1:
        k = df[by].nunique()
        per = max(1, n // k)
        out = (df.groupby(by, group_keys=False)
                 .apply(lambda g: g.sample(min(len(g), per), random_state=seed)))
        return shuffle(out, random_state=seed).reset_index(drop=True)
    return df.sample(min(len(df), n), random_state=seed).reset_index(drop=True)


def ratio_label(r):
    return f"r{r:g}"


def process_window(window, baseline_dir, output_dir, gen_dir, anchors, ratios,
                   train_sample, seed, epochs):
    wname = f"window{window}"
    print(f"\n{'=' * 64}\n  {wname}  (CTGAN, epochs={epochs})\n{'=' * 64}")

    ref_path = os.path.join(baseline_dir, f"baseline_all_{wname}.csv")
    if not os.path.isfile(ref_path):
        # Fallback to the largest available anchor.
        for cand in ["3M", "1M", "500k", "100k", "10k"]:
            p = os.path.join(baseline_dir, f"baseline_{cand}_{wname}.csv")
            if os.path.isfile(p):
                ref_path = p
                break
    print(f"  Reference for generator training: {os.path.basename(ref_path)}")
    ref_full = pd.read_csv(ref_path)
    ref = stratified_sample(ref_full, train_sample, by="Return_Bucket", seed=seed)
    print(f"  Training sample: {len(ref):,} rows")

    cont_cols = [c for c in GENERATOR_COLS if c not in (CLASS_COL, *DROP_FOR_GEN)]
    gen = CTGANGenerator(cont_cols=cont_cols, seed=seed, epochs=epochs).fit(ref)
    print(f"  CTGAN trained (classes: {list(gen.classes_)}, "
          f"shares: {np.round(gen.class_probs_, 3).tolist()})")

    move_pool, cap_floor, ret_lo, ret_hi = build_real_move_and_bounds(ref)

    # Resolve anchor sizes.
    anchor_counts = {}
    for a in anchors:
        cnt = ANCHOR_SIZES.get(a)
        if cnt is None:  # 'all'
            bp = os.path.join(baseline_dir, f"baseline_{a}_{wname}.csv")
            cnt = sum(1 for _ in open(bp)) - 1 if os.path.isfile(bp) else len(ref_full)
        anchor_counts[a] = cnt

    # Master pool: largest synthetic count needed across the whole grid.
    max_S = int(max(round(r * anchor_counts[a]) for a in anchors for r in ratios))
    print(f"  Generating master synthetic pool: {max_S:,} rows ...")
    master = generate_pool(gen, max_S, seed, move_pool, cap_floor, ret_lo, ret_hi)
    master = finalize_synthetic_columns(master)
    print(f"  Master pool generated: {len(master):,} rows")

    os.makedirs(gen_dir, exist_ok=True)
    bundle_path = os.path.join(gen_dir, f"ctgan_{wname}.pkl")
    try:
        joblib.dump({"generator": gen, "move_pool": move_pool, "cap_floor": cap_floor,
                     "ret_lo": ret_lo, "ret_hi": ret_hi}, bundle_path)
        print(f"  Generator saved: {bundle_path}")
    except Exception as exc:
        print(f"  [note] generator bundle could not be saved via joblib "
              f"({exc}). Use CTGAN's own model.save(...) if needed.")

    os.makedirs(output_dir, exist_ok=True)
    for a in anchors:
        base_path = os.path.join(baseline_dir, f"baseline_{a}_{wname}.csv")
        if not os.path.isfile(base_path):
            print(f"  [skip] baseline missing: {base_path}")
            continue
        real_df = pd.read_csv(base_path)
        if "Return_Bucket" in real_df.columns:
            real_df = real_df.drop(columns=["Return_Bucket"])
        N = anchor_counts[a]

        for r in ratios:
            S = int(round(r * N))
            if S > len(master):
                print(f"  [WARNING] {a} r={r}: need {S:,} synth., pool only has {len(master):,}.")
                S = len(master)

            if S > 0:
                syn = master.iloc[:S].reindex(columns=real_df.columns)
                combined = pd.concat([real_df, syn], ignore_index=True)
            else:
                combined = real_df.copy()

            combined = shuffle(combined, random_state=seed).reset_index(drop=True)
            if "time" in combined.columns:
                combined["time"] = combined["time"].astype(np.int32)

            out_name = f"n{a}_{ratio_label(r)}_{wname}.csv"
            combined.to_csv(os.path.join(output_dir, out_name), index=False)
            print(f"    -> {out_name}: {len(combined):,} rows ({N:,} real + {S:,} synth.)")


def main():
    parser = argparse.ArgumentParser(description="CTGAN generator + (N,r) grid.")
    parser.add_argument("--baseline_dir", required=True, help="folder with baseline_*.csv")
    parser.add_argument("--output_dir", required=True, help="output folder (SEPARATE from the copula generator!)")
    parser.add_argument("--gen_dir", required=True, help="folder to store the generators")
    parser.add_argument("--anchors", nargs="+", default=["10k", "100k", "1M"])
    parser.add_argument("--ratios", nargs="+", type=float, default=[0.0, 0.1, 0.25, 0.5, 1.0])
    parser.add_argument("--train_sample", type=int, default=200_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--windows", nargs="+", type=int, default=[1, 2])
    parser.add_argument("--epochs", type=int, default=300, help="CTGAN training epochs")
    args = parser.parse_args()

    for w in args.windows:
        process_window(w, args.baseline_dir, args.output_dir, args.gen_dir,
                       args.anchors, args.ratios, args.train_sample, args.seed, args.epochs)

    print("\n[done]")


if __name__ == "__main__":
    main()