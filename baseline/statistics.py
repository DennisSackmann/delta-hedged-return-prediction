"""
Computes descriptive summary statistics for the summary table.
For each rolling window it produces the panels All / Train / Val / Test and saves
the result as a CSV in long format.

Usage:
    python summary_stats.py <data_path> <output_csv_path>
"""
import sys

import numpy as np
import pandas as pd
from scipy.stats import jarque_bera


def preprocess(data_path: str):
    dfs = []
    for i in range(1, 13):
        df = pd.read_csv(f"{data_path}/data_month_{i}.csv")
        df = df.drop(columns=["loctimestamp", "instrumentid", "price_nex",
                              "underlyingprice_nex", "optspread_nex",
                              "undspread_nex", "delta_nex"], errors="ignore")

        float_cols = df.select_dtypes(include=["float"]).columns
        df[float_cols] = df[float_cols].astype(np.float32)

        int_cols = df.select_dtypes(include=["int"]).columns
        df[int_cols] = df[int_cols].astype(np.int32)

        dfs.append(df)
    return dfs


# Relevant columns for the panels. 'time' replaces the 'Spread' from the master's thesis.
FEATURES = ["Returns", "daystomaturity", "normalizedMoneyness", "delta", "implVol", "time"]

# These quantities are reported in percent (x100).
PERCENT_FEATURES = ["Returns"]

# Window definition via month numbers (inclusive). dfs[0] = month 1.
#   Window 1: Train Jan-Jun, Val Jul-Aug, Test Sep-Oct  -> All Jan-Oct
#   Window 2: Train Jan-Aug, Val Sep-Oct, Test Nov-Dec  -> All Jan-Dec
WINDOWS = {
    1: {"All": (1, 10), "Train": (1, 6), "Val": (7, 8), "Test": (9, 10)},
    2: {"All": (1, 12), "Train": (1, 8), "Val": (9, 10), "Test": (11, 12)},
}


def concat_months(dfs, start, end):
    """Combines the months [start, end] (inclusive, 1-based) into a single DataFrame."""
    return pd.concat(dfs[start - 1:end], ignore_index=True)


def compute_stats(series: pd.Series, is_return: bool):
    """Computes mean, SD, min, max, skew, kurt for a column.
    The Jarque-Bera p-value (in %) is computed only for the delta-hedged returns."""
    s = pd.to_numeric(series, errors="coerce").dropna().astype(float)

    if is_return:
        s = s * 100.0  # in percent

    stats = {
        "mean": s.mean(),
        "sd": s.std(),
        "min": s.min(),
        "max": s.max(),
        "skew": s.skew(),
        "kurt": s.kurtosis(),  # pandas: excess kurtosis (normal distribution = 0)
        "jb": np.nan,
    }

    if is_return:
        res = jarque_bera(s)
        jb_p = res.pvalue if hasattr(res, "pvalue") else res[1]
        stats["jb"] = jb_p * 100.0  # p-value in percent

    return stats


def main(data_path: str, output_csv_path: str):
    print("Loading data...")
    dfs = preprocess(data_path)

    rows = []
    for window, panels in WINDOWS.items():
        for panel_name, (start, end) in panels.items():
            df_panel = concat_months(dfs, start, end)
            for feat in FEATURES:
                if feat not in df_panel.columns:
                    print(f"  ! Column '{feat}' missing - skipped (window {window}, {panel_name}).")
                    continue
                st = compute_stats(df_panel[feat], is_return=(feat in PERCENT_FEATURES))
                rows.append({"window": window, "panel": panel_name, "feature": feat, **st})

    out = pd.DataFrame(rows, columns=["window", "panel", "feature",
                                      "mean", "sd", "min", "max", "skew", "kurt", "jb"])
    out.to_csv(output_csv_path, index=False)
    print(f"Summary statistics saved: {output_csv_path}")
    print(out.to_string(index=False))


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python summary_stats.py <data_path> <output_csv_path>")
        sys.exit(1)
    main(sys.argv[1], sys.argv[2])