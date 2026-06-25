"""
This script computes the long-short portfolio performance for models and ensembles.
It uses existing predictions (.parquet files) from previous runs to save computation time.

Usage:
    python longshort_performance.py <data_path> <output_path> <model1,model2,[model1,model2]>

Example:
    python longshort_performance.py ./data ./output RF,GBR,[RF,GBR]
"""
import os
import sys

import numpy as np
import pandas as pd

WINDOW_SIZE = 2
PORTFOLIOS = 10  # 10 deciles


def load_raw_data(data_path):
    """Loads the original data (features, prices, spreads) required for the return."""
    dfs = []
    for i in range(9, 13):
        df = pd.read_csv(f"{data_path}/data_month_{i}.csv")
        df = df.drop(columns=["instrumentid"], errors="ignore")

        # Ensure that riskfree exists (fallback if not present in the dataset)
        if "riskfree" not in df.columns:
            df["riskfree"] = 0.0

        dfs.append(df)
    return pd.concat(dfs, ignore_index=True)


def parse_arg_list(arg_str):
    """Parses strings like 'RF,GBR,[RF,GBR]' into a list."""
    result = []
    current = ""
    in_bracket = False
    for char in arg_str:
        if char == "[":
            in_bracket = True
            current = ""
        elif char == "]":
            in_bracket = False
            if current.strip():
                result.append([x.strip() for x in current.split(",") if x.strip()])
            current = ""
        elif char == "," and not in_bracket:
            if current.strip():
                result.append(current.strip())
            current = ""
        else:
            current += char
    if current.strip():
        result.append(current.strip())
    return result


def compute_decile_table(df: pd.DataFrame):
    """
    Computes the decile table (Pred, Avg, SD, SR) for the rho=0 case
    as well as the portfolio decomposition table for the option metrics.
    Returns a tuple (performance_table, decomposition_table).
    """
    df = df.copy()

    # Identify call options
    if "cp_flag" in df.columns:
        df["Calls (%)"] = (df["cp_flag"] == "C") * 100
    elif "type" in df.columns:
        df["Calls (%)"] = (df["type"] == "C") * 100

    # Compute spread in %
    if "optspread" in df.columns and "price" in df.columns:
        df["Spread (%)"] = (df["optspread"] / df["price"]) * 100

    # Adjust Greeks to a 1% move of the underlying (x * S/100)
    if "underlyingprice" in df.columns:
        s_factor = df["underlyingprice"] / 100
        if "gamma" in df.columns:
            df["gamma (%)"] = df["gamma"] * s_factor
        if "vega" in df.columns:
            df["vega_adj"] = df["vega"] * s_factor
        if "theta" in df.columns:
            df["theta_adj"] = df["theta"] * s_factor

    # Map the target names to the actual DataFrame columns
    target_metrics = {
        "m": "m",
        "implVol": "implVol",
        "ttm": "daystomaturity",
        "Calls (%)": "Calls (%)",
        "ask_size": "ask_size",
        "bid_size": "bid_size",
        "Spread (%)": "Spread (%)",
        "delta": "delta",
        "gamma (%)": "gamma (%)",
        "vega": "vega",
        "theta": "theta",
    }

    # Keep only the metrics that actually exist in the DataFrame
    available_metrics = {name: col for name, col in target_metrics.items() if col in df.columns}

    decile_returns = {i: [] for i in range(PORTFOLIOS)}
    decile_preds = {i: [] for i in range(PORTFOLIOS)}
    all_groups = []  # Collects the DataFrames for the decomposition

    for _, group in df.groupby(["loctimestamp", "time"]):
        n = len(group)
        if n < PORTFOLIOS:
            continue

        group = group.sort_values(by="Prediction")

        # Same bucketing as in evaluate_portfolio
        ideal_size = round(n / PORTFOLIOS)
        buckets = [ideal_size] * PORTFOLIOS
        extra = sum(buckets) - n
        for i in range(1, PORTFOLIOS - 1):
            if extra == 0:
                break
            buckets[i] -= int(np.sign(extra))
            extra -= int(np.sign(extra))
        if extra != 0:
            buckets[PORTFOLIOS // 2] -= int(np.sign(extra))

        group = group.copy()
        group["subgroup"] = np.concatenate(
            [np.full(size, i) for i, size in enumerate(buckets)]
        )

        all_groups.append(group)

        for decile in range(PORTFOLIOS):
            sub = group[group["subgroup"] == decile]
            decile_returns[decile].append(sub["Returns"].mean())
            decile_preds[decile].append(sub["Prediction"].mean())

    labels = ["Lo"] + [str(i) for i in range(2, PORTFOLIOS)] + ["Hi"]
    rows = []
    for i, label in enumerate(labels):
        rets = np.array(decile_returns[i])
        preds = np.array(decile_preds[i])
        mean_ret = np.mean(rets)
        std_ret = np.std(rets)
        sr = (mean_ret / std_ret) * np.sqrt(252 * 13) if std_ret > 0 else 0.0
        rows.append({
            "Portfolio": label,
            "Pred": np.mean(preds),
            "Avg": mean_ret,
            "SD": std_ret,
            "SR": sr,
        })

    # H-L row (Hi minus Lo)
    hi_preds = np.array(decile_preds[PORTFOLIOS - 1])
    lo_preds = np.array(decile_preds[0])
    hl_preds = hi_preds - lo_preds
    mean_preds = np.mean(hl_preds)

    hi_rets = np.array(decile_returns[PORTFOLIOS - 1])
    lo_rets = np.array(decile_returns[0])
    hl_rets = hi_rets - lo_rets
    mean_hl = np.mean(hl_rets)
    std_hl = np.std(hl_rets)
    sr_hl = (mean_hl / std_hl) * np.sqrt(252 * 13) if std_hl > 0 else 0.0
    rows.append({
        "Portfolio": "H-L",
        "Pred": mean_preds,
        "Avg": mean_hl,
        "SD": std_hl,
        "SR": sr_hl,
    })

    perf_table = pd.DataFrame(rows).set_index("Portfolio")

    if all_groups and available_metrics:
        bucketed_df = pd.concat(all_groups, ignore_index=True)
        # Compute the means per portfolio and transpose
        decomp_table = bucketed_df.groupby("subgroup")[list(available_metrics.values())].mean().T
        decomp_table.index = list(available_metrics.keys())
        decomp_table.columns = labels
    else:
        decomp_table = pd.DataFrame(columns=labels)

    return perf_table, decomp_table


def evaluate_portfolio(df: pd.DataFrame, rho: float, nu: float = 0.003):
    """
    Computes the long-short performance for a given spread scenario.
    @param df:  DataFrame with original values and 'Prediction'
    @param rho: fraction of the effective option spreads
    @param nu:  fraction of the effective underlying spreads
    """
    df = df.copy()

    # Adjust predictions (if transaction costs are taken into account)
    if rho > 0:
        tc_all = (rho * df["optspread"] * df["price"] + nu * df["undspread"] * df["underlyingprice"]) / 2
        pred_less_denom = df["Prediction"] * np.abs(df["price"] - df["delta"] * df["underlyingprice"])

        adj_pos = np.maximum(0, (pred_less_denom - (2 + df["riskfree"] / (252 * 13)) * tc_all) /
                             (np.abs(df["price"] - df["delta"] * df["underlyingprice"]) + tc_all))

        adj_neg = np.minimum(0, (pred_less_denom + (2 + df["riskfree"] / (252 * 13)) * tc_all) /
                             (np.abs(df["price"] - df["delta"] * df["underlyingprice"]) - tc_all))

        df["Prediction"] = np.where(df["Prediction"] > 0, adj_pos,
                                    np.where(df["Prediction"] < 0, adj_neg, 0))

    # Portfolio formation and return computation per 30-minute interval
    interval_returns = []

    for _, group in df.groupby(["loctimestamp", "time"]):
        n = len(group)
        if n < PORTFOLIOS:
            continue

        group = group.sort_values(by="Prediction")

        # Bucketing according to the thesis
        ideal_size = round(n / PORTFOLIOS)
        buckets = [ideal_size] * PORTFOLIOS
        extra = sum(buckets) - n
        middle_indices = range(1, PORTFOLIOS - 1)
        for i in middle_indices:
            if extra == 0:
                break
            buckets[i] -= np.sign(extra)
            extra -= np.sign(extra)
        if extra != 0:
            buckets[int(PORTFOLIOS / 2)] -= np.sign(extra)

        group["subgroup"] = np.concatenate([np.full(size, i) for i, size in enumerate(buckets)])

        # Filter long (portf-1) and short (0)
        ls_group = group[group["subgroup"].isin([0, PORTFOLIOS - 1])].copy()

        if rho > 0:
            # Compute dynamic nu for the long-short change
            ls_group["Delta_change"] = ls_group["delta_nex"] - ls_group["delta"]
            ls_group.loc[ls_group["subgroup"] == 0, "Delta_change"] *= -1
            actual_nu = np.abs(np.mean(ls_group["Delta_change"]))

            tc_open_all = (rho * ls_group["optspread"] * ls_group["price"] + actual_nu * ls_group["undspread"] * ls_group["underlyingprice"]) / 2
            tc_close_all = (rho * ls_group["optspread_nex"] * ls_group["price_nex"] + actual_nu * ls_group["undspread_nex"] * ls_group["underlyingprice_nex"]) / 2

            # Negate the costs for short selling (short)
            short_mask = ls_group["subgroup"] == 0
            ls_group.loc[short_mask, "tc_open_all"] = tc_open_all[short_mask] * -1
            ls_group.loc[short_mask, "tc_close_all"] = tc_close_all[short_mask] * -1

            ret_opt = ls_group["Returns"] * np.abs(ls_group["price"] - ls_group["delta"] * ls_group["underlyingprice"])
            denom = np.abs(ls_group["price"] - ls_group["delta"] * ls_group["underlyingprice"]) + ls_group["tc_open_all"]
            num = ret_opt - (ls_group["riskfree"] / (252 * 13)) * ls_group["tc_open_all"] - ls_group["tc_open_all"] - ls_group["tc_close_all"]

            ls_group["Interval_Ret"] = num / denom
        else:
            ls_group["Interval_Ret"] = ls_group["Returns"]

        # Flip the sign for the short portfolio
        ls_group.loc[ls_group["subgroup"] == 0, "Interval_Ret"] *= -1

        # Interval long-short return (weighted by 2, since L-S = L - S)
        interval_ret = 2 * ls_group["Interval_Ret"].mean()
        interval_returns.append(interval_ret)

    interval_returns = np.array(interval_returns)
    mean_ret = np.mean(interval_returns)
    std_ret = np.std(interval_returns)

    # Annualization
    mean_ret_yearly = ((1 + mean_ret) ** (252 * 13)) - 1
    std_ret_yearly = std_ret * np.sqrt(252 * 13)
    sharpe_yearly = (mean_ret / std_ret) * np.sqrt(252 * 13) if std_ret > 0 else 0

    return {
        "Scenario": "Kein Spread" if rho == 0 else f"Mit Spread (Rho={rho})",
        "Ann. Return": mean_ret_yearly,
        "Ann. Volatility": std_ret_yearly,
        "Sharpe Ratio": sharpe_yearly,
    }


if __name__ == "__main__":
    if len(sys.argv) < 4:
        print("Usage: python longshort_performance.py <data_path> <output_path> <model1,model2,[model1,model2]>")
        sys.exit(1)

    data_path = sys.argv[1]
    output_path = sys.argv[2]
    model_names = parse_arg_list(sys.argv[3])

    # leading original data
    df_raw = load_raw_data(data_path)

    all_results = []

    for model_name in model_names:
        # Resolve names (single model vs. ensemble)
        if isinstance(model_name, list):
            model_name_str = f"ensemble_{'_'.join([m.lower() for m in model_name])}"
        else:
            model_name_str = model_name.lower()

        pred_file = f"{output_path}/{model_name_str}/{model_name_str}_prediction.parquet"

        if not os.path.exists(pred_file):
            raise ValueError(
                f"Skipping {model_name_str}: '{pred_file}' not found."
            )

        print(f"\n{'=' * 60}")
        print(f"  Modell/Ensemble: {model_name_str}")
        print(f"{'=' * 60}")

        df_pred = pd.read_parquet(pred_file)

        # Ensure that the lengths match exactly
        if len(df_raw) != len(df_pred):
            raise ValueError(
                f"WARNUNG: Datenlängen stimmen nicht überein! "
                f"(Raw: {len(df_raw)}, Preds: {len(df_pred)})"
            )

        # Combine the features with the predictions
        df_eval = df_raw.copy()
        df_eval["Prediction"] = df_pred["y_pred"].values

        # 1. Scenario: No spread
        print("  -> Scenario: (Rho = 0.0)")
        res_no_spread = evaluate_portfolio(df_eval, rho=0.0)
        res_no_spread["Model"] = model_name_str
        all_results.append(res_no_spread)
        print(f"     Sharpe: {res_no_spread['Sharpe Ratio']:.4f} | Ret: {res_no_spread['Ann. Return']:.4f}")

        # Decile tables
        perf_table, decomp_table = compute_decile_table(df_eval)

        decile_path = f"{output_path}/{model_name_str}/"
        os.makedirs(decile_path, exist_ok=True)

        # Save performance
        perf_file = os.path.join(decile_path, "decile_table_no_spread.csv")
        perf_table.to_csv(perf_file)
        fmt = {"Pred": "{:.2E}".format, "Avg": "{:.2E}".format,
               "SD": "{:.2E}".format, "SR": "{:.2f}".format}

        # Save decomposition
        decomp_file = os.path.join(decile_path, "portfolio_decomposition.csv")
        decomp_table.to_csv(decomp_file)

        spreads = [0.01, 0.02, 0.03, 0.04, 0.05]
        for s in spreads:
            print(f"  -> Scenario: Mit Spread (Rho = {s})")
            res_spread = evaluate_portfolio(df_eval, rho=s)
            res_spread["Model"] = model_name_str
            all_results.append(res_spread)
            print(f"     Sharpe: {res_spread['Sharpe Ratio']:.4f} | Ret: {res_spread['Ann. Return']:.4f}")

    if all_results:
        summary_df = pd.DataFrame(all_results)
        # Reorder columns for better readability
        summary_df = summary_df[["Model", "Scenario", "Sharpe Ratio", "Ann. Return", "Ann. Volatility"]]

        path = f"{output_path}/{model_name_str}/"
        out_file = os.path.join(path, "longshort_performance_summary.csv")
        os.makedirs(path, exist_ok=True)
        summary_df.to_csv(out_file, index=False)