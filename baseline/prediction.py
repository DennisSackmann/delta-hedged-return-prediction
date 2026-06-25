"""
This script is responsible for the entire evaluation.

It is called for one or more models (or ensembles) and, after the evaluation,
runs the Diebold-Mariano test between all specified model pairs.

Usage:
    python prediction.py <model_path> <data_path> <output_path> <model1,model2,[model1,model2]> <scaler1,scaler2,[scaler1,scaler2]>

Example:
    python prediction.py ./models ./data ./output RF,GBR,[RF,GBR] False,False,[False,False]
"""
import itertools
import os
import sys

import joblib
import numpy as np
import pandas as pd
import statsmodels.api as sm
import torch

PKL_MODELS = ["OLS", "Lasso", "Ridge", "ElasticNet", "PLS", "PCR", "RF", "GBR", "Dart"]
PT_MODELS = ["FFN"]
WINDOW_SIZE = 2


def load_data(data_path):
    dfs = []
    for i in range(9, 13):
        df = pd.read_csv(f"{data_path}/data_month_{i}.csv")
        df = df.drop(columns=["instrumentid"], errors="ignore")

        numeric_cols = df.select_dtypes(include=["number"]).columns
        df[numeric_cols] = df[numeric_cols].astype(np.float32)

        dfs.append(df)
    return dfs


def parse_arg_list(arg_str):
    """
    Parses strings like "RF,GBR,[RF,GBR]" into a list:
    ['RF', 'GBR', ['RF', 'GBR']]
    """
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


class CombinedModel:
    def __init__(self, model_path, data_path, output_path, model_name, amount: int, N: int, normalize, dfs):
        """
        @param model_path:  path to the model files
        @param data_path:   path to the data files
        @param output_path: path for output files
        @param model_name:  name of the model (string) OR list of model names (for an ensemble)
        @param amount:      number of individual models per rolling window
        @param N:           number of rolling windows
        @param normalize:   whether normalized data was used (bool or list of bools)
        """
        self.model_path = model_path
        self.data_path = data_path
        self.output_path = output_path
        self.amount = amount
        self.N = N
        self.dfs = dfs
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # check for model or ensemble
        if isinstance(model_name, list):
            self.is_ensemble = True
            self.sub_model_names = model_name
            self.model_name_str = f"ensemble_{'_'.join([m.lower() for m in model_name])}"
            self.normalize = normalize  # Expects a list of bools
        else:
            self.is_ensemble = False
            self.sub_model_names = [model_name]
            self.model_name_str = model_name.lower()
            self.normalize = [normalize]  # Wrap in a list for uniform access

        # Structure: { 'rf': [[window1_models], [window2_models]], 'gbr': [...] }
        self.sub_models = {}

        for m_name in self.sub_model_names:
            self.sub_models[m_name] = []
            for i in range(self.N):
                models = []
                for j in range(self.amount):
                    if m_name in PKL_MODELS:
                        path = f"{self.model_path}/{m_name.lower()}/{m_name.lower()}_{i+1}_{j}.pkl"
                        model = joblib.load(path)
                        models.append(model)
                    elif m_name in PT_MODELS:
                        path = f"{self.model_path}/{m_name.lower()}/{m_name.lower()}_{i+1}_{j}.pt"
                        model = torch.load(path, map_location=self.device, weights_only=False)
                        model.eval()
                        models.append(model)
                self.sub_models[m_name].append(models)

    def predict(self):
        df = self.dfs
        all_preds = []

        for i in range(self.N):
            start = i * WINDOW_SIZE
            end = start + WINDOW_SIZE
            df_windows = pd.concat(df[start:end], ignore_index=True)

            df_target = df_windows[[
                "Returns", "loctimestamp", "time", "price_nex",
                "underlyingprice_nex", "optspread_nex", "undspread_nex", "delta_nex"
            ]].copy()

            # Array for the summed predictions of all models in the ensemble
            ensemble_window_preds = np.zeros(len(df_windows))

            for idx, m_name in enumerate(self.sub_model_names):
                df_features = df_windows.drop(columns=[
                    "Returns", "loctimestamp", "price_nex", "underlyingprice_nex",
                    "optspread_nex", "undspread_nex", "delta_nex"
                ], errors="ignore").copy()

                if self.normalize[idx]:
                    scaler = joblib.load(
                        f"{self.model_path}/{m_name.lower()}/{m_name.lower()}_{i+1}_scaler.pkl"
                    )
                    df_features.iloc[:, :] = scaler.transform(df_features)

                window_preds_sum = np.zeros(len(df_features))

                for model in self.sub_models[m_name][i]:
                    if m_name in PKL_MODELS:
                        window_preds_sum += model.predict(df_features)
                    elif m_name in PT_MODELS:
                        with torch.no_grad():
                            inputs = torch.tensor(df_features.values, dtype=torch.float32).to(self.device)
                            window_preds_sum += model(inputs).cpu().numpy().flatten()

                # Average of the 'amount' submodels for this specific model type
                y_pred_model = window_preds_sum / self.amount
                ensemble_window_preds += y_pred_model

            # Final aggregation: average over all models of the ensemble
            y_pred = ensemble_window_preds / len(self.sub_model_names)

            df_target = df_target.rename(columns={"Returns": "y_true"})
            df_target["y_pred"] = y_pred
            df_target["rolling_window"] = i + 1

            all_preds.append(df_target)

        final_df = pd.concat(all_preds, ignore_index=True)

        os.makedirs(f"{self.output_path}/{self.model_name_str}/", exist_ok=True)
        final_df.to_parquet(
            f"{self.output_path}/{self.model_name_str}/{self.model_name_str}_prediction.parquet"
        )

        return final_df

    def evaluate_ensemble_submodels(self):
        """
        For each (window i, index j), averages the predictions of all ensemble
        members and computes ONE R^2 from them.
        Result: N * amount values (here 2 * 5 = 10), analogous to the single models.
        Only meaningful in ensemble mode.
        """
        df = self.dfs
        rows = []

        for i in range(self.N):
            start = i * WINDOW_SIZE
            end = start + WINDOW_SIZE
            df_windows = pd.concat(df[start:end], ignore_index=True)
            y_true = df_windows["Returns"].values

            # Prepare features per model type (scaling may differ)
            features_per_model = {}
            for idx, m_name in enumerate(self.sub_model_names):
                df_features = df_windows.drop(columns=[
                    "Returns", "loctimestamp", "price_nex", "underlyingprice_nex",
                    "optspread_nex", "undspread_nex", "delta_nex"
                ], errors="ignore").copy()

                if self.normalize[idx]:
                    scaler = joblib.load(
                        f"{self.model_path}/{m_name.lower()}/{m_name.lower()}_{i+1}_scaler.pkl"
                    )
                    df_features.iloc[:, :] = scaler.transform(df_features)
                features_per_model[m_name] = df_features

            # Per index j: average the members' predictions, then R^2
            for j in range(self.amount):
                preds_sum = np.zeros(len(df_windows))
                for m_name in self.sub_model_names:
                    model = self.sub_models[m_name][i][j]
                    df_features = features_per_model[m_name]
                    if m_name in PKL_MODELS:
                        preds_sum += model.predict(df_features)
                    elif m_name in PT_MODELS:
                        with torch.no_grad():
                            inputs = torch.tensor(df_features.values, dtype=torch.float32).to(self.device)
                            preds_sum += model(inputs).cpu().numpy().flatten()

                y_pred = preds_sum / len(self.sub_model_names)

                ss_res = ((y_true - y_pred) ** 2).sum()
                ss_tot = (y_true ** 2).sum()
                r2 = np.nan if ss_tot == 0 else 1 - ss_res / ss_tot

                rows.append({
                    "model": self.model_name_str,
                    "submodel_type": self.model_name_str,
                    "window": i + 1,
                    "submodel_idx": j,
                    "r2_oos": float(r2),
                })

        sub_df = pd.DataFrame(rows)
        os.makedirs(f"{self.output_path}/{self.model_name_str}/", exist_ok=True)
        sub_df.to_csv(
            f"{self.output_path}/{self.model_name_str}/submodel_r2_{self.model_name_str}.csv",
            index=False,
        )
        return sub_df

    def evaluate_submodels(self):
        """
        Computes the standard OOS R^2 on the respective window dataset for each
        individual submodel (per model type, window and submodel).
        Returns a DataFrame in long format and serves as the basis for the
        boxplot of the R^2 distribution (Figure 4.3).
        """
        df = self.dfs
        rows = []

        for idx, m_name in enumerate(self.sub_model_names):
            for i in range(self.N):
                start = i * WINDOW_SIZE
                end = start + WINDOW_SIZE
                df_windows = pd.concat(df[start:end], ignore_index=True)

                y_true = df_windows["Returns"].values

                # Feature extraction identical to predict(), so that the predictions
                # match exactly those of the regular evaluation
                df_features = df_windows.drop(columns=[
                    "Returns", "loctimestamp", "price_nex", "underlyingprice_nex",
                    "optspread_nex", "undspread_nex", "delta_nex"
                ], errors="ignore").copy()

                if self.normalize[idx]:
                    scaler = joblib.load(
                        f"{self.model_path}/{m_name.lower()}/{m_name.lower()}_{i+1}_scaler.pkl"
                    )
                    df_features.iloc[:, :] = scaler.transform(df_features)

                # Evaluate each of the 'amount' submodels individually
                for j, model in enumerate(self.sub_models[m_name][i]):
                    if m_name in PKL_MODELS:
                        y_pred = model.predict(df_features)
                    elif m_name in PT_MODELS:
                        with torch.no_grad():
                            inputs = torch.tensor(df_features.values, dtype=torch.float32).to(self.device)
                            y_pred = model(inputs).cpu().numpy().flatten()

                    ss_res = ((y_true - y_pred) ** 2).sum()
                    ss_tot = (y_true ** 2).sum()
                    r2 = np.nan if ss_tot == 0 else 1 - ss_res / ss_tot

                    rows.append({
                        "model": self.model_name_str,
                        "submodel_type": m_name,
                        "window": i + 1,
                        "submodel_idx": j,
                        "r2_oos": float(r2),
                    })

        sub_df = pd.DataFrame(rows)
        os.makedirs(f"{self.output_path}/{self.model_name_str}/", exist_ok=True)
        sub_df.to_csv(
            f"{self.output_path}/{self.model_name_str}/submodel_r2_{self.model_name_str}.csv",
            index=False,
        )
        return sub_df

    # ------------------------------------------------------------------
    # Metrics (dynamically use the passed df)
    # ------------------------------------------------------------------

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

        os.makedirs(f"{self.output_path}/{self.model_name_str}/", exist_ok=True)
        pd.DataFrame([results]).to_csv(
            f"{self.output_path}/{self.model_name_str}/evaluation_summary_{self.model_name_str}.csv",
            index=False,
        )

        return results


# ----------------------------------------------------------------------
# Diebold-Mariano test (pairwise, cross-sectional, HAC)
# ----------------------------------------------------------------------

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


    if not rows:
        print("no pair fo dm-test found.")
        return None

    dm_df = pd.DataFrame(rows)
    os.makedirs(output_path, exist_ok=True)
    out_path = os.path.join(output_path, "diebold_mariano_results.csv")
    dm_df.to_csv(out_path, index=False)

    return dm_df


# ----------------------------------------------------------------------
# Entry point
# ----------------------------------------------------------------------

if __name__ == "__main__":
    if len(sys.argv) < 5:
        print(
            "Usage: python prediction.py "
            "<model_path> <data_path> <output_path> <model1,model2,[model1,model2]> <scaler1,scaler2,[scaler1,scaler2]>"
        )
        sys.exit(1)

    model_path = sys.argv[1]
    data_path = sys.argv[2]
    output_path = sys.argv[3]

    model_names = parse_arg_list(sys.argv[4])
    raw_scalers = parse_arg_list(sys.argv[5])

    # Convert scaler strings to bool values (single values or lists)
    scaler = []
    for s in raw_scalers:
        if isinstance(s, list):
            scaler.append([x.lower() == "true" for x in s])
        else:
            scaler.append(s.lower() == "true")

    dfs = load_data(data_path)

    all_results = []        # Evaluation dicts of all models
    all_predictions = {}    # {model_name: DataFrame}

    for idx, model_name in enumerate(model_names):

        model = CombinedModel(
            model_path=model_path,
            data_path=data_path,
            output_path=output_path,
            model_name=model_name,
            amount=5,
            N=2,
            normalize=scaler[idx],
            dfs=dfs
        )

        preds = model.predict()
        all_predictions[model.model_name_str] = preds

        eval_result = model.evaluate(preds)
        all_results.append(eval_result)

    # Combined evaluation summary across all models
    summary_df = pd.DataFrame(all_results)
    summary_path = os.path.join(output_path, "evaluation_summary_all.csv")
    summary_df.to_csv(summary_path, index=False)

    # Diebold-Mariano test (only meaningful with >= 2 models/ensembles)
    if len(all_predictions) >= 2:
        dm_results = run_all_diebold_mariano(all_predictions, output_path)