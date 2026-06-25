"""
This script computes the feature importance using SHAP values for the entire 2x5 ensemble
or a defined model ensemble (e.g. the average of RF and GBR).
It collects the data across all rolling windows, draws a sample of 1000 contracts
and generates the plots analogous to Figures 4.5 and 4.6.

Usage:
    python shap_importance.py <model_path> <data_path> <output_path> <model1,model2,[model1,model2]> <scaler1,scaler2,[scaler1,scaler2]>

Example:
    python shap_importance.py ./models ./data ./output RF,GBR,[RF,GBR] False,False,[False,False]
"""
import os
import sys

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import torch

PKL_MODELS = ["OLS", "Lasso", "Ridge", "ElasticNet", "PLS", "PCR", "RF", "GBR", "Dart"]
PT_MODELS = ["FFN"]
WINDOW_SIZE = 2
TOP_K = 10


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


class ShapImportanceEvaluator:
    def __init__(self, model_path, data_path, output_path, model_name, amount: int, N: int, normalize, dfs):
        self.model_path = model_path
        self.data_path = data_path
        self.output_path = output_path
        self.amount = amount
        self.N = N
        self.dfs = dfs
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Unification for ensembles, analogous to prediction.py
        if isinstance(model_name, list):
            self.is_ensemble = True
            self.sub_model_names = model_name
            self.model_name_str = f"ensemble_{'_'.join([m.lower() for m in model_name])}"
            self.normalize = normalize  # List of bools
        else:
            self.is_ensemble = False
            self.sub_model_names = [model_name]
            self.model_name_str = model_name.lower()
            self.normalize = [normalize]  # Wrap in a list for uniform access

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

    def _get_single_model_shap(self, model, m_name, df_features):
        bg_data = shap.sample(df_features, min(100, len(df_features)))

        if m_name in ["RF", "GBR", "Dart"]:
            explainer = shap.TreeExplainer(model)
            sv = explainer.shap_values(df_features)
            if isinstance(sv, list):
                sv = sv[0]
            return sv
        elif m_name in ["OLS", "Lasso", "Ridge", "ElasticNet"]:
            explainer = shap.LinearExplainer(model, bg_data)
            return explainer.shap_values(df_features)
        elif m_name in PT_MODELS:
            def predict_fn(x_numpy):
                inputs = torch.tensor(x_numpy, dtype=torch.float32).to(self.device)
                with torch.no_grad():
                    return model(inputs).cpu().numpy().flatten()
            explainer = shap.Explainer(predict_fn, bg_data.values)
            return explainer(df_features.values, max_evals=1000).values
        else:
            explainer = shap.Explainer(model.predict, bg_data)
            res = explainer(df_features, max_evals=1000)
            return res.values if hasattr(res, "values") else res

    def compute_importance(self):
        df = self.dfs
        feature_names = None
        window_importances = []

        all_ensemble_shaps = []
        all_ensemble_features = []

        ROWS_PER_WINDOW = 500

        for i in range(self.N):
            print(f"  -> Computing SHAP for rolling window {i+1}/{self.N}...")
            start = i * WINDOW_SIZE
            end = start + WINDOW_SIZE
            df_windows = pd.concat(df[start:end], ignore_index=True)

            if len(df_windows) > ROWS_PER_WINDOW:
                df_windows = df_windows.sample(n=ROWS_PER_WINDOW, random_state=42).reset_index(drop=True)

            df_features_unscaled = df_windows.drop(columns=[
                "Returns", "loctimestamp", "price_nex", "underlyingprice_nex",
                "optspread_nex", "undspread_nex", "delta_nex"
            ], errors="ignore").copy()

            if feature_names is None:
                feature_names = df_features_unscaled.columns.tolist()

            # Array for the averaged SHAP values of the ensemble in this window
            window_shap_ensemble = np.zeros(df_features_unscaled.shape)

            for idx, m_name in enumerate(self.sub_model_names):
                df_features_model = df_features_unscaled.copy()
                if self.normalize[idx]:
                    scaler = joblib.load(
                        f"{self.model_path}/{m_name.lower()}/{m_name.lower()}_{i+1}_scaler.pkl"
                    )
                    df_features_model.iloc[:, :] = scaler.transform(df_features_model)

                window_shap_sum = np.zeros(df_features_model.shape)
                for model in self.sub_models[m_name][i]:
                    sv = self._get_single_model_shap(model, m_name, df_features_model)
                    window_shap_sum += sv

                # Average the 5 models within this type
                window_shap_avg = window_shap_sum / self.amount
                # Add the weighted share to the ensemble
                window_shap_ensemble += window_shap_avg / len(self.sub_model_names)

            # Store for the aggregated overall plot
            all_ensemble_shaps.append(window_shap_ensemble)
            # Keep the unscaled features so the plot shows real values in color
            all_ensemble_features.append(df_features_unscaled)

            # For the classic CSV table (mean of the absolute values in the window)
            window_importance = np.mean(np.abs(window_shap_ensemble), axis=0)
            window_importances.append(window_importance)

        # ==================================================================
        # AGGREGATION & PLOTTING FOR THE ENTIRE ENSEMBLE
        # ==================================================================
        print("\n  -> Combining all windows for the overall ensemble...")
        combined_shap = np.vstack(all_ensemble_shaps)
        combined_features = pd.concat(all_ensemble_features, ignore_index=True)

        sample_size = min(1000, len(combined_features))
        np.random.seed(42)
        sample_indices = np.random.choice(len(combined_features), size=sample_size, replace=False)

        sampled_shap = combined_shap[sample_indices]
        sampled_features = combined_features.iloc[sample_indices]

        # Name the target folder dynamically by model/ensemble name
        out_dir = f"{self.output_path}/{self.model_name_str}"
        os.makedirs(out_dir, exist_ok=True)

        # PLOT 1: Feature Importance Bar + Dots (Figure 4.5)
        print("  -> Creating Figure 4.5 (Feature Importance)...")
        plt.figure(figsize=(10, 6))
        shap.summary_plot(sampled_shap, sampled_features, plot_type="bar", max_display=TOP_K, show=False)
        plt.gcf().set_size_inches(10, 5)
        plt.tight_layout()
        plt.savefig(f"{out_dir}/abb_4_5_feature_importance.pdf", bbox_inches="tight")
        plt.close()

        # PLOT 2: Feature Impact / Beeswarm Plot (Figure 4.6)
        print("  -> Creating Figure 4.6 (Feature Impact / Beeswarm)...")
        plt.figure(figsize=(10, 6))
        shap.summary_plot(sampled_shap, sampled_features, max_display=TOP_K, show=False)
        plt.gcf().set_size_inches(10, 5)
        plt.xlabel("Change in E[r]")
        plt.tight_layout()
        plt.savefig(f"{out_dir}/abb_4_6_feature_impact_beeswarm.png", dpi=600, bbox_inches="tight")
        plt.close()

        # Compute and save the CSV file
        mean_importance_across_windows = np.mean(window_importances, axis=0)
        importance_df = pd.DataFrame({
            "feature": feature_names,
            "shap_importance": mean_importance_across_windows
        }).sort_values(by="shap_importance", ascending=False)

        # Compute the SHAP contribution of the top-K features
        total_importance = importance_df["shap_importance"].sum()

        # If there are fewer features than TOP_K, use all available ones
        actual_k = min(TOP_K, len(importance_df))
        top_k_importance = importance_df["shap_importance"].head(actual_k).sum()

        # Normalized contribution (share of total importance from 0.0 to 1.0)
        normalized_top_k_share = top_k_importance / total_importance if total_importance > 0 else 0

        print(f"  -> Overall explanatory power of the top {actual_k} features: {normalized_top_k_share:.2%}")

        out_file = f"{out_dir}/shap_importance_{self.model_name_str}.csv"
        importance_df.to_csv(out_file, index=False)

        print(f"  -> Plots and CSV successfully saved to: {out_dir}/\n")
        return importance_df


if __name__ == "__main__":
    if len(sys.argv) < 6:
        print("Usage: python shap_importance.py <model_path> <data_path> <output_path> <model1,model2,[model1,model2]> <scaler1,scaler2,[scaler1,scaler2]>")
        sys.exit(1)

    model_path = sys.argv[1]
    data_path = sys.argv[2]
    output_path = sys.argv[3]

    model_names = parse_arg_list(sys.argv[4])
    raw_scalers = parse_arg_list(sys.argv[5])

    scaler = []
    for s in raw_scalers:
        if isinstance(s, list):
            scaler.append([x.lower() == "true" for x in s])
        else:
            scaler.append(s.lower() == "true")

    print("Loading data...")
    dfs = load_data(data_path)

    for idx, model_name in enumerate(model_names):
        print(f"\n{'=' * 60}")
        if isinstance(model_name, list):
            print(f"  SHAP analysis for ensemble: ({', '.join(model_name)})")
        else:
            print(f"  SHAP analysis for model: {model_name}")
        print(f"{'=' * 60}")

        evaluator = ShapImportanceEvaluator(
            model_path=model_path, data_path=data_path, output_path=output_path,
            model_name=model_name, amount=5, N=2, normalize=scaler[idx], dfs=dfs
        )
        evaluator.compute_importance()