"""Hyperparameter search spaces for the tuned models.

Supported models: Lasso, Ridge, ElasticNet, PCR, PLS, RF, GBR, Dart, FFN, FT.
"""

from ray import tune


class Config:

    @staticmethod
    def get_config(model_name: str):
        if model_name == "Lasso":
            return ({
                "penalty": "l1",
                "alpha": tune.loguniform(1e-4, 1e1),
                "learning_rate": "constant",
                "eta0": tune.loguniform(1e-4, 1e-1),
                "max_iter": tune.choice([200, 500, 700]),
                "random_state": 42,
            }, 50)
        elif model_name == "Ridge":
            return ({
                "alpha": tune.loguniform(1e0, 1e6),
                "random_state": 42,
            }, 20)
        elif model_name == "ElasticNet":
            return ({
                "penalty": "elasticnet",
                "alpha": tune.loguniform(1e-4, 1e1),
                "learning_rate": "constant",
                "eta0": tune.loguniform(1e-4, 1e-1),
                "max_iter": tune.choice([200, 500, 1000]),
                "random_state": 42,
                "l1_ratio": tune.uniform(0.0, 1.0),
            }, 50)
        elif model_name == "PCR":
            return ({
                "n_components": tune.randint(1, 150),
            }, 30)
        elif model_name == "PLS":
            return ({
                "n_components": tune.randint(1, 50),
            }, 30)
        elif model_name == "RF":
            return ({
                "boosting_type": "rf",
                "objective": "regression",
                "metric": "l2",
                "bagging_freq": 1,
                "verbose": -1,
                "n_estimators": tune.randint(100, 500),
                "num_leaves": tune.randint(10, 150),
                "max_depth": tune.randint(3, 10),
                "min_child_samples": tune.randint(20, 200),
                "feature_fraction": tune.uniform(0.2, 1.0),
                "bagging_fraction": tune.uniform(0.2, 0.9),
                "lambda_l1": tune.uniform(0, 0.1),
                "lambda_l2": tune.uniform(0, 0.1),
                "seed": 42,
            }, 50)
        elif model_name == "GBR":
            return ({
                "boosting_type": "gbdt",
                "objective": "regression",
                "metric": "l2",
                "verbose": -1,
                "n_estimators": tune.randint(100, 500),
                "learning_rate": tune.loguniform(1e-3, 1.0),
                "num_leaves": tune.randint(10, 150),
                "max_depth": tune.randint(3, 10),
                "min_child_samples": tune.randint(20, 200),
                "feature_fraction": tune.uniform(0.2, 1.0),
                "bagging_fraction": tune.uniform(0.2, 1.0),
                "bagging_freq": tune.choice([1, 5, 10]),
                "lambda_l1": tune.uniform(0, 0.1),
                "lambda_l2": tune.uniform(0, 0.1),
                "seed": 42,
            }, 50)
        elif model_name == "Dart":
            return ({
                "boosting_type": "dart",
                "objective": "regression",
                "metric": "l2",
                "verbose": -1,
                "n_estimators": tune.randint(150, 250),
                "learning_rate": tune.loguniform(1e-3, 1.0),
                "num_leaves": tune.randint(15, 60),
                "max_depth": tune.randint(4, 7),
                "min_child_samples": tune.randint(20, 200),
                "feature_fraction": tune.uniform(0.2, 1.0),
                "bagging_fraction": tune.uniform(0.2, 1.0),
                "bagging_freq": tune.choice([1, 5, 10]),
                "lambda_l1": tune.uniform(0, 0.1),
                "lambda_l2": tune.uniform(0, 0.1),
                "drop_rate": tune.uniform(0.05, 0.3),
                "skip_drop": tune.uniform(0.3, 0.7),
                "max_drop": tune.randint(20, 60),
                "seed": 42,
            }, 15)
        elif model_name == "FFN":
            return ({
                "n_layers": tune.choice([2, 3, 4, 5]),
                "hidden_size": tune.choice([128, 256, 512]),
                "activation": "relu",
                "dropout_rate": tune.uniform(0.01, 0.3),
                "learning_rate": tune.loguniform(1e-4, 1e-2),
                "batch_size": tune.choice([2048, 4096, 8192]),
                "max_epochs": 50,
                "weight_decay": tune.loguniform(1e-5, 1e-2),
            }, 30)