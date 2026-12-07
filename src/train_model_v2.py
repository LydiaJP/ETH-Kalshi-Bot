import gc
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scipy.special import ndtr

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    roc_auc_score,
    log_loss,
    brier_score_loss
)

from xgboost import XGBClassifier


class AdvancedModelTrainer:

    RANDOM_STATE = 42
    N_FOLDS = 5
    MAX_FEATURES = 120

    def __init__(self):

        self.data_path = Path(
            "data/training_dataset_v2.pkl"
        )

        self.model_dir = Path("models")
        self.model_dir.mkdir(exist_ok=True)

    def load_dataset(self):

        df = pd.read_pickle(
            self.data_path
        ).sort_index()

        additional_features = [
            "contract_minutes_remaining",
            "contract_elapsed_fraction",
            "contract_distance",
            "contract_normalized_distance",
            "contract_remaining_volatility",
            "time_sin",
            "time_cos",
            "time_weekend"
        ]

        features = [
            col for col in df.columns
            if col.startswith("tf_")
            or col in additional_features
        ]

        X = df[features].astype("float32")

        metadata = df[[
            "contract_end",
            "contract_minutes_remaining",
            "contract_distance",
            "contract_normalized_distance",
            "target"
        ]].copy()

        del df
        gc.collect()

        return X, metadata, features

    def create_folds(self, metadata):

        contracts = pd.Index(
            metadata["contract_end"].unique()
        ).sort_values()

        # Reserve newest 10% for final evaluation.
        development_end = int(
            len(contracts) * 0.90
        )

        development = contracts[:development_end]
        holdout = contracts[development_end:]

        n = len(development)

        initial_train = int(n * 0.40)

        block_size = (
            n - initial_train
        ) // self.N_FOLDS

        folds = []

        for fold in range(self.N_FOLDS):

            train_end = (
                initial_train +
                fold * block_size
            )

            block_end = (
                n if fold == self.N_FOLDS - 1
                else train_end + block_size
            )

            calibration_end = (
                train_end +
                (block_end - train_end) // 2
            )

            train_contracts = development[:train_end]

            calibration_contracts = development[
                train_end:calibration_end
            ]

            test_contracts = development[
                calibration_end:block_end
            ]

            folds.append((
                train_contracts,
                calibration_contracts,
                test_contracts
            ))

        return folds, development, holdout

    def select_features(self, X, y):

        # Fit feature selector on training data only.
        selector = XGBClassifier(
            n_estimators=60,
            max_depth=3,
            learning_rate=0.08,
            tree_method="hist",
            random_state=self.RANDOM_STATE,
            n_jobs=4
        )

        selector.fit(X, y)

        importance = pd.Series(
            selector.feature_importances_,
            index=X.columns
        ).sort_values(ascending=False)

        selected = importance.head(
            self.MAX_FEATURES
        ).index.tolist()

        # Always retain essential contract inputs.
        required = [
            "contract_minutes_remaining",
            "contract_distance",
            "contract_normalized_distance",
            "contract_remaining_volatility"
        ]

        for feature in required:

            if feature not in selected:
                selected.append(feature)

        return selected

    def get_model(self, name):

        if name == "Random Forest":

            return RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                min_samples_leaf=50,
                max_features="sqrt",
                random_state=self.RANDOM_STATE,
                n_jobs=4
            )

        return XGBClassifier(
            n_estimators=250,
            max_depth=4,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=20,
            reg_alpha=0.2,
            reg_lambda=3.0,
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            random_state=self.RANDOM_STATE,
            n_jobs=4
        )

    def probability_logits(self, probabilities):

        p = np.clip(
            probabilities,
            1e-6,
            1 - 1e-6
        )

        return np.log(
            p / (1 - p)
        ).reshape(-1, 1)

    def calibrate(self, model, X, y):

        probabilities = model.predict_proba(X)[:, 1]

        calibrator = LogisticRegression(
            max_iter=1000
        )

        calibrator.fit(
            self.probability_logits(probabilities),
            y
        )

        return calibrator

    def predict(self, model, calibrator, X):

        raw = model.predict_proba(X)[:, 1]

        calibrated = calibrator.predict_proba(
            self.probability_logits(raw)
        )[:, 1]

        return calibrated

    def evaluate(self, y, probabilities):

        p = np.clip(
            probabilities,
            1e-6,
            1 - 1e-6
        )

        predictions = (p >= 0.5).astype(int)

        return {
            "accuracy": float(
                accuracy_score(y, predictions)
            ),
            "balanced_accuracy": float(
                balanced_accuracy_score(
                    y, predictions
                )
            ),
            "roc_auc": float(
                roc_auc_score(y, p)
            ),
            "log_loss": float(
                log_loss(y, p)
            ),
            "brier_score": float(
                brier_score_loss(y, p)
            )
        }

    def evaluate_baselines(self, metadata):

        y = metadata["target"]

        # Baseline 1: equal probability.
        equal = np.full(len(y), 0.5)

        # Baseline 2: simple zero-drift
        # normal-distribution approximation.
        statistical = ndtr(
            metadata[
                "contract_normalized_distance"
            ].to_numpy()
        )

        # Baseline 3: current price direction.
        distance = metadata[
            "contract_distance"
        ].to_numpy()

        direction = (distance > 0).astype(int)

        return {
            "equal_probability": self.evaluate(
                y, equal
            ),
            "statistical": self.evaluate(
                y, statistical
            ),
            "current_direction_accuracy": float(
                accuracy_score(y, direction)
            )
        }

    def print_metrics(self, metrics):

        print(
            f"Accuracy: "
            f"{metrics['accuracy']:.2%}"
        )

        print(
            f"Balanced accuracy: "
            f"{metrics['balanced_accuracy']:.2%}"
        )

        print(
            f"ROC AUC: "
            f"{metrics['roc_auc']:.4f}"
        )

        print(
            f"Log loss: "
            f"{metrics['log_loss']:.4f}"
        )

        print(
            f"Brier score: "
            f"{metrics['brier_score']:.4f}"
        )

    def fit_and_evaluate(
        self,
        name,
        X,
        metadata,
        train_mask,
        calibration_mask,
        test_mask,
        selected
    ):

        model = self.get_model(name)

        X_train = X.loc[
            train_mask, selected
        ]

        y_train = metadata.loc[
            train_mask, "target"
        ]

        model.fit(X_train, y_train)

        del X_train, y_train
        gc.collect()

        calibrator = self.calibrate(
            model,
            X.loc[calibration_mask, selected],
            metadata.loc[
                calibration_mask, "target"
            ]
        )

        probabilities = self.predict(
            model,
            calibrator,
            X.loc[test_mask, selected]
        )

        metrics = self.evaluate(
            metadata.loc[test_mask, "target"],
            probabilities
        )

        return (
            model,
            calibrator,
            probabilities,
            metrics
        )

    def analyze_predictions(
        self,
        metadata,
        probabilities
    ):

        result = metadata.copy()

        result["probability_up"] = probabilities

        result["prediction"] = (
            probabilities >= 0.5
        ).astype(int)

        result["confidence"] = np.maximum(
            probabilities,
            1 - probabilities
        )

        result["correct"] = (
            result["prediction"] ==
            result["target"]
        ).astype(int)

        print("\nPERFORMANCE BY TIME REMAINING")
        print("-" * 55)

        by_minute = result.groupby(
            "contract_minutes_remaining"
        )["correct"].agg(["count", "mean"])

        by_minute.columns = [
            "samples", "accuracy"
        ]

        print(by_minute.to_string())

        print("\nCONFIDENCE THRESHOLD ANALYSIS")
        print("-" * 55)

        for threshold in [
            0.50, 0.55, 0.60,
            0.65, 0.70, 0.75,
            0.80, 0.85, 0.90
        ]:

            subset = result[
                result["confidence"] >= threshold
            ]

            if subset.empty:

                print(
                    f"{threshold:.0%}: No predictions"
                )

                continue

            print(
                f"{threshold:.0%} confidence | "
                f"Samples: {len(subset):,} | "
                f"Contracts: "
                f"{subset['contract_end'].nunique():,} | "
                f"Accuracy: "
                f"{subset['correct'].mean():.2%} | "
                f"Coverage: "
                f"{len(subset) / len(result):.2%}"
            )

        result.to_csv(
            "data/holdout_predictions_v2.csv"
        )

    def train(self):

        start = time.perf_counter()

        X, metadata, features = self.load_dataset()

        folds, development, holdout = (
            self.create_folds(metadata)
        )

        print("\nDATASET SUMMARY")
        print("-" * 55)

        print(f"Samples: {len(X):,}")
        print(f"Candidate features: {len(features)}")

        print(
            f"Development contracts: "
            f"{len(development):,}"
        )

        print(
            f"Final holdout contracts: "
            f"{len(holdout):,}"
        )

        model_names = [
            "Random Forest",
            "XGBoost"
        ]

        results = {
            name: [] for name in model_names
        }

        baseline_results = []

        contract_ids = metadata["contract_end"]

        for fold_number, fold in enumerate(
            folds, start=1
        ):

            (
                train_contracts,
                calibration_contracts,
                test_contracts
            ) = fold

            train_mask = contract_ids.isin(
                train_contracts
            )

            calibration_mask = contract_ids.isin(
                calibration_contracts
            )

            test_mask = contract_ids.isin(
                test_contracts
            )

            print(
                f"\nWALK-FORWARD FOLD "
                f"{fold_number}/{self.N_FOLDS}"
            )

            print("=" * 55)

            print(
                f"Training samples: "
                f"{train_mask.sum():,}"
            )

            print(
                f"Calibration samples: "
                f"{calibration_mask.sum():,}"
            )

            print(
                f"Testing samples: "
                f"{test_mask.sum():,}"
            )

            selected = self.select_features(
                X.loc[train_mask],
                metadata.loc[train_mask, "target"]
            )

            print(
                f"Selected features: "
                f"{len(selected)}"
            )

            baseline = self.evaluate_baselines(
                metadata.loc[test_mask]
            )

            baseline_results.append(baseline)

            print(
                f"Statistical baseline accuracy: "
                f"{baseline['statistical']['accuracy']:.2%}"
            )

            print(
                f"Statistical baseline log loss: "
                f"{baseline['statistical']['log_loss']:.4f}"
            )

            for name in model_names:

                print(f"\nTraining {name}...")

                (
                    model,
                    calibrator,
                    probabilities,
                    metrics
                ) = self.fit_and_evaluate(
                    name,
                    X,
                    metadata,
                    train_mask,
                    calibration_mask,
                    test_mask,
                    selected
                )

                results[name].append(metrics)

                self.print_metrics(metrics)

                del model, calibrator, probabilities
                gc.collect()

        print("\nWALK-FORWARD SUMMARY")
        print("=" * 55)

        averages = {}

        for name, metrics_list in results.items():

            averages[name] = {
                metric: float(np.mean([
                    fold[metric]
                    for fold in metrics_list
                ]))
                for metric in metrics_list[0]
            }

            print(f"\n{name}")

            self.print_metrics(averages[name])

        best_name = min(
            averages,
            key=lambda name: averages[name]["log_loss"]
        )

        print(f"\nSelected model: {best_name}")

        # Final training and calibration split.
        final_split = int(
            len(development) * 0.90
        )

        train_mask = contract_ids.isin(
            development[:final_split]
        )

        calibration_mask = contract_ids.isin(
            development[final_split:]
        )

        test_mask = contract_ids.isin(holdout)

        selected = self.select_features(
            X.loc[train_mask],
            metadata.loc[train_mask, "target"]
        )

        print("\nTRAINING FINAL MODEL")
        print("=" * 55)

        (
            model,
            calibrator,
            probabilities,
            metrics
        ) = self.fit_and_evaluate(
            best_name,
            X,
            metadata,
            train_mask,
            calibration_mask,
            test_mask,
            selected
        )

        print("\nFINAL HOLDOUT RESULTS")
        print("=" * 55)

        self.print_metrics(metrics)

        baselines = self.evaluate_baselines(
            metadata.loc[test_mask]
        )

        print("\nFINAL BASELINE COMPARISON")
        print("-" * 55)

        print(
            f"Equal probability log loss: "
            f"{baselines['equal_probability']['log_loss']:.4f}"
        )

        print(
            f"Statistical baseline accuracy: "
            f"{baselines['statistical']['accuracy']:.2%}"
        )

        print(
            f"Statistical baseline log loss: "
            f"{baselines['statistical']['log_loss']:.4f}"
        )

        print(
            f"Current direction accuracy: "
            f"{baselines['current_direction_accuracy']:.2%}"
        )

        print(
            f"Model accuracy: "
            f"{metrics['accuracy']:.2%}"
        )

        improvement = (
            baselines["statistical"]["log_loss"] -
            metrics["log_loss"]
        )

        print(
            f"Log loss improvement: "
            f"{improvement:+.4f}"
        )

        self.analyze_predictions(
            metadata.loc[test_mask],
            probabilities
        )

        artifact = {
            "model": model,
            "calibrator": calibrator,
            "model_name": best_name,
            "features": selected,
            "target_type": "coinbase_fixed_expiration_proxy",
            "contract_interval_minutes": 15,
            "live_trading_approved": False
        }

        joblib.dump(
            artifact,
            self.model_dir / "best_model_v2.joblib"
        )

        report = {
            "selected_model": best_name,
            "candidate_features": len(features),
            "selected_features": selected,
            "walk_forward_results": results,
            "walk_forward_averages": averages,
            "walk_forward_baselines": baseline_results,
            "holdout_metrics": metrics,
            "holdout_baselines": baselines,
            "holdout_contracts": len(holdout),
            "live_trading_approved": False
        }

        with open(
            self.model_dir / "training_report_v2.json",
            "w"
        ) as file:

            json.dump(report, file, indent=4)

        elapsed = time.perf_counter() - start

        print("\nFILES SAVED")
        print("-" * 55)

        print("models/best_model_v2.joblib")
        print("models/training_report_v2.json")
        print("data/holdout_predictions_v2.csv")

        print(
            f"\nTotal training time: "
            f"{elapsed / 60:.2f} minutes"
        )

        print("\nAdvanced model training complete.")


if __name__ == "__main__":

    print("=" * 60)
    print("ETH KALSHI BOT - ADVANCED MODEL TRAINING")
    print("=" * 60)

    trainer = AdvancedModelTrainer()
    trainer.train()
