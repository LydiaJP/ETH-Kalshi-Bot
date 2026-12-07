import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scipy.special import ndtr

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    roc_auc_score,
    log_loss,
    brier_score_loss
)

from xgboost import XGBClassifier


class KalshiModelTrainer:

    RANDOM_STATE = 42
    N_FOLDS = 5
    MAX_FEATURES = 100

    MODEL_NAMES = [
        "Statistical",
        "Logistic Regression",
        "XGBoost",
        "Ensemble"
    ]

    def __init__(self):

        self.dataset_path = Path(
            "data/training_dataset_v3.pkl"
        )

        self.model_directory = Path("models")

        self.model_directory.mkdir(
            parents=True,
            exist_ok=True
        )

    def load_dataset(self):

        df = pd.read_pickle(
            self.dataset_path
        ).sort_index()

        features = pd.read_csv(
            "data/feature_columns_v3.csv"
        )["feature"].tolist()

        forbidden = {
            "target",
            "expiration_value",
            "settlement_ts",
            "contract_start",
            "contract_end",
            "ticker",
            "result",
            "settlement_value_dollars"
        }

        if forbidden.intersection(features):

            raise RuntimeError(
                "Forbidden training features detected."
            )

        # Avoid assuming the opening strike
        # is available immediately at opening.
        df = df[
            df["contract_minutes_remaining"] < 15
        ].copy()

        X = df[features].astype("float32")

        metadata = df[[
            "ticker",
            "contract_start",
            "contract_end",
            "settlement_ts",
            "contract_minutes_remaining",
            "contract_normalized_distance",
            "contract_distance",
            "strike_price",
            "reference_price",
            "target"
        ]].copy()

        return X, metadata

    def contract_weights(self, metadata):

        counts = metadata.groupby(
            "ticker"
        )["ticker"].transform("size")

        weights = 1 / counts.to_numpy()

        return weights / weights.mean()

    def create_folds(self, metadata):

        contracts = pd.DatetimeIndex(
            metadata["contract_end"]
            .drop_duplicates()
            .sort_values()
        )

        holdout_size = int(
            len(contracts) * 0.10
        )

        development = contracts[:-holdout_size]

        holdout = contracts[-holdout_size:]

        initial_size = int(
            len(development) * 0.40
        )

        boundaries = np.linspace(
            initial_size,
            len(development),
            self.N_FOLDS + 1,
            dtype=int
        )

        folds = []

        for fold in range(self.N_FOLDS):

            start = boundaries[fold]

            end = boundaries[fold + 1]

            middle = start + (end - start) // 2

            folds.append((
                development[:start],
                development[start:middle],
                development[middle:end]
            ))

        final_split = int(
            len(development) * 0.90
        )

        final_fold = (
            development[:final_split],
            development[final_split:],
            holdout
        )

        return folds, final_fold

    def get_split(
        self,
        X,
        metadata,
        fold
    ):

        train_contracts, cal_contracts, test_contracts = fold

        train_mask = metadata[
            "contract_end"
        ].isin(train_contracts)

        cal_mask = metadata[
            "contract_end"
        ].isin(cal_contracts)

        test_mask = metadata[
            "contract_end"
        ].isin(test_contracts)

        first_calibration = metadata[
            cal_mask
        ].index.min()

        first_test = metadata[
            test_mask
        ].index.min()

        # Only use outcomes that had already
        # settled before the next period began.
        train_mask &= (
            metadata["settlement_ts"]
            < first_calibration
        )

        cal_mask &= (
            metadata["settlement_ts"]
            < first_test
        )

        return (
            X.loc[train_mask],
            metadata.loc[train_mask],
            X.loc[cal_mask],
            metadata.loc[cal_mask],
            X.loc[test_mask],
            metadata.loc[test_mask]
        )

    def select_features(self, X, metadata):

        selector = XGBClassifier(
            n_estimators=60,
            max_depth=3,
            learning_rate=0.08,
            tree_method="hist",
            random_state=self.RANDOM_STATE,
            n_jobs=4
        )

        selector.fit(
            X,
            metadata["target"],
            sample_weight=self.contract_weights(
                metadata
            )
        )

        importance = pd.Series(
            selector.feature_importances_,
            index=X.columns
        ).sort_values(ascending=False)

        selected = importance.head(
            self.MAX_FEATURES
        ).index.tolist()

        required = [
            "contract_minutes_remaining",
            "contract_distance",
            "contract_normalized_distance",
            "contract_remaining_volatility",
            "contract_opening_basis",
            "contract_move_since_open"
        ]

        for feature in required:

            if feature not in selected:

                selected.append(feature)

        return selected

    def get_logistic_model(self):

        return Pipeline([
            (
                "scaler",
                StandardScaler()
            ),
            (
                "model",
                LogisticRegression(
                    C=0.1,
                    max_iter=2000,
                    random_state=self.RANDOM_STATE
                )
            )
        ])

    def get_xgboost_model(self):

        return XGBClassifier(
            n_estimators=250,
            max_depth=4,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=20,
            reg_alpha=0.2,
            reg_lambda=3,
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            random_state=self.RANDOM_STATE,
            n_jobs=4
        )

    @staticmethod
    def probability_logits(probabilities):

        p = np.clip(
            probabilities,
            0.000001,
            0.999999
        )

        return np.log(
            p / (1 - p)
        ).reshape(-1, 1)

    def fit_calibrator(
        self,
        probabilities,
        metadata
    ):

        calibrator = LogisticRegression(
            max_iter=1000
        )

        calibrator.fit(
            self.probability_logits(
                probabilities
            ),
            metadata["target"],
            sample_weight=self.contract_weights(
                metadata
            )
        )

        return calibrator

    def calibrate(
        self,
        probabilities,
        calibrator
    ):

        return calibrator.predict_proba(
            self.probability_logits(
                probabilities
            )
        )[:, 1]

    def statistical_probability(self, metadata):

        return ndtr(
            metadata[
                "contract_normalized_distance"
            ].to_numpy()
        )

    def evaluate(self, probabilities, metadata):

        target = metadata["target"]

        prediction = (
            probabilities >= 0.5
        ).astype(int)

        weights = self.contract_weights(
            metadata
        )

        return {
            "accuracy": float(
                accuracy_score(
                    target,
                    prediction,
                    sample_weight=weights
                )
            ),

            "balanced_accuracy": float(
                balanced_accuracy_score(
                    target,
                    prediction,
                    sample_weight=weights
                )
            ),

            "roc_auc": float(
                roc_auc_score(
                    target,
                    probabilities,
                    sample_weight=weights
                )
            ),

            "log_loss": float(
                log_loss(
                    target,
                    np.clip(
                        probabilities,
                        0.000001,
                        0.999999
                    ),
                    sample_weight=weights,
                    labels=[0, 1]
                )
            ),

            "brier_score": float(
                brier_score_loss(
                    target,
                    probabilities,
                    sample_weight=weights
                )
            )
        }

    def print_metrics(self, name, metrics):

        print(f"\n{name}")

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

    def fit_fold(self, X, metadata, fold):

        (
            X_train,
            train_meta,
            X_cal,
            cal_meta,
            X_test,
            test_meta
        ) = self.get_split(
            X,
            metadata,
            fold
        )

        print(
            f"Training observations: "
            f"{len(X_train):,}"
        )

        print(
            f"Calibration observations: "
            f"{len(X_cal):,}"
        )

        print(
            f"Testing observations: "
            f"{len(X_test):,}"
        )

        selected = self.select_features(
            X_train,
            train_meta
        )

        print(
            f"Selected features: "
            f"{len(selected)}"
        )

        models = {}
        calibrators = {}
        predictions = {}

        weights = self.contract_weights(
            train_meta
        )

        # Statistical model
        raw_cal = self.statistical_probability(
            cal_meta
        )

        raw_test = self.statistical_probability(
            test_meta
        )

        calibrators["Statistical"] = (
            self.fit_calibrator(
                raw_cal,
                cal_meta
            )
        )

        predictions["Statistical"] = (
            self.calibrate(
                raw_test,
                calibrators["Statistical"]
            )
        )

        # Logistic regression
        print("\nTraining Logistic Regression...")

        logistic = self.get_logistic_model()

        logistic.fit(
            X_train[selected],
            train_meta["target"],
            model__sample_weight=weights
        )

        models["Logistic Regression"] = logistic

        # XGBoost
        print("Training XGBoost...")

        xgb = self.get_xgboost_model()

        xgb.fit(
            X_train[selected],
            train_meta["target"],
            sample_weight=weights
        )

        models["XGBoost"] = xgb

        # Calibrate both machine learning models
        for name, model in models.items():

            raw_cal = model.predict_proba(
                X_cal[selected]
            )[:, 1]

            raw_test = model.predict_proba(
                X_test[selected]
            )[:, 1]

            calibrators[name] = (
                self.fit_calibrator(
                    raw_cal,
                    cal_meta
                )
            )

            predictions[name] = (
                self.calibrate(
                    raw_test,
                    calibrators[name]
                )
            )

        # Fixed equal-weight ensemble.
        # No weights optimized on test outcomes.
        predictions["Ensemble"] = np.mean(
            [
                predictions["Statistical"],
                predictions["Logistic Regression"],
                predictions["XGBoost"]
            ],
            axis=0
        )

        metrics = {}

        for name in self.MODEL_NAMES:

            metrics[name] = self.evaluate(
                predictions[name],
                test_meta
            )

            self.print_metrics(
                name,
                metrics[name]
            )

        baseline = self.evaluate(
            self.statistical_probability(
                test_meta
            ),
            test_meta
        )

        self.print_metrics(
            "Uncalibrated Statistical Baseline",
            baseline
        )

        return {
            "models": models,
            "calibrators": calibrators,
            "features": selected,
            "predictions": predictions,
            "metadata": test_meta,
            "metrics": metrics,
            "baseline": baseline
        }

    def analyze_thresholds(
        self,
        metadata,
        probabilities
    ):

        df = metadata.copy()

        df["probability_up"] = probabilities

        df["confidence"] = np.maximum(
            probabilities,
            1 - probabilities
        )

        df["prediction"] = (
            probabilities >= 0.5
        ).astype(int)

        df["correct"] = (
            df["prediction"] == df["target"]
        ).astype(int)

        results = []

        for threshold in [
            0.65, 0.70, 0.75,
            0.80, 0.85, 0.90, 0.95
        ]:

            selected = (
                df[df["confidence"] >= threshold]
                .sort_index()
                .drop_duplicates(
                    "ticker",
                    keep="first"
                )
            )

            if selected.empty:
                continue

            result = {
                "threshold": threshold,
                "contracts": len(selected),
                "accuracy": float(
                    selected["correct"].mean()
                ),
                "mean_confidence": float(
                    selected["confidence"].mean()
                ),
                "coverage": float(
                    len(selected)
                    / df["ticker"].nunique()
                ),
                "average_minutes_remaining": float(
                    selected[
                        "contract_minutes_remaining"
                    ].mean()
                )
            }

            results.append(result)

            print(
                f"Confidence: {threshold:.0%} | "
                f"Contracts: {result['contracts']:,} | "
                f"Accuracy: {result['accuracy']:.2%} | "
                f"Coverage: {result['coverage']:.2%}"
            )

            print(
                f"  Mean confidence: "
                f"{result['mean_confidence']:.2%} | "
                f"Minutes remaining: "
                f"{result['average_minutes_remaining']:.2f}"
            )

        return results

    def train(self):

        started = time.time()

        X, metadata = self.load_dataset()

        folds, final_fold = self.create_folds(
            metadata
        )

        print("\nDATASET SUMMARY")
        print("-" * 60)

        print(f"Observations: {len(X):,}")

        print(
            f"Candidate features: "
            f"{len(X.columns)}"
        )

        print(
            f"Unique contracts: "
            f"{metadata['ticker'].nunique():,}"
        )

        print(
            f"Holdout contracts: "
            f"{len(final_fold[2]):,}"
        )

        fold_results = []

        for number, fold in enumerate(
            folds,
            start=1
        ):

            print(
                f"\nWALK-FORWARD FOLD "
                f"{number}/{self.N_FOLDS}"
            )

            print("=" * 60)

            result = self.fit_fold(
                X,
                metadata,
                fold
            )

            fold_results.append({
                "fold": number,
                "metrics": result["metrics"],
                "baseline": result["baseline"]
            })

            del result

        averages = {}

        print("\nWALK-FORWARD SUMMARY")
        print("=" * 60)

        for name in self.MODEL_NAMES:

            averages[name] = {

                metric: float(np.mean([
                    result["metrics"][name][metric]
                    for result in fold_results
                ]))

                for metric in [
                    "accuracy",
                    "balanced_accuracy",
                    "roc_auc",
                    "log_loss",
                    "brier_score"
                ]
            }

            self.print_metrics(
                name,
                averages[name]
            )

        best_name = min(
            self.MODEL_NAMES,
            key=lambda name: (
                averages[name]["log_loss"]
            )
        )

        print(
            f"\nSelected model: {best_name}"
        )

        print("\nFINAL HOLDOUT TRAINING")
        print("=" * 60)

        final = self.fit_fold(
            X,
            metadata,
            final_fold
        )

        print("\nFINAL BASELINE COMPARISON")
        print("=" * 60)

        baseline_loss = final[
            "baseline"
        ]["log_loss"]

        for name in self.MODEL_NAMES:

            improvement = (
                baseline_loss
                - final["metrics"][name]["log_loss"]
            )

            print(
                f"{name}: "
                f"{improvement:+.4f} log-loss improvement"
            )

        print(
            "\nONE-PREDICTION-PER-CONTRACT ANALYSIS"
        )

        print("=" * 60)

        threshold_results = {}

        for name in self.MODEL_NAMES:

            print(f"\n{name.upper()}")

            threshold_results[name] = (
                self.analyze_thresholds(
                    final["metadata"],
                    final["predictions"][name]
                )
            )

        predictions = final[
            "metadata"
        ].copy()

        for name in self.MODEL_NAMES:

            column = (
                name.lower()
                .replace(" ", "_")
            )

            predictions[
                f"probability_{column}"
            ] = final["predictions"][name]

        predictions.to_csv(
            "data/holdout_predictions_v3.csv"
        )

        bundle = {
            "selected_model": best_name,
            "models": final["models"],
            "calibrators": final["calibrators"],
            "features": final["features"],
            "ensemble_weights": {
                "Statistical": 1 / 3,
                "Logistic Regression": 1 / 3,
                "XGBoost": 1 / 3
            },
            "target_type": "actual_kalshi_outcome",
            "series_ticker": "KXETH15M",
            "contract_interval_minutes": 15,
            "opening_minute_excluded": True,
            "live_trading_approved": False
        }

        joblib.dump(
            bundle,
            self.model_directory /
            "best_model_v3.joblib"
        )

        report = {
            "selected_model": best_name,
            "candidate_features": len(X.columns),
            "selected_features": final["features"],
            "walk_forward_results": fold_results,
            "walk_forward_averages": averages,
            "holdout_metrics": final["metrics"],
            "holdout_baseline": final["baseline"],
            "threshold_results": threshold_results,
            "holdout_contracts": int(
                final["metadata"]["ticker"].nunique()
            ),
            "live_trading_approved": False
        }

        with open(
            self.model_directory /
            "training_report_v3.json",
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                report,
                file,
                indent=2
            )

        print("\nFILES SAVED")
        print("-" * 60)

        print("models/best_model_v3.joblib")
        print("models/training_report_v3.json")
        print("data/holdout_predictions_v3.csv")

        print(
            f"\nTotal training time: "
            f"{(time.time() - started) / 60:.2f} minutes"
        )

        print("\nV3 model training complete.")


if __name__ == "__main__":

    print("=" * 60)
    print("ETH KALSHI BOT - V3 MODEL TRAINING")
    print("=" * 60)

    trainer = KalshiModelTrainer()

    trainer.train()
