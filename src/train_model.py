import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    log_loss,
    brier_score_loss
)

from xgboost import XGBClassifier


class ModelTrainer:

    def __init__(self):

        self.data_path = Path(
            "data/training_dataset.csv"
        )

        self.model_dir = Path("models")
        self.model_dir.mkdir(exist_ok=True)

    def load_dataset(self):

        df = pd.read_csv(self.data_path)

        df["timestamp"] = pd.to_datetime(
            df["timestamp"], utc=True
        )

        df = (
            df.set_index("timestamp")
            .sort_index()
        )

        features = [
            col for col in df.columns
            if col.startswith("tf_")
        ]

        return df, features

    def split_dataset(self, df, features):

        n = len(df)

        train_end = int(n * 0.60)
        validation_end = int(n * 0.80)

        validation_start = df.index[train_end]
        test_start = df.index[validation_end]

        # Prevent overlapping future labels
        # from crossing split boundaries.
        horizon = pd.Timedelta(minutes=15)

        train = df[
            df.index + horizon < validation_start
        ]

        validation = df[
            (df.index >= validation_start) &
            (df.index + horizon < test_start)
        ]

        test = df[
            df.index >= test_start
        ]

        return (
            train[features],
            train["target"],
            validation[features],
            validation["target"],
            test[features],
            test["target"]
        )

    def get_models(self):

        return {

            "Logistic Regression": Pipeline([
                (
                    "scaler",
                    StandardScaler()
                ),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=2000,
                        random_state=42
                    )
                )
            ]),

            "Random Forest": RandomForestClassifier(
                n_estimators=200,
                max_depth=8,
                min_samples_leaf=30,
                max_features="sqrt",
                random_state=42,
                n_jobs=4
            ),

            "XGBoost": XGBClassifier(
                n_estimators=200,
                max_depth=4,
                learning_rate=0.03,
                subsample=0.8,
                colsample_bytree=0.8,
                min_child_weight=10,
                reg_alpha=0.1,
                reg_lambda=2.0,
                objective="binary:logistic",
                eval_metric="logloss",
                tree_method="hist",
                random_state=42,
                n_jobs=4
            )
        }

    def evaluate(self, model, X, y):

        probabilities = model.predict_proba(X)[:, 1]

        predictions = (
            probabilities >= 0.50
        ).astype(int)

        return {
            "accuracy": float(
                accuracy_score(y, predictions)
            ),
            "precision": float(
                precision_score(
                    y, predictions,
                    zero_division=0
                )
            ),
            "recall": float(
                recall_score(
                    y, predictions,
                    zero_division=0
                )
            ),
            "f1": float(
                f1_score(
                    y, predictions,
                    zero_division=0
                )
            ),
            "roc_auc": float(
                roc_auc_score(y, probabilities)
            ),
            "log_loss": float(
                log_loss(y, probabilities)
            ),
            "brier_score": float(
                brier_score_loss(y, probabilities)
            )
        }

    def print_metrics(self, metrics):

        print(
            f"Accuracy: "
            f"{metrics['accuracy']:.2%}"
        )

        print(
            f"Precision: "
            f"{metrics['precision']:.2%}"
        )

        print(
            f"Recall: "
            f"{metrics['recall']:.2%}"
        )

        print(
            f"F1 Score: "
            f"{metrics['f1']:.4f}"
        )

        print(
            f"ROC AUC: "
            f"{metrics['roc_auc']:.4f}"
        )

        print(
            f"Log Loss: "
            f"{metrics['log_loss']:.4f}"
        )

        print(
            f"Brier Score: "
            f"{metrics['brier_score']:.4f}"
        )

    def train(self):

        df, features = self.load_dataset()

        (
            X_train,
            y_train,
            X_validation,
            y_validation,
            X_test,
            y_test
        ) = self.split_dataset(df, features)

        print("\nDATASET SPLIT")
        print("-" * 45)

        print(f"Features: {len(features)}")
        print(f"Training: {len(X_train):,}")
        print(f"Validation: {len(X_validation):,}")
        print(f"Testing: {len(X_test):,}")

        # Baseline learned only from training data.
        baseline_probability = float(y_train.mean())

        baseline_prediction = int(
            baseline_probability >= 0.50
        )

        baseline_accuracy = accuracy_score(
            y_test,
            np.full(
                len(y_test),
                baseline_prediction
            )
        )

        baseline_log_loss = log_loss(
            y_test,
            np.full(
                len(y_test),
                baseline_probability
            )
        )

        models = self.get_models()
        results = {}
        trained_models = {}

        for name, model in models.items():

            print(f"\nTRAINING: {name}")
            print("-" * 45)

            start = time.perf_counter()

            model.fit(X_train, y_train)

            metrics = self.evaluate(
                model,
                X_validation,
                y_validation
            )

            elapsed = time.perf_counter() - start

            metrics["training_seconds"] = elapsed

            results[name] = metrics
            trained_models[name] = model

            print("Validation results:")
            self.print_metrics(metrics)

            print(
                f"Training time: {elapsed:.2f}s"
            )

        # Select by validation log loss.
        best_name = min(
            results,
            key=lambda name: results[name]["log_loss"]
        )

        best_model = trained_models[best_name]

        print("\nSELECTED MODEL")
        print("-" * 45)
        print(best_name)

        test_metrics = self.evaluate(
            best_model,
            X_test,
            y_test
        )

        print("\nUNSEEN TEST RESULTS")
        print("-" * 45)

        self.print_metrics(test_metrics)

        print("\nBASELINE COMPARISON")
        print("-" * 45)

        print(
            f"Baseline accuracy: "
            f"{baseline_accuracy:.2%}"
        )

        print(
            f"Baseline log loss: "
            f"{baseline_log_loss:.4f}"
        )

        print(
            f"Model accuracy: "
            f"{test_metrics['accuracy']:.2%}"
        )

        print(
            f"Accuracy difference: "
            f"{(test_metrics['accuracy'] - baseline_accuracy) * 100:+.2f} percentage points"
        )

        # Save research model and metadata.
        artifact = {
            "model": best_model,
            "model_name": best_name,
            "features": features,
            "prediction_horizon_minutes": 15,
            "target_type": "rolling_eth_direction",
            "live_trading_approved": False
        }

        joblib.dump(
            artifact,
            self.model_dir / "best_model.joblib"
        )

        report = {
            "selected_model": best_name,
            "validation_results": results,
            "test_results": test_metrics,
            "baseline_accuracy": float(
                baseline_accuracy
            ),
            "baseline_log_loss": float(
                baseline_log_loss
            ),
            "training_samples": len(X_train),
            "validation_samples": len(X_validation),
            "test_samples": len(X_test),
            "feature_count": len(features),
            "live_trading_approved": False
        }

        with open(
            self.model_dir / "training_report.json",
            "w"
        ) as file:

            json.dump(report, file, indent=4)

        print("\nFILES SAVED")
        print("-" * 45)

        print("models/best_model.joblib")
        print("models/training_report.json")

        print("\nModel training complete.")


if __name__ == "__main__":

    print("=" * 55)
    print("ETH KALSHI BOT - MACHINE LEARNING TRAINING")
    print("=" * 55)

    trainer = ModelTrainer()
    trainer.train()
