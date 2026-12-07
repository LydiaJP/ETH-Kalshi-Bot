from pathlib import Path

import numpy as np
import pandas as pd

from scipy.special import ndtr


class PredictionEvaluator:

    def __init__(self):

        self.path = Path(
            "data/holdout_predictions_v2.csv"
        )

        self.thresholds = [
            0.65, 0.70, 0.75,
            0.80, 0.85, 0.90
        ]

    def load_predictions(self):

        df = pd.read_csv(self.path)

        df["timestamp"] = pd.to_datetime(
            df["timestamp"], utc=True
        )

        df["contract_end"] = pd.to_datetime(
            df["contract_end"], utc=True
        )

        df = df.sort_values("timestamp")

        df["model_probability"] = (
            df["probability_up"]
        )

        df["baseline_probability"] = ndtr(
            df["contract_normalized_distance"]
        )

        return df

    def evaluate_threshold(
        self, df, probability_column, threshold
    ):

        data = df.copy()

        probability = data[probability_column]

        data["confidence"] = np.maximum(
            probability,
            1 - probability
        )

        data["prediction"] = (
            probability >= 0.5
        ).astype(int)

        # Select the first qualifying prediction
        # for each contract, without looking ahead.
        selected = (
            data[data["confidence"] >= threshold]
            .sort_values("timestamp")
            .drop_duplicates(
                subset="contract_end",
                keep="first"
            )
            .copy()
        )

        if selected.empty:
            return None

        selected["correct"] = (
            selected["prediction"] ==
            selected["target"]
        ).astype(int)

        accuracy = selected["correct"].mean()

        return {
            "threshold": threshold,
            "contracts": len(selected),
            "coverage": (
                len(selected) /
                df["contract_end"].nunique()
            ),
            "accuracy": accuracy,
            "average_confidence": (
                selected["confidence"].mean()
            ),
            "calibration_gap": (
                accuracy -
                selected["confidence"].mean()
            ),
            "average_minutes_remaining": (
                selected[
                    "contract_minutes_remaining"
                ].mean()
            ),
            "correct": int(
                selected["correct"].sum()
            ),
            "incorrect": int(
                (1 - selected["correct"]).sum()
            )
        }

    def compare_models(self, df):

        results = []

        for name, column in [
            ("XGBoost", "model_probability"),
            ("Statistical", "baseline_probability")
        ]:

            print(f"\n{name.upper()}")
            print("-" * 60)

            for threshold in self.thresholds:

                result = self.evaluate_threshold(
                    df, column, threshold
                )

                if result is None:
                    continue

                result["model"] = name

                results.append(result)

                print(
                    f"Threshold: {threshold:.0%} | "
                    f"Contracts: {result['contracts']:,} | "
                    f"Accuracy: {result['accuracy']:.2%}"
                )

                print(
                    f"  Average confidence: "
                    f"{result['average_confidence']:.2%}"
                )

                print(
                    f"  Calibration gap: "
                    f"{result['calibration_gap']:+.2%}"
                )

                print(
                    f"  Average minutes remaining: "
                    f"{result['average_minutes_remaining']:.2f}"
                )

                print(
                    f"  Correct: {result['correct']:,} | "
                    f"Incorrect: {result['incorrect']:,}"
                )

        return pd.DataFrame(results)

    def evaluate_calibration(self, df):

        print("\nPROBABILITY CALIBRATION REPORT")
        print("-" * 60)

        for name, column in [
            ("XGBoost", "model_probability"),
            ("Statistical", "baseline_probability")
        ]:

            probability = df[column]

            confidence = np.maximum(
                probability,
                1 - probability
            )

            prediction = (
                probability >= 0.5
            ).astype(int)

            calibration = pd.DataFrame({
                "confidence": confidence,
                "correct": (
                    prediction == df["target"]
                ).astype(int),
                "contract_end": df["contract_end"]
            })

            calibration["bucket"] = pd.cut(
                calibration["confidence"],
                bins=[
                    0.50, 0.55, 0.60,
                    0.65, 0.70, 0.75,
                    0.80, 0.85, 0.90,
                    0.95, 1.00
                ],
                include_lowest=True
            )

            report = calibration.groupby(
                "bucket",
                observed=True
            ).agg(
                samples=("correct", "count"),
                contracts=("contract_end", "nunique"),
                mean_confidence=("confidence", "mean"),
                actual_accuracy=("correct", "mean")
            )

            report["calibration_gap"] = (
                report["actual_accuracy"] -
                report["mean_confidence"]
            )

            print(f"\n{name}")
            print(report.round(4).to_string())

    def compare_fixed_times(self, df):

        print("\nFIXED-TIME BASELINE COMPARISON")
        print("-" * 60)

        results = []

        for minute in range(15, 0, -1):

            subset = df[
                df["contract_minutes_remaining"]
                == minute
            ]

            if subset.empty:
                continue

            model_correct = (
                (
                    subset["model_probability"] >= 0.5
                ).astype(int) == subset["target"]
            )

            baseline_correct = (
                (
                    subset["baseline_probability"] >= 0.5
                ).astype(int) == subset["target"]
            )

            model_accuracy = model_correct.mean()

            baseline_accuracy = (
                baseline_correct.mean()
            )

            results.append({
                "minutes_remaining": minute,
                "samples": len(subset),
                "model_accuracy": model_accuracy,
                "baseline_accuracy": baseline_accuracy,
                "difference": (
                    model_accuracy - baseline_accuracy
                )
            })

        report = pd.DataFrame(results)

        print(report.round(4).to_string(index=False))

        report.to_csv(
            "data/fixed_time_comparison.csv",
            index=False
        )

    def run(self):

        df = self.load_predictions()

        print("\nEVALUATION DATASET")
        print("-" * 60)

        print(f"Predictions: {len(df):,}")

        print(
            f"Unique contracts: "
            f"{df['contract_end'].nunique():,}"
        )

        print("\nONE-PREDICTION-PER-CONTRACT ANALYSIS")

        results = self.compare_models(df)

        self.evaluate_calibration(df)

        self.compare_fixed_times(df)

        results.to_csv(
            "data/strategy_evaluation.csv",
            index=False
        )

        print("\nFILES SAVED")
        print("-" * 60)

        print("data/strategy_evaluation.csv")
        print("data/fixed_time_comparison.csv")

        print("\nPrediction evaluation complete.")


if __name__ == "__main__":

    print("=" * 60)
    print("ETH KALSHI BOT - PREDICTION EVALUATION")
    print("=" * 60)

    evaluator = PredictionEvaluator()
    evaluator.run()
