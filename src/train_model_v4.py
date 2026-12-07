import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scipy.special import expit, logit

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    roc_auc_score,
    log_loss,
    brier_score_loss
)

from xgboost import XGBClassifier


class MarketAwareModelTrainer:

    RANDOM_STATE = 42
    N_FOLDS = 5
    MAX_FEATURES = 120
    N_JOBS = 4

    MODEL_NAMES = [
        "Raw Market",
        "Calibrated Market",
        "ETH Only",
        "Kalshi Only",
        "Combined",
        "Market Correction"
    ]

    def __init__(self):

        self.data_dir = Path("data")
        self.model_dir = Path("models")

        self.model_dir.mkdir(
            parents=True,
            exist_ok=True
        )

    @staticmethod
    def clip_probability(probability):

        return np.clip(
            np.asarray(probability),
            0.0001,
            0.9999
        )

    def probability_logits(self, probability):

        return logit(
            self.clip_probability(probability)
        )

    def load_dataset(self):

        print("\nLOADING V4 DATASET")
        print("=" * 65)

        df = pd.read_pickle(
            self.data_dir
            / "training_dataset_v4.pkl"
        )

        for column in [
            "timestamp",
            "contract_start",
            "contract_end",
            "settlement_ts"
        ]:

            df[column] = pd.to_datetime(
                df[column],
                utc=True
            )

        df = df.sort_values(
            "timestamp"
        ).reset_index(drop=True)

        features = pd.read_csv(
            self.data_dir
            / "feature_columns_v4.csv"
        )["feature"].tolist()

        forbidden = {
            "target",
            "ticker",
            "timestamp",
            "contract_start",
            "contract_end",
            "settlement_ts",
            "expiration_value",
            "result",
            "settlement_value",
            "settlement_value_dollars"
        }

        if forbidden.intersection(features):

            raise RuntimeError(
                "Forbidden model features detected."
            )

        if df.duplicated([
            "ticker",
            "timestamp"
        ]).any():

            raise RuntimeError(
                "Duplicate observations detected."
            )

        if not df["target"].isin([0, 1]).all():

            raise RuntimeError(
                "Invalid target values."
            )

        if not (
            df["timestamp"]
            < df["contract_end"]
        ).all():

            raise RuntimeError(
                "Post-expiration observations."
            )

        eth_features = [
            column
            for column in features
            if not column.startswith(
                ("kalshi_", "cross_")
            )
        ]

        market_features = [
            column
            for column in features
            if column.startswith("kalshi_")
            or column.startswith("time_")
            or column in [
                "contract_minutes_remaining",
                "contract_elapsed_fraction"
            ]
        ]

        metadata_columns = [
            "timestamp",
            "ticker",
            "contract_start",
            "contract_end",
            "settlement_ts",
            "contract_minutes_remaining",
            "reference_price",
            "strike_price",
            "target",
            "kalshi_probability",
            "kalshi_yes_bid",
            "kalshi_yes_ask",
            "kalshi_no_bid",
            "kalshi_no_ask",
            "kalshi_spread",
            "kalshi_log_volume",
            "kalshi_log_open_interest"
        ]

        metadata = df[
            metadata_columns
        ].copy()

        X = df[features].astype(
            np.float32
        )

        y = df["target"].astype(int)

        feature_groups = {
            "ETH Only": eth_features,
            "Kalshi Only": market_features,
            "Combined": features,
            "Market Correction": features
        }

        print(f"Observations: {len(df):,}")

        print(
            f"Contracts: "
            f"{df['ticker'].nunique():,}"
        )

        print(
            f"Candidate features: "
            f"{len(features):,}"
        )

        print(
            f"ETH-only candidates: "
            f"{len(eth_features):,}"
        )

        print(
            f"Kalshi-only candidates: "
            f"{len(market_features):,}"
        )

        return X, y, metadata, feature_groups

    @staticmethod
    def contract_weights(metadata):

        counts = metadata.groupby(
            "ticker"
        )["ticker"].transform("size")

        weights = 1.0 / counts.to_numpy()

        return weights / weights.mean()

    def create_folds(self, metadata):

        contracts = pd.Index(
            metadata["contract_end"]
            .drop_duplicates()
            .sort_values()
        )

        holdout_start = int(
            len(contracts) * 0.90
        )

        development = contracts[
            :holdout_start
        ]

        holdout = contracts[
            holdout_start:
        ]

        initial = int(
            len(development) * 0.40
        )

        boundaries = np.linspace(
            initial,
            len(development),
            self.N_FOLDS + 1,
            dtype=int
        )

        folds = []

        for i in range(self.N_FOLDS):

            start = boundaries[i]
            end = boundaries[i + 1]

            middle = start + (
                end - start
            ) // 2

            folds.append({
                "train": development[:start],
                "calibration": development[
                    start:middle
                ],
                "test": development[
                    middle:end
                ]
            })

        final_boundary = int(
            len(development) * 0.90
        )

        final_fold = {
            "train": development[
                :final_boundary
            ],
            "calibration": development[
                final_boundary:
            ],
            "test": holdout
        }

        print("\nCHRONOLOGICAL SPLIT")
        print("=" * 65)

        print(
            f"Development contracts: "
            f"{len(development):,}"
        )

        print(
            f"Historical holdout contracts: "
            f"{len(holdout):,}"
        )

        print(
            f"Walk-forward folds: "
            f"{len(folds)}"
        )

        return folds, final_fold

    def get_split(
        self,
        X,
        y,
        metadata,
        fold
    ):

        train_mask = metadata[
            "contract_end"
        ].isin(fold["train"])

        cal_mask = metadata[
            "contract_end"
        ].isin(fold["calibration"])

        test_mask = metadata[
            "contract_end"
        ].isin(fold["test"])

        first_calibration = metadata.loc[
            cal_mask,
            "timestamp"
        ].min()

        first_test = metadata.loc[
            test_mask,
            "timestamp"
        ].min()

        # Only train on contracts whose outcomes
        # were available before calibration.
        train_mask &= (
            metadata["settlement_ts"]
            < first_calibration
        )

        # Only calibrate on outcomes available
        # before the test period.
        cal_mask &= (
            metadata["settlement_ts"]
            < first_test
        )

        result = {}

        for name, mask in [
            ("train", train_mask),
            ("calibration", cal_mask),
            ("test", test_mask)
        ]:

            result[name] = {
                "X": X.loc[mask],
                "y": y.loc[mask],
                "metadata": metadata.loc[
                    mask
                ].copy()
            }

            if result[name]["y"].empty:

                raise RuntimeError(
                    f"Empty {name} split."
                )

            if result[name]["y"].nunique() < 2:

                raise RuntimeError(
                    f"Only one class in {name}."
                )

            result[name]["weights"] = (
                self.contract_weights(
                    result[name]["metadata"]
                )
            )

        return result

    def make_model(
        self,
        n_estimators=250,
        max_depth=4,
        learning_rate=0.03
    ):

        return XGBClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=20,
            reg_alpha=0.2,
            reg_lambda=3.0,
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            random_state=self.RANDOM_STATE,
            n_jobs=self.N_JOBS
        )

    def select_features(
        self,
        train,
        candidates,
        market_correction=False
    ):

        if len(candidates) <= self.MAX_FEATURES:

            return list(candidates)

        selector = self.make_model(
            n_estimators=60,
            max_depth=3,
            learning_rate=0.08
        )

        fit_kwargs = {
            "sample_weight": train["weights"]
        }

        if market_correction:

            fit_kwargs["base_margin"] = (
                self.probability_logits(
                    train["metadata"][
                        "kalshi_probability"
                    ]
                )
            )

        selector.fit(
            train["X"][candidates],
            train["y"],
            **fit_kwargs
        )

        ranking = pd.Series(
            selector.feature_importances_,
            index=candidates
        ).sort_values(
            ascending=False
        )

        selected = ranking.head(
            self.MAX_FEATURES
        ).index.tolist()

        required = [
            "contract_minutes_remaining",
            "contract_distance",
            "contract_normalized_distance",
            "kalshi_probability",
            "kalshi_spread"
        ]

        for feature in required:

            if (
                feature in candidates
                and feature not in selected
            ):

                selected.append(feature)

        return selected

    def fit_calibrator(
        self,
        probability,
        y,
        weights
    ):

        calibrator = LogisticRegression(
            C=1.0,
            max_iter=1000,
            random_state=self.RANDOM_STATE
        )

        logits = self.probability_logits(
            probability
        ).reshape(-1, 1)

        calibrator.fit(
            logits,
            y,
            sample_weight=weights
        )

        return calibrator

    def calibrate(
        self,
        calibrator,
        probability
    ):

        logits = self.probability_logits(
            probability
        ).reshape(-1, 1)

        return calibrator.predict_proba(
            logits
        )[:, 1]

    def evaluate(
        self,
        y,
        probability,
        weights
    ):

        probability = self.clip_probability(
            probability
        )

        prediction = (
            probability >= 0.5
        ).astype(int)

        return {
            "accuracy": float(
                accuracy_score(
                    y,
                    prediction,
                    sample_weight=weights
                )
            ),
            "balanced_accuracy": float(
                balanced_accuracy_score(
                    y,
                    prediction,
                    sample_weight=weights
                )
            ),
            "roc_auc": float(
                roc_auc_score(
                    y,
                    probability,
                    sample_weight=weights
                )
            ),
            "log_loss": float(
                log_loss(
                    y,
                    probability,
                    sample_weight=weights,
                    labels=[0, 1]
                )
            ),
            "brier_score": float(
                brier_score_loss(
                    y,
                    probability,
                    sample_weight=weights
                )
            )
        }

    def fit_fold(
        self,
        split,
        feature_groups
    ):

        train = split["train"]
        calibration = split["calibration"]
        test = split["test"]

        predictions = {}
        models = {}
        calibrators = {}
        selected_features = {}

        print(
            f"Training contracts: "
            f"{train['metadata']['ticker'].nunique():,}"
        )

        print(
            f"Calibration contracts: "
            f"{calibration['metadata']['ticker'].nunique():,}"
        )

        print(
            f"Test contracts: "
            f"{test['metadata']['ticker'].nunique():,}"
        )

        # -----------------------------------
        # A. RAW MARKET BENCHMARK
        # -----------------------------------

        predictions["Raw Market"] = (
            test["metadata"][
                "kalshi_probability"
            ].to_numpy()
        )

        # -----------------------------------
        # B. CALIBRATED MARKET
        # -----------------------------------

        market_calibration = calibration[
            "metadata"
        ]["kalshi_probability"].to_numpy()

        calibrator = self.fit_calibrator(
            market_calibration,
            calibration["y"],
            calibration["weights"]
        )

        calibrators["Calibrated Market"] = (
            calibrator
        )

        predictions["Calibrated Market"] = (
            self.calibrate(
                calibrator,
                predictions["Raw Market"]
            )
        )

        # -----------------------------------
        # C-F. MACHINE LEARNING MODELS
        # -----------------------------------

        for name in [
            "ETH Only",
            "Kalshi Only",
            "Combined",
            "Market Correction"
        ]:

            print(f"\nTraining {name}...")

            correction = (
                name == "Market Correction"
            )

            candidates = feature_groups[name]

            selected = self.select_features(
                train,
                candidates,
                market_correction=correction
            )

            selected_features[name] = selected

            model = self.make_model()

            fit_kwargs = {
                "sample_weight": train["weights"]
            }

            calibration_kwargs = {}
            test_kwargs = {}

            if correction:

                # XGBoost starts from the
                # market's log-odds instead
                # of a constant base score.

                fit_kwargs["base_margin"] = (
                    self.probability_logits(
                        train["metadata"][
                            "kalshi_probability"
                        ]
                    )
                )

                calibration_kwargs[
                    "base_margin"
                ] = self.probability_logits(
                    calibration["metadata"][
                        "kalshi_probability"
                    ]
                )

                test_kwargs[
                    "base_margin"
                ] = self.probability_logits(
                    test["metadata"][
                        "kalshi_probability"
                    ]
                )

            model.fit(
                train["X"][selected],
                train["y"],
                **fit_kwargs
            )

            raw_calibration = (
                model.predict_proba(
                    calibration["X"][selected],
                    **calibration_kwargs
                )[:, 1]
            )

            raw_test = model.predict_proba(
                test["X"][selected],
                **test_kwargs
            )[:, 1]

            calibrator = self.fit_calibrator(
                raw_calibration,
                calibration["y"],
                calibration["weights"]
            )

            predictions[name] = (
                self.calibrate(
                    calibrator,
                    raw_test
                )
            )

            models[name] = model
            calibrators[name] = calibrator

            print(
                f"Selected features: "
                f"{len(selected)}"
            )

        metrics = {}

        for name, probability in (
            predictions.items()
        ):

            metrics[name] = self.evaluate(
                test["y"],
                probability,
                test["weights"]
            )

        return {
            "models": models,
            "calibrators": calibrators,
            "selected_features": selected_features,
            "predictions": predictions,
            "metadata": test["metadata"],
            "weights": test["weights"],
            "metrics": metrics
        }

    def print_metrics(self, metrics):

        table = pd.DataFrame(
            metrics
        ).T

        table = table.sort_values(
            "log_loss"
        )

        baseline = metrics[
            "Raw Market"
        ]["log_loss"]

        table["log_loss_improvement"] = (
            baseline - table["log_loss"]
        )

        print(
            table.round(6).to_string()
        )

    def analyze_time_remaining(
        self,
        result
    ):

        metadata = result["metadata"]

        records = []

        for minutes in sorted(
            metadata[
                "contract_minutes_remaining"
            ].unique(),
            reverse=True
        ):

            mask = (
                metadata[
                    "contract_minutes_remaining"
                ].to_numpy() == minutes
            )

            y = metadata[
                "target"
            ].to_numpy()[mask]

            if len(np.unique(y)) < 2:

                continue

            row = {
                "minutes_remaining": minutes,
                "observations": int(mask.sum())
            }

            for name, probability in (
                result["predictions"].items()
            ):

                p = self.clip_probability(
                    probability[mask]
                )

                row[
                    f"{name}_log_loss"
                ] = log_loss(
                    y,
                    p,
                    labels=[0, 1]
                )

                row[
                    f"{name}_accuracy"
                ] = accuracy_score(
                    y,
                    p >= 0.5
                )

            records.append(row)

        return pd.DataFrame(records)

    def analyze_probability_disagreement(
        self,
        result,
        selected_model
    ):

        metadata = result[
            "metadata"
        ].copy()

        metadata["model_probability"] = (
            result["predictions"][
                selected_model
            ]
        )

        metadata["market_probability"] = (
            result["predictions"][
                "Raw Market"
            ]
        )

        metadata["disagreement"] = (
            metadata["model_probability"]
            - metadata["market_probability"]
        ).abs()

        records = []

        for threshold in [
            0.01,
            0.02,
            0.03,
            0.05,
            0.08,
            0.10
        ]:

            eligible = metadata[
                metadata["disagreement"]
                >= threshold
            ].copy()

            # First qualifying observation
            # per contract, not repeated rows.

            eligible = (
                eligible.sort_values(
                    "timestamp"
                ).drop_duplicates(
                    "ticker",
                    keep="first"
                )
            )

            if eligible.empty:

                continue

            y = eligible["target"]

            model_p = self.clip_probability(
                eligible["model_probability"]
            )

            market_p = self.clip_probability(
                eligible["market_probability"]
            )

            model_loss = log_loss(
                y,
                model_p,
                labels=[0, 1]
            )

            market_loss = log_loss(
                y,
                market_p,
                labels=[0, 1]
            )

            records.append({
                "threshold": threshold,
                "contracts": len(eligible),
                "model_accuracy": accuracy_score(
                    y,
                    model_p >= 0.5
                ),
                "market_accuracy": accuracy_score(
                    y,
                    market_p >= 0.5
                ),
                "model_log_loss": model_loss,
                "market_log_loss": market_loss,
                "log_loss_improvement": (
                    market_loss - model_loss
                ),
                "average_disagreement": (
                    eligible["disagreement"].mean()
                ),
                "average_minutes_remaining": (
                    eligible[
                        "contract_minutes_remaining"
                    ].mean()
                )
            })

        return pd.DataFrame(records)

    def save_results(
        self,
        final_result,
        selected_model,
        fold_metrics,
        averages
    ):

        predictions = final_result[
            "metadata"
        ].copy()

        for name, probability in (
            final_result["predictions"].items()
        ):

            column = (
                "probability_"
                + name.lower().replace(" ", "_")
            )

            predictions[column] = probability

        predictions["probability_selected"] = (
            final_result["predictions"][
                selected_model
            ]
        )

        predictions.to_csv(
            self.data_dir
            / "holdout_predictions_v4.csv",
            index=False
        )

        bundle = {
            "version": 4,
            "selected_model": selected_model,
            "models": final_result["models"],
            "calibrators": (
                final_result["calibrators"]
            ),
            "selected_features": (
                final_result["selected_features"]
            ),
            "target_type": (
                "actual_kalshi_outcome"
            ),
            "series_ticker": "KXETH15M",
            "contract_interval_minutes": 15,
            "market_correction_uses_base_margin": True,
            "probability_clip": [0.0001, 0.9999],
            "live_trading_approved": False
        }

        joblib.dump(
            bundle,
            self.model_dir
            / "best_model_v4.joblib",
            compress=3
        )

        report = {
            "version": 4,
            "selected_model": selected_model,
            "walk_forward_results": fold_metrics,
            "walk_forward_averages": averages,
            "holdout_metrics": (
                final_result["metrics"]
            ),
            "selected_features": (
                final_result["selected_features"]
            ),
            "holdout_contracts": int(
                predictions["ticker"].nunique()
            ),
            "holdout_observations": int(
                len(predictions)
            ),
            "holdout_previously_examined": True,
            "live_trading_approved": False
        }

        with open(
            self.model_dir
            / "training_report_v4.json",
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                report,
                file,
                indent=2
            )

        importance_records = []

        for name, model in (
            final_result["models"].items()
        ):

            features = final_result[
                "selected_features"
            ][name]

            for feature, importance in zip(
                features,
                model.feature_importances_
            ):

                importance_records.append({
                    "model": name,
                    "feature": feature,
                    "importance": float(importance)
                })

        importance = pd.DataFrame(
            importance_records
        ).sort_values(
            ["model", "importance"],
            ascending=[True, False]
        )

        importance.to_csv(
            self.data_dir
            / "feature_importance_v4.csv",
            index=False
        )

        print("\nFILES SAVED")
        print("=" * 65)

        for path in [
            self.model_dir
            / "best_model_v4.joblib",

            self.model_dir
            / "training_report_v4.json",

            self.data_dir
            / "holdout_predictions_v4.csv",

            self.data_dir
            / "feature_importance_v4.csv"
        ]:

            print(path)

    def run(self):

        started = time.time()

        X, y, metadata, feature_groups = (
            self.load_dataset()
        )

        folds, final_fold = (
            self.create_folds(metadata)
        )

        fold_metrics = []

        # -----------------------------------
        # WALK-FORWARD VALIDATION
        # -----------------------------------

        for number, fold in enumerate(
            folds,
            start=1
        ):

            print(
                f"\nWALK-FORWARD FOLD "
                f"{number}/{self.N_FOLDS}"
            )

            print("=" * 65)

            split = self.get_split(
                X,
                y,
                metadata,
                fold
            )

            result = self.fit_fold(
                split,
                feature_groups
            )

            self.print_metrics(
                result["metrics"]
            )

            fold_metrics.append(
                result["metrics"]
            )

            del split
            del result

        averages = {}

        for name in self.MODEL_NAMES:

            averages[name] = {}

            for metric in [
                "accuracy",
                "balanced_accuracy",
                "roc_auc",
                "log_loss",
                "brier_score"
            ]:

                averages[name][metric] = float(
                    np.mean([
                        fold[name][metric]
                        for fold in fold_metrics
                    ])
                )

        print("\nWALK-FORWARD AVERAGES")
        print("=" * 65)

        self.print_metrics(averages)

        selected_model = min(
            averages,
            key=lambda name: averages[
                name
            ]["log_loss"]
        )

        print(
            f"\nSelected model: "
            f"{selected_model}"
        )

        # -----------------------------------
        # FINAL HISTORICAL HOLDOUT
        # -----------------------------------

        print("\nFINAL HISTORICAL HOLDOUT")
        print("=" * 65)

        final_split = self.get_split(
            X,
            y,
            metadata,
            final_fold
        )

        final_result = self.fit_fold(
            final_split,
            feature_groups
        )

        self.print_metrics(
            final_result["metrics"]
        )

        market_loss = final_result[
            "metrics"
        ]["Raw Market"]["log_loss"]

        selected_loss = final_result[
            "metrics"
        ][selected_model]["log_loss"]

        improvement = (
            market_loss - selected_loss
        )

        print("\nMARKET BENCHMARK COMPARISON")
        print("=" * 65)

        print(
            f"Selected model: "
            f"{selected_model}"
        )

        print(
            f"Raw market log loss: "
            f"{market_loss:.6f}"
        )

        print(
            f"Selected model log loss: "
            f"{selected_loss:.6f}"
        )

        print(
            f"Absolute improvement: "
            f"{improvement:.6f}"
        )

        print(
            f"Relative improvement: "
            f"{improvement / market_loss:.2%}"
        )

        if improvement > 0:

            print(
                "Historical improvement "
                "over raw market detected."
            )

        else:

            print(
                "No historical improvement "
                "over raw market."
            )

        # -----------------------------------
        # TIME REMAINING ANALYSIS
        # -----------------------------------

        timing = self.analyze_time_remaining(
            final_result
        )

        timing.to_csv(
            self.data_dir
            / "time_remaining_analysis_v4.csv",
            index=False
        )

        print("\nPERFORMANCE BY MINUTES REMAINING")
        print("=" * 65)

        display_columns = list(dict.fromkeys([
            "minutes_remaining",
            "observations",
            "Raw Market_log_loss",
            f"{selected_model}_log_loss",
            "Raw Market_accuracy",
            f"{selected_model}_accuracy"
        ]))

        print(
            timing[display_columns]
            .round(6)
            .to_string(index=False)
        )

        # -----------------------------------
        # PROBABILITY DISAGREEMENT
        # -----------------------------------

        disagreement = (
            self.analyze_probability_disagreement(
                final_result,
                selected_model
            )
        )

        disagreement.to_csv(
            self.data_dir
            / "probability_disagreement_v4.csv",
            index=False
        )

        print("\nPROBABILITY DISAGREEMENT ANALYSIS")
        print("=" * 65)

        if disagreement.empty:

            print(
                "No qualifying disagreements."
            )

        else:

            print(
                disagreement.round(6)
                .to_string(index=False)
            )

        self.save_results(
            final_result,
            selected_model,
            fold_metrics,
            averages
        )

        elapsed = time.time() - started

        print(
            f"\nRuntime: "
            f"{elapsed / 60:.2f} minutes"
        )

        print(
            "Live trading approved: False"
        )

        print(
            "V4 model training complete."
        )


if __name__ == "__main__":

    print("=" * 65)
    print("ETH KALSHI BOT - V4 MODEL TRAINING")
    print("=" * 65)

    trainer = MarketAwareModelTrainer()

    trainer.run()
