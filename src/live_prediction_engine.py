import time
import json
import argparse
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.live_feature_engineering import (
    LiveFeatureEngineering
)


class LivePredictionEngine:

    MODEL_NAMES = [
        "Raw Market",
        "Calibrated Market",
        "ETH Only",
        "Kalshi Only",
        "Combined",
        "Market Correction"
    ]

    ML_MODELS = [
        "ETH Only",
        "Kalshi Only",
        "Combined",
        "Market Correction"
    ]

    RESEARCH_MODEL = "Market Correction"

    EXPECTED_FEATURES = 566
    REFRESH_SECONDS = 5
    PARITY_TOLERANCE = 1e-6

    def __init__(self):

        self.model_path = Path(
            "models/best_model_v4.joblib"
        )

        self.directory = Path(
            "data/live/predictions"
        )

        self.directory.mkdir(
            parents=True,
            exist_ok=True
        )

        self.archive_directory = (
            self.directory / "contracts"
        )

        self.archive_directory.mkdir(
            parents=True,
            exist_ok=True
        )

        self.feature_columns = pd.read_csv(
            "data/feature_columns_v4.csv"
        )["feature"].tolist()

        self.bundle = None
        self.models = {}
        self.calibrators = {}
        self.selected_features = {}

        self.selected_model = None
        self.clip_bounds = None

        self.feature_engine = None

        self.last_prediction_key = None

        self.successful_predictions = 0
        self.failed_predictions = 0

        self.parity_passed = False

        self.logger = self.create_logger()

        self.load_model()

    # =========================================
    # 1. LOGGING AND UTILITIES
    # =========================================

    def create_logger(self):

        Path("logs").mkdir(
            parents=True,
            exist_ok=True
        )

        logger = logging.getLogger(
            "LivePredictionEngine"
        )

        logger.setLevel(logging.INFO)

        if not logger.handlers:

            handler = logging.FileHandler(
                "logs/live_prediction_engine.log",
                encoding="utf-8"
            )

            handler.setFormatter(
                logging.Formatter(
                    "%(asctime)s | %(levelname)s | "
                    "%(message)s"
                )
            )

            logger.addHandler(handler)

        return logger

    @staticmethod
    def utc_now():

        return pd.Timestamp.now(tz="UTC")

    @staticmethod
    def atomic_json(path, payload):

        temporary = path.with_suffix(".tmp")

        with open(
            temporary,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                payload,
                file,
                indent=4,
                allow_nan=False,
                default=str
            )

        temporary.replace(path)

    @staticmethod
    def atomic_csv(path, dataframe):

        temporary = path.with_suffix(".tmp")

        dataframe.to_csv(
            temporary,
            index=False
        )

        temporary.replace(path)

    def invalidate_status(self, reason):

        self.atomic_json(
            self.directory
            / "prediction_status.json",
            {
                "timestamp": (
                    self.utc_now().isoformat()
                ),
                "ready": False,
                "status": reason,
                "mode": "paper",
                "live_trading_enabled": False
            }
        )

    # =========================================
    # 2. LOAD TRAINED V4 MODELS
    # =========================================

    def load_model(self):

        if not self.model_path.exists():

            raise FileNotFoundError(
                self.model_path
            )

        self.bundle = joblib.load(
            self.model_path
        )

        if self.bundle.get("version") != 4:

            raise RuntimeError(
                "Expected V4 model bundle."
            )

        if self.bundle.get(
            "series_ticker"
        ) != "KXETH15M":

            raise RuntimeError(
                "Unexpected contract series."
            )

        if self.bundle.get(
            "contract_interval_minutes"
        ) != 15:

            raise RuntimeError(
                "Unexpected contract interval."
            )

        if self.bundle.get(
            "target_type"
        ) != "actual_kalshi_outcome":

            raise RuntimeError(
                "Incorrect prediction target."
            )

        if not self.bundle.get(
            "market_correction_uses_base_margin"
        ):

            raise RuntimeError(
                "Missing market correction configuration."
            )

        self.models = self.bundle["models"]

        self.calibrators = (
            self.bundle["calibrators"]
        )

        self.selected_features = (
            self.bundle["selected_features"]
        )

        self.selected_model = (
            self.bundle["selected_model"]
        )

        self.clip_bounds = tuple(
            self.bundle["probability_clip"]
        )

        if len(self.feature_columns) != (
            self.EXPECTED_FEATURES
        ):

            raise RuntimeError(
                "Incorrect feature schema size."
            )

        if len(set(self.feature_columns)) != (
            self.EXPECTED_FEATURES
        ):

            raise RuntimeError(
                "Duplicate feature columns."
            )

        if self.selected_model not in (
            self.MODEL_NAMES
        ):

            raise RuntimeError(
                "Unknown selected model."
            )

        print("\nLOADING V4 MODEL BUNDLE")
        print("=" * 65)

        print(
            f"Selected benchmark: "
            f"{self.selected_model}"
        )

        print(
            f"Experimental model: "
            f"{self.RESEARCH_MODEL}"
        )

        for name in self.ML_MODELS:

            if name not in self.models:

                raise RuntimeError(
                    f"Missing trained model: {name}"
                )

            if name not in self.calibrators:

                raise RuntimeError(
                    f"Missing calibrator: {name}"
                )

            columns = list(
                self.selected_features[name]
            )

            missing = (
                set(columns)
                - set(self.feature_columns)
            )

            if missing:

                raise RuntimeError(
                    f"{name} missing features: "
                    f"{sorted(missing)}"
                )

            trained_names = (
                self.models[name]
                .get_booster()
                .feature_names
            )

            if (
                trained_names is not None
                and trained_names != columns
            ):

                raise RuntimeError(
                    f"{name} feature order mismatch."
                )

            print(
                f"{name}: "
                f"{len(columns)} features loaded"
            )

        if "Calibrated Market" not in (
            self.calibrators
        ):

            raise RuntimeError(
                "Missing market calibrator."
            )

        print("Model bundle ready: True")
        print("Live trading enabled: False")

    # =========================================
    # 3. PROBABILITY TRANSFORMATIONS
    # =========================================

    def probability_logits(self, probability):

        probability = np.asarray(
            probability,
            dtype=float
        )

        probability = np.clip(
            probability,
            self.clip_bounds[0],
            self.clip_bounds[1]
        )

        return np.log(
            probability / (1 - probability)
        )

    def calibrate(self, name, probability):

        logits = self.probability_logits(
            probability
        ).reshape(-1, 1)

        return self.calibrators[
            name
        ].predict_proba(logits)[:, 1]

    # =========================================
    # 4. VALIDATE FEATURE MATRIX
    # =========================================

    def validate_matrix(self, matrix):

        if matrix.empty:

            raise RuntimeError(
                "Empty prediction matrix."
            )

        if matrix.columns.tolist() != (
            self.feature_columns
        ):

            raise RuntimeError(
                "Prediction feature order mismatch."
            )

        matrix = matrix.astype("float32")

        if np.isinf(
            matrix.to_numpy()
        ).any():

            raise RuntimeError(
                "Infinite prediction features."
            )

        market = matrix[
            "kalshi_probability"
        ]

        if (
            market.isna().any()
            or not market.between(0, 1).all()
        ):

            raise RuntimeError(
                "Invalid market probabilities."
            )

        return matrix

    # =========================================
    # 5. GENERATE ALL SIX PREDICTIONS
    # =========================================

    def predict(self, matrix):

        matrix = self.validate_matrix(
            matrix
        )

        predictions = {}

        market = matrix[
            "kalshi_probability"
        ].to_numpy()

        predictions["Raw Market"] = (
            market.astype(float)
        )

        predictions["Calibrated Market"] = (
            self.calibrate(
                "Calibrated Market",
                market
            )
        )

        for name in self.ML_MODELS:

            columns = list(
                self.selected_features[name]
            )

            X = matrix[columns]

            kwargs = {}

            if name == "Market Correction":

                kwargs["base_margin"] = (
                    self.probability_logits(
                        market
                    )
                )

            raw_probability = (
                self.models[name]
                .predict_proba(
                    X,
                    **kwargs
                )[:, 1]
            )

            predictions[name] = (
                self.calibrate(
                    name,
                    raw_probability
                )
            )

        for name, probability in (
            predictions.items()
        ):

            if not np.isfinite(
                probability
            ).all():

                raise RuntimeError(
                    f"Invalid prediction: {name}"
                )

            if not (
                (probability >= 0)
                & (probability <= 1)
            ).all():

                raise RuntimeError(
                    f"Probability outside range: "
                    f"{name}"
                )

        return predictions

    # =========================================
    # 6. HISTORICAL PREDICTION PARITY
    # =========================================

    def validate_historical_predictions(self):

        print("\nHISTORICAL PREDICTION VALIDATION")
        print("=" * 65)

        self.parity_passed = False

        historical = pd.read_pickle(
            "data/training_dataset_v4.pkl"
        )

        saved = pd.read_csv(
            "data/holdout_predictions_v4.csv"
        )

        historical["timestamp"] = (
            pd.to_datetime(
                historical["timestamp"],
                utc=True
            )
        )

        saved["timestamp"] = (
            pd.to_datetime(
                saved["timestamp"],
                utc=True
            )
        )

        prediction_columns = [
            "probability_"
            + name.lower().replace(" ", "_")
            for name in self.MODEL_NAMES
        ]

        saved = saved[
            ["ticker", "timestamp"]
            + prediction_columns
        ].copy()

        merged = historical[
            ["ticker", "timestamp"]
            + self.feature_columns
        ].merge(
            saved,
            on=["ticker", "timestamp"],
            how="inner",
            validate="one_to_one"
        )

        if len(merged) != len(saved):

            raise RuntimeError(
                "Historical prediction alignment failed."
            )

        if merged.empty:

            raise RuntimeError(
                "No historical predictions to validate."
            )

        del historical

        matrix = merged[
            self.feature_columns
        ]

        predictions = self.predict(
            matrix
        )

        records = []

        for name in self.MODEL_NAMES:

            column = (
                "probability_"
                + name.lower().replace(" ", "_")
            )

            expected = merged[
                column
            ].to_numpy(dtype=float)

            actual = predictions[name]

            difference = np.abs(
                expected - actual
            )

            matches = np.isclose(
                expected,
                actual,
                atol=self.PARITY_TOLERANCE,
                rtol=0
            )

            records.append({
                "model": name,
                "observations": len(expected),
                "matched": int(matches.sum()),
                "match_rate": float(
                    matches.mean()
                ),
                "mean_difference": float(
                    difference.mean()
                ),
                "maximum_difference": float(
                    difference.max()
                ),
                "passed": bool(matches.all())
            })

        report = pd.DataFrame(
            records
        )

        print(
            report.to_string(index=False)
        )

        self.atomic_csv(
            self.directory
            / "prediction_parity.csv",
            report
        )

        self.parity_passed = bool(
            report["passed"].all()
        )

        self.atomic_json(
            self.directory
            / "prediction_parity.json",
            {
                "observations": len(merged),
                "models": len(self.MODEL_NAMES),
                "comparisons": (
                    len(merged)
                    * len(self.MODEL_NAMES)
                ),
                "tolerance": (
                    self.PARITY_TOLERANCE
                ),
                "passed": self.parity_passed,
                "live_trading_enabled": False
            }
        )

        print(
            f"\nObservations tested: "
            f"{len(merged):,}"
        )

        print(
            f"Probability comparisons: "
            f"{len(merged) * len(self.MODEL_NAMES):,}"
        )

        print(
            f"Prediction parity passed: "
            f"{self.parity_passed}"
        )

        if not self.parity_passed:

            raise RuntimeError(
                "Historical prediction parity failed. "
                "Live inference blocked."
            )

        return report

    # =========================================
    # 7. CHECK LIVE OBSERVATION FRESHNESS
    # =========================================

    def validate_live_observation(
        self,
        status,
        dataset
    ):

        if not status.get("ready"):

            raise RuntimeError(
                "Live features are not ready."
            )

        if status.get(
            "live_trading_enabled"
        ) is not False:

            raise RuntimeError(
                "Paper-only safety check failed."
            )

        if len(dataset) != 1:

            raise RuntimeError(
                "Expected one live observation."
            )

        row = dataset.iloc[0]

        decision = pd.Timestamp(
            status["decision_time"]
        )

        generated = pd.Timestamp(
            status["generated_at"]
        )

        start = pd.Timestamp(
            status["contract_start"]
        )

        end = pd.Timestamp(
            status["contract_end"]
        )

        now = self.utc_now()

        if row["ticker"] != status["ticker"]:

            raise RuntimeError(
                "Ticker synchronization failed."
            )

        if pd.Timestamp(
            row["timestamp"]
        ) != decision:

            raise RuntimeError(
                "Timestamp synchronization failed."
            )

        if not (
            start < decision <= generated <= now < end
        ):

            raise RuntimeError(
                "Invalid live observation window."
            )

        if decision != (
            self.feature_engine.completed_boundary()
        ):

            raise RuntimeError(
                "Stale feature observation."
            )

        if (
            now - generated
        ).total_seconds() > 15:

            raise RuntimeError(
                "Feature generation is stale."
            )

        if not bool(row["valid_quote"]):

            raise RuntimeError(
                "Invalid market quote."
            )

        return decision, end

    # =========================================
    # 8. BUILD LIVE PREDICTION RECORD
    # =========================================

    def build_prediction_record(
        self,
        status,
        dataset
    ):

        started = time.monotonic()

        decision, end = (
            self.validate_live_observation(
                status,
                dataset
            )
        )

        matrix = dataset[
            self.feature_columns
        ]

        predictions = self.predict(
            matrix
        )

        probabilities = {
            name: float(values[0])
            for name, values in predictions.items()
        }

        now = self.utc_now()

        if (
            now >= end
            or decision != (
                self.feature_engine.completed_boundary()
            )
        ):

            raise RuntimeError(
                "Observation expired during inference."
            )

        correction = probabilities[
            self.RESEARCH_MODEL
        ]

        market = probabilities[
            "Raw Market"
        ]

        model_probabilities = [
            probabilities[name]
            for name in self.ML_MODELS
        ]

        yes_votes = sum(
            p >= 0.5
            for p in model_probabilities
        )

        record = {
            "timestamp": now.isoformat(),
            "decision_time": decision.isoformat(),
            "feature_generated_at": (
                status["generated_at"]
            ),
            "kalshi_received_at": (
                status["kalshi_received_at"]
            ),
            "ticker": status["ticker"],
            "contract_start": (
                status["contract_start"]
            ),
            "contract_end": (
                status["contract_end"]
            ),
            "reference_price": (
                status["reference_price"]
            ),
            "strike_price": (
                status["strike_price"]
            ),
            "distance_from_strike": (
                status["distance_from_strike"]
            ),
            "minutes_remaining_at_candle": (
                status["minutes_remaining_at_candle"]
            ),
            "seconds_remaining_now": (
                end - now
            ).total_seconds(),
            "yes_ask": status["yes_ask"],
            "no_ask": status["no_ask"],
            "spread": status["spread"],
            "statistical_probability": (
                status["statistical_probability"]
            ),
            "selected_model": (
                self.selected_model
            ),
            "research_model": (
                self.RESEARCH_MODEL
            ),
            "probability_selected": (
                probabilities[self.selected_model]
            ),
            "research_yes_probability": correction,
            "research_no_probability": (
                1 - correction
            ),
            "predicted_outcome": (
                "YES"
                if correction >= 0.5
                else "NO"
            ),
            "directional_confidence": max(
                correction,
                1 - correction
            ),
            "market_correction": (
                correction - market
            ),
            "absolute_market_disagreement": abs(
                correction - market
            ),
            "model_yes_votes": int(yes_votes),
            "model_no_votes": int(
                len(self.ML_MODELS) - yes_votes
            ),
            "model_probability_std": float(
                np.std(model_probabilities)
            ),
            "missing_features": int(
                matrix.isna().sum().sum()
            ),
            "prediction_seconds": (
                time.monotonic() - started
            ),
            "observation_age_seconds": (
                now - decision
            ).total_seconds(),
            "feature_processing_seconds": (
                status["processing_seconds"]
            ),
            "prediction_parity_passed": (
                self.parity_passed
            ),
            "ready": True,
            "status": "READY",
            "mode": "paper",
            "live_trading_enabled": False
        }

        for name, probability in (
            probabilities.items()
        ):

            column = (
                "probability_"
                + name.lower().replace(" ", "_")
            )

            record[column] = probability

        return record

    # =========================================
    # 9. SAVE PREDICTIONS
    # =========================================

    def save_prediction(self, record):

        dataframe = pd.DataFrame(
            [record]
        )

        self.atomic_csv(
            self.directory
            / "latest_prediction.csv",
            dataframe
        )

        self.atomic_json(
            self.directory
            / "latest_prediction.json",
            record
        )

        history_path = (
            self.directory
            / "prediction_history.csv"
        )

        dataframe.to_csv(
            history_path,
            mode="a",
            header=not history_path.exists(),
            index=False
        )

        contract_path = (
            self.archive_directory
            / f"{record['ticker']}_predictions.csv"
        )

        dataframe.to_csv(
            contract_path,
            mode="a",
            header=not contract_path.exists(),
            index=False
        )

        self.atomic_json(
            self.directory
            / "prediction_status.json",
            record
        )

    # =========================================
    # 10. DISPLAY LIVE PREDICTIONS
    # =========================================

    def display_prediction(self, record):

        print("\n" + "=" * 65)
        print("LIVE ETH KALSHI PREDICTION V4")
        print("=" * 65)

        print(
            f"Ticker: {record['ticker']}"
        )

        print(
            f"Decision time: "
            f"{record['decision_time']}"
        )

        print(
            f"Prediction time: "
            f"{record['timestamp']}"
        )

        print("-" * 65)

        print(
            f"ETH price: "
            f"${record['reference_price']:,.2f}"
        )

        print(
            f"Strike price: "
            f"${record['strike_price']:,.2f}"
        )

        print(
            f"Distance: "
            f"${record['distance_from_strike']:+,.2f}"
        )

        print(
            f"Seconds remaining: "
            f"{record['seconds_remaining_now']:.1f}"
        )

        print(
            f"YES ask: "
            f"${record['yes_ask']:.4f}"
        )

        print(
            f"NO ask: "
            f"${record['no_ask']:.4f}"
        )

        print("-" * 65)

        print(
            f"{'MODEL':<24}"
            f"{'YES':>12}"
            f"{'NO':>12}"
        )

        print("-" * 65)

        for name in self.MODEL_NAMES:

            column = (
                "probability_"
                + name.lower().replace(" ", "_")
            )

            probability = record[column]

            print(
                f"{name:<24}"
                f"{probability:>12.2%}"
                f"{1 - probability:>12.2%}"
            )

        print("-" * 65)

        print(
            f"Statistical baseline: "
            f"{record['statistical_probability']:.2%}"
        )

        print(
            f"Experimental prediction: "
            f"{record['predicted_outcome']}"
        )

        print(
            f"Directional confidence: "
            f"{record['directional_confidence']:.2%}"
        )

        print(
            f"Market correction: "
            f"{record['market_correction'] * 100:+.2f}"
            f" percentage points"
        )

        print(
            f"Model votes: "
            f"{record['model_yes_votes']} YES / "
            f"{record['model_no_votes']} NO"
        )

        print(
            f"Model disagreement (std): "
            f"{record['model_probability_std']:.2%}"
        )

        print("-" * 65)

        print(
            f"Missing features: "
            f"{record['missing_features']}"
        )

        print(
            f"Inference time: "
            f"{record['prediction_seconds']:.4f}s"
        )

        print(
            f"Observation age: "
            f"{record['observation_age_seconds']:.2f}s"
        )

        print(
            f"Historical prediction parity: "
            f"{record['prediction_parity_passed']}"
        )

        print("Trade execution: DISABLED")
        print("Live trading enabled: False")

    # =========================================
    # 11. REFRESH LIVE PREDICTIONS
    # =========================================

    def refresh(self):

        status = self.feature_engine.refresh()

        if status is None:

            return None

        dataset = (
            self.feature_engine.latest_features
        )

        key = (
            status["ticker"],
            status["decision_time"]
        )

        if key == self.last_prediction_key:

            return None

        self.invalidate_status("PREDICTING")

        record = self.build_prediction_record(
            status,
            dataset
        )

        self.save_prediction(record)

        if (
            self.utc_now()
            >= pd.Timestamp(record["contract_end"])
            or pd.Timestamp(record["decision_time"])
            != self.feature_engine.completed_boundary()
        ):

            self.invalidate_status(
                "OBSERVATION_EXPIRED_DURING_SAVE"
            )

            return None

        self.last_prediction_key = key

        self.successful_predictions += 1

        self.logger.info(
            "%s | %s | Market %.6f | "
            "Correction %.6f | Inference %.4fs",
            record["ticker"],
            record["decision_time"],
            record["probability_raw_market"],
            record["probability_market_correction"],
            record["prediction_seconds"]
        )

        return record

    # =========================================
    # 12. CONTINUOUS PREDICTION ENGINE
    # =========================================

    def run(self):

        print("\n" + "=" * 65)
        print("ETH KALSHI BOT - LIVE PREDICTION ENGINE")
        print("=" * 65)

        print("Version: V4")
        print("Mode: PAPER / READ ONLY")
        print("Trade execution: DISABLED")

        self.invalidate_status("STARTING")

        try:

            self.validate_historical_predictions()

            self.feature_engine = (
                LiveFeatureEngineering()
            )

            if (
                self.feature_engine.feature_columns
                != self.feature_columns
            ):

                raise RuntimeError(
                    "Live feature schema mismatch."
                )

            print("\nLIVE INFERENCE STARTED")
            print("Press Ctrl+C to stop.")

            while True:

                started = time.monotonic()

                try:

                    record = self.refresh()

                    if record is not None:

                        self.display_prediction(
                            record
                        )

                    else:

                        self.invalidate_status(
                            "WAITING_FOR_NEXT_OBSERVATION"
                        )

                except Exception as error:

                    self.failed_predictions += 1

                    self.invalidate_status(
                        f"PREDICTION_ERROR: {error}"
                    )

                    self.logger.exception(
                        "Prediction refresh failed"
                    )

                    print(
                        f"PREDICTION ERROR: {error}"
                    )

                elapsed = (
                    time.monotonic() - started
                )

                time.sleep(
                    max(
                        1,
                        self.REFRESH_SECONDS - elapsed
                    )
                )

        except KeyboardInterrupt:

            print(
                "\nStopping prediction engine."
            )

        finally:

            self.invalidate_status("STOPPED")

            if self.feature_engine is not None:

                self.feature_engine.invalidate_status(
                    "STOPPED"
                )

                self.feature_engine.eth_buffer.invalidate_status(
                    "Prediction engine stopped."
                )

                self.feature_engine.kalshi_buffer.invalidate_status(
                    "STOPPED"
                )

                self.feature_engine.kalshi_buffer.client.session.close()

                self.feature_engine.eth_buffer.collector.session.close()

            print("=" * 65)

            print(
                f"Successful predictions: "
                f"{self.successful_predictions}"
            )

            print(
                f"Failed predictions: "
                f"{self.failed_predictions}"
            )

            print("Live trading enabled: False")
            print("Prediction engine stopped.")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=(
            "ETH Kalshi V4 prediction engine"
        )
    )

    parser.add_argument(
        "--validate-only",
        action="store_true",
        help=(
            "Validate historical predictions "
            "without starting live inference."
        )
    )

    args = parser.parse_args()

    engine = LivePredictionEngine()

    if args.validate_only:

        engine.invalidate_status(
            "OFFLINE_VALIDATION"
        )

        engine.validate_historical_predictions()

    else:

        engine.run()
