import time
import json
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from src.live_feature_engineering import (
    LiveFeatureEngineering
)


class FeatureConsistencyValidator:

    TIMEFRAMES = [1, 3, 5, 15, 30]

    SAMPLE_COUNT = 12
    BUFFER_DAYS = 30

    ABSOLUTE_TOLERANCE = 1e-7
    RELATIVE_TOLERANCE = 1e-5

    def __init__(self):

        self.engine = LiveFeatureEngineering()

        self.columns = self.engine.feature_columns

        self.directory = Path(
            "data/feature_validation_v4"
        )

        self.directory.mkdir(
            parents=True,
            exist_ok=True
        )

        self.history = {}

        self.current_boundary = None
        self.history_mode = "rolling"

        self.dataset = None
        self.market_prices = None

        self.results = []

    # =========================================
    # LOAD ORIGINAL TRAINING DATA
    # =========================================

    def load_data(self):

        print("\nLOADING HISTORICAL DATA")
        print("-" * 65)

        self.dataset = pd.read_pickle(
            "data/training_dataset_v4.pkl"
        )

        self.dataset["timestamp"] = (
            pd.to_datetime(
                self.dataset["timestamp"],
                utc=True
            )
        )

        for column in [
            "contract_start",
            "contract_end"
        ]:

            self.dataset[column] = (
                pd.to_datetime(
                    self.dataset[column],
                    utc=True
                )
            )

        self.market_prices = pd.read_pickle(
            "data/kalshi/pricing/full/"
            "all_contract_prices.pkl"
        )

        self.market_prices["timestamp"] = (
            pd.to_datetime(
                self.market_prices["timestamp"],
                utc=True
            )
        )

        self.market_prices = (
            self.market_prices.sort_values(
                ["ticker", "timestamp"]
            )
        )

        for timeframe in self.TIMEFRAMES:

            path = Path(
                f"data/ETH_{timeframe}m.csv"
            )

            df = pd.read_csv(path)

            df["timestamp"] = pd.to_datetime(
                df["timestamp"],
                utc=True
            )

            df = (
                df.drop_duplicates("timestamp")
                .set_index("timestamp")
                .sort_index()
            )

            self.history[timeframe] = df

            print(
                f"{timeframe:>2}m candles: "
                f"{len(df):,}"
            )

        print(
            f"Training observations: "
            f"{len(self.dataset):,}"
        )

        print(
            f"Kalshi candles: "
            f"{len(self.market_prices):,}"
        )

        print(
            f"Expected features: "
            f"{len(self.columns)}"
        )

    # =========================================
    # SELECT HISTORICAL TEST OBSERVATIONS
    # =========================================

    def select_samples(self):

        earliest = (
            self.history[1].index.min()
            + pd.Timedelta(days=31)
        )

        eligible = self.dataset[
            self.dataset["timestamp"] >= earliest
        ].copy()

        eligible = eligible.sort_values(
            "timestamp"
        )

        if eligible.empty:

            raise RuntimeError(
                "No eligible historical observations."
            )

        # Cover different contract stages and
        # different periods of historical data.

        samples = []

        remaining_values = [
            14, 13, 11, 9, 5, 1
        ]

        for remaining in remaining_values:

            group = eligible[
                eligible[
                    "contract_minutes_remaining"
                ] == remaining
            ]

            if len(group) < 2:

                continue

            positions = [
                len(group) // 4,
                3 * len(group) // 4
            ]

            for position in positions:

                samples.append(
                    group.iloc[position]
                )

        samples = pd.DataFrame(samples)

        samples = samples.drop_duplicates(
            ["ticker", "timestamp"]
        )

        samples = samples.sort_values(
            "timestamp"
        )

        print(
            f"\nHistorical samples selected: "
            f"{len(samples)}"
        )

        if len(samples) != self.SAMPLE_COUNT:

            raise RuntimeError(
                "Insufficient validation samples."
            )

        return samples

    # =========================================
    # SIMULATE LIVE ETH CANDLE AVAILABILITY
    # =========================================

    def historical_candles(
        self,
        timeframe,
        boundary
    ):

        df = self.history[timeframe]

        # Only expose candles that were completed
        # by the historical decision timestamp.

        mask = (
            df.index
            + pd.Timedelta(minutes=timeframe)
            <= boundary
        )

        if self.history_mode == "rolling":

            start = (
                boundary
                - pd.Timedelta(
                    days=self.BUFFER_DAYS
                )
            )

            mask &= df.index >= start

        result = df.loc[mask].copy()

        if result.empty:

            raise RuntimeError(
                f"No {timeframe}m history."
            )

        return result

    # =========================================
    # RECONSTRUCT HISTORICAL LIVE FEATURES
    # =========================================

    def reconstruct(self, sample, mode):

        boundary = sample["timestamp"]

        self.history_mode = mode

        contract = {
            "ticker": sample["ticker"],
            "contract_start": (
                sample["contract_start"]
            ),
            "contract_end": (
                sample["contract_end"]
            ),
            "strike_price": float(
                sample["strike_price"]
            )
        }

        # Replace the live candle retrieval method
        # for this offline test only.

        self.engine.get_eth_candles = (
            self.historical_candles
        )

        eth = self.engine.build_eth_features(
            contract,
            boundary
        )

        # Exclude all market candles that occurred
        # after the simulated decision timestamp.

        candles = self.market_prices[
            (
                self.market_prices["ticker"]
                == contract["ticker"]
            )
            & (
                self.market_prices["timestamp"]
                > contract["contract_start"]
            )
            & (
                self.market_prices["timestamp"]
                <= boundary
            )
        ].copy()

        candles = candles.sort_values(
            "timestamp"
        )

        expected = pd.date_range(
            start=(
                contract["contract_start"]
                + pd.Timedelta(minutes=1)
            ),
            end=boundary,
            freq="min"
        )

        received = pd.DatetimeIndex(
            candles["timestamp"]
        )

        if not received.equals(expected):

            raise RuntimeError(
                "Incomplete historical Kalshi candles."
            )

        market, market_columns = (
            self.engine.market_engineer
            .build_market_features(candles)
        )

        market = market[
            market["timestamp"] == boundary
        ].copy()

        if len(market) != 1:

            raise RuntimeError(
                "Expected one historical market row."
            )

        combined = self.engine.combine_features(
            eth,
            market,
            market_columns
        )

        return combined.iloc[0]

    # =========================================
    # COMPARE ALL FEATURE VALUES
    # =========================================

    def compare(
        self,
        original,
        reconstructed,
        mode
    ):

        expected = original[
            self.columns
        ].to_numpy(dtype=float)

        actual = reconstructed[
            self.columns
        ].to_numpy(dtype=float)

        expected_missing = np.isnan(expected)
        actual_missing = np.isnan(actual)

        missing_mismatch = (
            expected_missing != actual_missing
        )

        both_finite = (
            np.isfinite(expected)
            & np.isfinite(actual)
        )

        difference = np.full(
            len(self.columns),
            np.nan
        )

        difference[both_finite] = np.abs(
            expected[both_finite]
            - actual[both_finite]
        )

        close = np.isclose(
            expected,
            actual,
            atol=self.ABSOLUTE_TOLERANCE,
            rtol=self.RELATIVE_TOLERANCE,
            equal_nan=True
        )

        close &= (
            ~np.isinf(expected)
            & ~np.isinf(actual)
        )

        for index, feature in enumerate(
            self.columns
        ):

            self.results.append({
                "ticker": original["ticker"],
                "timestamp": original["timestamp"],
                "history_mode": mode,
                "feature": feature,
                "historical_value": expected[index],
                "reconstructed_value": actual[index],
                "absolute_difference": (
                    difference[index]
                ),
                "missing_mismatch": bool(
                    missing_mismatch[index]
                ),
                "match": bool(close[index])
            })

        matched = int(close.sum())

        print(
            f"{mode:>8} | "
            f"Matched: {matched}/566 | "
            f"Missing mismatches: "
            f"{missing_mismatch.sum()} | "
            f"Different: {len(close) - matched}"
        )

    # =========================================
    # VERIFY MODEL FEATURE REQUIREMENTS
    # =========================================

    def inspect_model(self):

        bundle = joblib.load(
            "models/best_model_v4.joblib"
        )

        selected = bundle[
            "selected_features"
        ]

        print("\nMODEL FEATURE REQUIREMENTS")
        print("-" * 65)

        print(
            "Selected benchmark:",
            bundle["selected_model"]
        )

        model_summary = {}

        for name, features in selected.items():

            features = list(features)

            missing = (
                set(features)
                - set(self.columns)
            )

            print(
                f"{name}: "
                f"{len(features)} features | "
                f"Unavailable: {len(missing)}"
            )

            model_summary[name] = {
                "feature_count": len(features),
                "missing_columns": sorted(missing)
            }

            if missing:

                raise RuntimeError(
                    f"Unavailable model features: "
                    f"{sorted(missing)}"
                )

        print(
            "Market correction base margin:",
            bundle.get(
                "market_correction_uses_base_margin"
            )
        )

        print(
            "Calibrator keys:",
            list(bundle["calibrators"].keys())
        )

        print(
            "Live trading approved:",
            bundle.get("live_trading_approved")
        )

        return model_summary

    # =========================================
    # GENERATE VALIDATION REPORT
    # =========================================

    def generate_report(self, model_summary):

        results = pd.DataFrame(
            self.results
        )

        results.to_csv(
            self.directory
            / "feature_comparisons.csv",
            index=False
        )

        summary = results.groupby(
            "history_mode"
        ).agg(
            comparisons=("match", "size"),
            matched=("match", "sum"),
            match_rate=("match", "mean"),
            missing_mismatches=(
                "missing_mismatch", "sum"
            ),
            maximum_difference=(
                "absolute_difference", "max"
            )
        )

        differences = results[
            ~results["match"]
        ].copy()

        differences = differences.sort_values(
            "absolute_difference",
            ascending=False
        )

        differences.to_csv(
            self.directory
            / "feature_mismatches.csv",
            index=False
        )

        feature_summary = results.groupby(
            ["history_mode", "feature"]
        ).agg(
            comparisons=("match", "size"),
            match_rate=("match", "mean"),
            mean_difference=(
                "absolute_difference", "mean"
            ),
            maximum_difference=(
                "absolute_difference", "max"
            ),
            missing_mismatches=(
                "missing_mismatch", "sum"
            )
        ).reset_index()

        feature_summary.to_csv(
            self.directory
            / "feature_summary.csv",
            index=False
        )

        print("\nFEATURE CONSISTENCY SUMMARY")
        print("=" * 65)

        print(summary.to_string())

        print("\nLARGEST FEATURE DIFFERENCES")
        print("-" * 65)

        if differences.empty:

            print("No feature mismatches detected.")

        else:

            print(
                differences[[
                    "history_mode",
                    "feature",
                    "historical_value",
                    "reconstructed_value",
                    "absolute_difference"
                ]].head(20).to_string(
                    index=False
                )
            )

        # Evaluate the features specifically used
        # by the experimental correction model.

        correction = model_summary.get(
            "Market Correction", {}
        )

        bundle = joblib.load(
            "models/best_model_v4.joblib"
        )

        correction_columns = set(
            bundle["selected_features"].get(
                "Market Correction", []
            )
        )

        correction_columns.add(
            "kalshi_probability"
        )

        correction_results = results[
            results["feature"].isin(
                correction_columns
            )
        ]

        print("\nMARKET CORRECTION FEATURE PARITY")
        print("-" * 65)

        correction_summary = (
            correction_results.groupby(
                "history_mode"
            ).agg(
                comparisons=("match", "size"),
                matched=("match", "sum"),
                match_rate=("match", "mean"),
                missing_mismatches=(
                    "missing_mismatch", "sum"
                )
            )
        )

        print(correction_summary.to_string())

        correction_summary.to_csv(
            self.directory
            / "correction_feature_parity.csv"
        )

        report = {
            "sample_count": int(
                results[
                    ["ticker", "timestamp"]
                ].drop_duplicates().shape[0]
            ),
            "feature_count": len(self.columns),
            "absolute_tolerance": (
                self.ABSOLUTE_TOLERANCE
            ),
            "relative_tolerance": (
                self.RELATIVE_TOLERANCE
            ),
            "rolling_history_days": (
                self.BUFFER_DAYS
            ),
            "summary": json.loads(
                summary.to_json(orient="index")
            ),
            "model_features": model_summary,
            "correction_summary": json.loads(
                correction_summary.to_json(
                    orient="index"
                )
            ),
            "full_history_parity_passed": bool(
                results.loc[
                    results["history_mode"] == "full",
                    "match"
                ].all()
            ),
            "rolling_history_parity_passed": bool(
                results.loc[
                    results["history_mode"] == "rolling",
                    "match"
                ].all()
            ),
            "live_trading_approved": False
        }

        with open(
            self.directory
            / "validation_report.json",
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                report,
                file,
                indent=4,
                allow_nan=False
            )

        print("\nVALIDATION STATUS")
        print("-" * 65)

        print(
            "Full history parity:",
            report["full_history_parity_passed"]
        )

        print(
            "30-day history parity:",
            report["rolling_history_parity_passed"]
        )

        print("Live trading approved: False")

        print("\nReports saved to:")
        print(self.directory)

    # =========================================
    # RUN OFFLINE VALIDATION
    # =========================================

    def run(self):

        started = time.monotonic()

        print("=" * 65)
        print("ETH KALSHI BOT - FEATURE VALIDATION V4")
        print("=" * 65)

        print("Mode: OFFLINE / READ ONLY")

        try:

            self.load_data()

            samples = self.select_samples()

            model_summary = self.inspect_model()

            for number, (_, sample) in enumerate(
                samples.iterrows(),
                start=1
            ):

                print("\n" + "=" * 65)

                print(
                    f"SAMPLE {number}/{len(samples)}"
                )

                print(
                    f"Ticker: {sample['ticker']}"
                )

                print(
                    f"Timestamp: "
                    f"{sample['timestamp']}"
                )

                print(
                    f"Minutes remaining: "
                    f"{sample['contract_minutes_remaining']}"
                )

                for mode in ["rolling", "full"]:

                    reconstructed = self.reconstruct(
                        sample,
                        mode
                    )

                    self.compare(
                        sample,
                        reconstructed,
                        mode
                    )

            self.generate_report(
                model_summary
            )

            print(
                f"\nRuntime: "
                f"{time.monotonic() - started:.2f}s"
            )

            print(
                "Feature validation complete."
            )

        finally:

            self.engine.kalshi_buffer.client.session.close()

            self.engine.eth_buffer.collector.session.close()


if __name__ == "__main__":

    validator = FeatureConsistencyValidator()

    validator.run()
