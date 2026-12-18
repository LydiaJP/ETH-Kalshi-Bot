import time
import json
import logging
import contextlib
import io

from pathlib import Path

import numpy as np
import pandas as pd

from src.live_candle_buffer import LiveCandleBuffer
from src.live_kalshi_buffer import LiveKalshiBuffer

from src.feature_engineering_v3 import (
    KalshiFeatureEngineering
)

from src.feature_engineering_v4 import (
    MarketAwareFeatureEngineering
)


class LiveFeatureEngineering:

    TIMEFRAMES = [1, 3, 5, 15, 30]

    EXPECTED_ETH_FEATURES = 487
    EXPECTED_MARKET_FEATURES = 62
    EXPECTED_CROSS_FEATURES = 17
    EXPECTED_TOTAL_FEATURES = 566

    REFRESH_SECONDS = 5
    PUBLICATION_DELAY_SECONDS = 10

    def __init__(self):

        self.eth_buffer = LiveCandleBuffer()
        self.kalshi_buffer = LiveKalshiBuffer()

        self.eth_engineer = KalshiFeatureEngineering()
        self.market_engineer = MarketAwareFeatureEngineering()

        self.directory = Path("data/live/features")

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

        # V4 training concatenates ETH, market and cross features in that order.
        self.eth_feature_columns = self.feature_columns[:self.EXPECTED_ETH_FEATURES]
        legacy = Path("data/feature_columns_v3.csv")
        if legacy.exists() and pd.read_csv(legacy)["feature"].tolist() != self.eth_feature_columns:
            raise RuntimeError("V3 schema differs from the V4 ETH feature prefix.")

        self.validate_schema()

        Path("logs").mkdir(exist_ok=True)

        self.logger = logging.getLogger(
            "live_feature_engineering"
        )

        self.logger.setLevel(logging.INFO)

        if not self.logger.handlers:

            handler = logging.FileHandler(
                "logs/live_feature_engineering.log"
            )

            handler.setFormatter(
                logging.Formatter(
                    "%(asctime)s | "
                    "%(levelname)s | %(message)s"
                )
            )

            self.logger.addHandler(handler)

        self.last_feature_key = None
        self.eth_status = None
        self.kalshi_status = None

        self.successful_updates = 0
        self.failed_updates = 0

        self.latest_features = pd.DataFrame()

    @staticmethod
    def utc_now():

        return pd.Timestamp.now(tz="UTC")

    def completed_boundary(self):

        return (
            self.utc_now()
            - pd.Timedelta(
                seconds=self.PUBLICATION_DELAY_SECONDS
            )
        ).floor("min")

    def validate_schema(self):

        if len(self.feature_columns) != (
            self.EXPECTED_TOTAL_FEATURES
        ):

            raise RuntimeError(
                "Unexpected V4 feature count."
            )

        if len(self.eth_feature_columns) != (
            self.EXPECTED_ETH_FEATURES
        ):

            raise RuntimeError(
                "Unexpected V3 feature count."
            )

        if len(set(self.feature_columns)) != len(
            self.feature_columns
        ):

            raise RuntimeError(
                "Duplicate V4 feature names."
            )

        if not set(
            self.eth_feature_columns
        ).issubset(self.feature_columns):

            raise RuntimeError(
                "V3 feature schema is incompatible."
            )

        forbidden = {
            "target",
            "result",
            "expiration_value",
            "settlement_value",
            "settlement_price",
            "settlement_ts",
            "future_price",
            "future_return",
            "ticker",
            "timestamp",
            "contract_start",
            "contract_end"
        }

        leakage = forbidden.intersection(
            self.feature_columns
        )

        if leakage:

            raise RuntimeError(
                f"Forbidden features: {leakage}"
            )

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
                indent=2,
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

    def save_status(self, status):

        self.atomic_json(
            self.directory / "feature_status.json",
            status
        )

    def invalidate_status(self, reason):

        self.save_status({
            "timestamp": self.utc_now().isoformat(),
            "ready": False,
            "status": reason,
            "mode": "paper",
            "live_trading_enabled": False
        })

    # =========================================
    # 1. SYNCHRONIZE LIVE DATA BUFFERS
    # =========================================

    def refresh_buffers(self, boundary):

        if (
            self.eth_buffer.last_refresh != boundary
            or self.eth_buffer.retry_due(boundary)
            or self.eth_status is None
            or not self.eth_status.get("ready", False)
        ):

            self.eth_status = (
                self.eth_buffer.refresh()
            )

        if not self.eth_status.get("ready", False):

            return None

        if pd.to_datetime(
            self.eth_status["completed_boundary"],
            utc=True
        ) != boundary:

            return None

        status = self.kalshi_buffer.refresh()

        if status is not None:

            self.kalshi_status = status

        # Read current readiness because the Kalshi
        # buffer may have invalidated its previous status.

        status_path = (
            self.kalshi_buffer.directory
            / "buffer_status.json"
        )

        if not status_path.exists():

            return None

        with open(
            status_path,
            "r",
            encoding="utf-8"
        ) as file:

            current_status = json.load(file)

        if not current_status.get("ready", False):

            return None

        self.kalshi_status = current_status

        market_boundary = pd.to_datetime(
            current_status["completed_boundary"],
            utc=True
        )

        if market_boundary != boundary:

            return None

        contract = self.kalshi_buffer.active_contract

        if contract is None:

            return None

        if (
            contract["ticker"]
            != current_status["ticker"]
        ):

            return None

        if (
            contract["strike_type"]
            != "greater_or_equal"
        ):

            raise RuntimeError(
                "Unsupported contract strike type."
            )

        if not (
            contract["contract_start"]
            < boundary
            < contract["contract_end"]
        ):

            return None

        if self.utc_now() >= contract["contract_end"]:

            return None

        if self.completed_boundary() != boundary:

            return None

        return contract.copy()

    # =========================================
    # 2. PREPARE COMPLETED ETH CANDLES
    # =========================================

    def get_eth_candles(
        self,
        timeframe,
        boundary
    ):

        raw = self.eth_buffer.get_candles(
            timeframe
        ).copy()

        raw.index = pd.to_datetime(
            raw.index,
            utc=True
        )

        raw.index.name = "timestamp"

        raw = raw.sort_index()

        if raw.index.duplicated().any():

            raise RuntimeError(
                f"Duplicate {timeframe}m candles."
            )

        # Never expose unfinished candles to
        # the feature calculation methods.

        raw = raw[
            raw.index
            + pd.Timedelta(minutes=timeframe)
            <= boundary
        ].copy()

        if raw.empty:

            raise RuntimeError(
                f"No completed {timeframe}m candles."
            )

        expected_close = boundary.floor(
            f"{timeframe}min"
        )

        latest_close = (
            raw.index[-1]
            + pd.Timedelta(minutes=timeframe)
        )

        if latest_close != expected_close:

            raise RuntimeError(
                f"Stale {timeframe}m candle history."
            )

        return raw

    # =========================================
    # 3. RECONSTRUCT ETH FEATURES
    # =========================================

    def build_eth_features(
        self,
        contract,
        boundary
    ):

        base = self.get_eth_candles(
            1,
            boundary
        )

        # Reuse the original V3 price features.

        price_features = (
            self.eth_engineer.build_price_features(
                base.copy()
            )
        )

        price = price_features[
            "reference_price"
        ].copy()

        # Build only the current decision row.
        # Earlier candles remain available for
        # indicator warmup and rolling calculations.

        dataset = price_features.loc[
            [boundary]
        ].copy()

        for timeframe in self.TIMEFRAMES:

            raw = self.get_eth_candles(
                timeframe,
                boundary
            )

            with contextlib.redirect_stdout(
                io.StringIO()
            ):

                features = (
                    self.eth_engineer
                    .build_advanced_features(
                        raw.copy(),
                        timeframe
                    )
                )

            if features.index.duplicated().any():

                raise RuntimeError(
                    "Duplicate technical feature timestamps."
                )

            features = features[
                features.index <= boundary
            ]

            # Match the original V3 alignment
            # and tolerance exactly.

            dataset = pd.merge_asof(
                dataset.sort_index(),
                features.sort_index(),
                left_index=True,
                right_index=True,
                direction="backward",
                tolerance=pd.Timedelta(
                    minutes=timeframe - 1
                )
            )

        dataset = dataset.copy()

        dataset["ticker"] = contract["ticker"]

        dataset["contract_start"] = (
            contract["contract_start"]
        )

        dataset["contract_end"] = (
            contract["contract_end"]
        )

        dataset["strike_price"] = (
            contract["strike_price"]
        )

        dataset = self.build_contract_features(
            dataset,
            price
        )

        missing_columns = set(
            self.eth_feature_columns
        ) - set(dataset.columns)

        if missing_columns:

            raise RuntimeError(
                f"Missing ETH features: "
                f"{sorted(missing_columns)}"
            )

        actual_columns = (
            self.eth_engineer.get_feature_columns(
                dataset
            )
        )

        if set(actual_columns) != set(
            self.eth_feature_columns
        ):

            raise RuntimeError(
                "Live ETH feature schema mismatch."
            )

        dataset[self.eth_feature_columns] = (
            dataset[self.eth_feature_columns]
            .replace([np.inf, -np.inf], np.nan)
            .astype("float32")
        )

        # V3 training excluded rows with
        # missing ETH prediction features.

        missing = dataset[
            self.eth_feature_columns
        ].isna().any()

        if missing.any():

            names = missing[missing].index.tolist()
            if any(name.startswith("tf_1m_structure_volume_pressure_") for name in names):
                recent = self.get_eth_candles(1, boundary).tail(20)
                flat = recent.index[recent["high"].eq(recent["low"])]
                if len(flat):
                    # The flat bar leaves the 20-bar window at the close
                    # of the twentieth subsequent completed minute.
                    earliest = flat[-1] + pd.Timedelta(minutes=21)
                    raise RuntimeError(
                        f"ETH waiting for volume pressure: flat 1m candle "
                        f"{flat[-1].isoformat()}. Earliest clean 20m window "
                        f"{earliest.isoformat()} if no new flat candles."
                    )
            raise RuntimeError(f"Incomplete ETH features: {names}")

        metadata = [
            "ticker",
            "reference_price",
            "strike_price",
            "contract_start",
            "contract_end"
        ]

        dataset = dataset[
            metadata + self.eth_feature_columns
        ].copy()

        dataset.index.name = "timestamp"

        return dataset.reset_index()

    # =========================================
    # 4. RECONSTRUCT V3 CONTRACT FEATURES
    # =========================================

    def build_contract_features(
        self,
        dataset,
        price
    ):

        current = dataset["reference_price"]
        strike = dataset["strike_price"]

        remaining = (
            dataset["contract_end"]
            - dataset.index
        ).dt.total_seconds() / 60

        opening = pd.Series(
            price.reindex(
                dataset["contract_start"]
            ).to_numpy(),
            index=dataset.index
        )

        if opening.isna().any():

            raise RuntimeError(
                "Coinbase opening price unavailable."
            )

        if not (
            remaining.gt(0)
            & remaining.lt(15)
        ).all():

            raise RuntimeError(
                "Invalid decision window."
            )

        distance = current / strike - 1

        volatility = dataset[
            "price_volatility_60"
        ]

        remaining_volatility = (
            volatility
            * np.sqrt(remaining.clip(lower=0))
        )

        features = pd.DataFrame(
            index=dataset.index
        )

        features[
            "contract_minutes_remaining"
        ] = remaining

        features[
            "contract_elapsed_fraction"
        ] = 1 - remaining / 15

        features[
            "contract_distance"
        ] = distance

        features[
            "contract_distance_dollars"
        ] = current - strike

        features[
            "contract_remaining_volatility"
        ] = remaining_volatility

        features[
            "contract_normalized_distance"
        ] = (
            distance
            / remaining_volatility.replace(
                0, np.nan
            )
        )

        features[
            "contract_opening_basis"
        ] = opening / strike - 1

        features[
            "contract_opening_basis_dollars"
        ] = opening - strike

        features[
            "contract_move_since_open"
        ] = current / opening - 1

        features[
            "contract_absolute_distance"
        ] = distance.abs()

        features[
            "contract_above_strike"
        ] = (current >= strike).astype(int)

        for period in [5, 15, 30, 60, 120]:

            vol = dataset[
                f"price_volatility_{period}"
            ]

            features[
                f"contract_volatility_{period}"
            ] = vol

            denominator = (
                vol
                * np.sqrt(
                    remaining.clip(lower=0)
                )
            ).replace(0, np.nan)

            features[
                f"contract_normalized_distance_{period}"
            ] = distance / denominator

        features[
            "contract_minute_proxy_distance"
        ] = (
            dataset["minute_price_proxy"]
            / strike - 1
        )

        for period in [3, 5, 10]:

            average = dataset[
                f"recent_average_{period}"
            ]

            features[
                f"contract_average_distance_{period}"
            ] = average / strike - 1

            features[
                f"contract_average_momentum_{period}"
            ] = current / average - 1

        features[
            "contract_basis_adjusted_distance"
        ] = current / opening - 1

        minute_of_day = (
            dataset.index.hour * 60
            + dataset.index.minute
        )

        angle = (
            2 * np.pi
            * minute_of_day / 1440
        )

        features["time_sin"] = np.sin(angle)

        features["time_cos"] = np.cos(angle)

        features["time_weekend"] = (
            dataset.index.day_of_week >= 5
        ).astype(int)

        return pd.concat(
            [dataset, features],
            axis=1
        )

    # =========================================
    # 5. REUSE LIVE KALSHI FEATURES
    # =========================================

    def get_market_features(
        self,
        contract,
        boundary
    ):

        features = (
            self.kalshi_buffer.get_features()
        )

        columns = (
            self.kalshi_buffer.feature_columns
        )

        if len(columns) != (
            self.EXPECTED_MARKET_FEATURES
        ):

            raise RuntimeError(
                "Incorrect Kalshi feature count."
            )

        features["timestamp"] = pd.to_datetime(
            features["timestamp"],
            utc=True
        )

        features = features[
            (
                features["ticker"]
                == contract["ticker"]
            )
            & (
                features["timestamp"]
                == boundary
            )
        ].copy()

        if len(features) != 1:

            raise RuntimeError(
                "No unique synchronized market row."
            )

        if not bool(
            features.iloc[0]["valid_quote"]
        ):

            raise RuntimeError(
                "Invalid Kalshi quote."
            )

        return features[
            [
                "ticker",
                "timestamp",
                "valid_quote"
            ] + columns
        ].copy(), columns

    # =========================================
    # 6. COMBINE ALL 566 FEATURES
    # =========================================

    def combine_features(
        self,
        eth,
        market,
        market_columns
    ):

        dataset = eth.merge(
            market,
            on=["ticker", "timestamp"],
            how="inner",
            validate="one_to_one"
        )

        if len(dataset) != 1:

            raise RuntimeError(
                "ETH and Kalshi synchronization failed."
            )

        with contextlib.redirect_stdout(
            io.StringIO()
        ):

            cross_features = (
                self.market_engineer
                .build_cross_market_features(
                    dataset
                )
            )

        cross_columns = (
            cross_features.columns.tolist()
        )

        if len(cross_columns) != (
            self.EXPECTED_CROSS_FEATURES
        ):

            raise RuntimeError(
                "Incorrect cross-market feature count."
            )

        dataset = pd.concat(
            [dataset, cross_features],
            axis=1
        )

        generated_columns = (
            self.eth_feature_columns
            + market_columns
            + cross_columns
        )

        if len(generated_columns) != len(
            set(generated_columns)
        ):

            raise RuntimeError(
                "Duplicate generated features."
            )

        missing = set(
            self.feature_columns
        ) - set(generated_columns)

        extra = set(
            generated_columns
        ) - set(self.feature_columns)

        if missing or extra:

            raise RuntimeError(
                f"Feature schema mismatch. "
                f"Missing: {sorted(missing)} | "
                f"Extra: {sorted(extra)}"
            )

        metadata = [
            "ticker",
            "timestamp",
            "reference_price",
            "strike_price",
            "contract_start",
            "contract_end",
            "valid_quote"
        ]

        # Preserve the exact V4 training order.

        dataset = dataset[
            metadata + self.feature_columns
        ].copy()

        dataset[self.feature_columns] = (
            dataset[self.feature_columns]
            .replace([np.inf, -np.inf], np.nan)
            .astype("float32")
        )

        return dataset

    # =========================================
    # 7. VALIDATE MODEL INPUTS
    # =========================================

    def validate_features(
        self,
        dataset,
        contract,
        boundary
    ):

        if len(dataset) != 1:

            raise RuntimeError(
                "Expected exactly one live observation."
            )

        row = dataset.iloc[0]

        if row["timestamp"] != boundary:

            raise RuntimeError(
                "Decision timestamp mismatch."
            )

        if row["ticker"] != contract["ticker"]:

            raise RuntimeError(
                "Contract ticker mismatch."
            )

        if not (
            row["contract_start"]
            < row["timestamp"]
            < row["contract_end"]
        ):

            raise RuntimeError(
                "Observation outside trading window."
            )

        if self.utc_now() >= row["contract_end"]:

            raise RuntimeError(
                "Contract expired during reconstruction."
            )

        if self.completed_boundary() != boundary:

            raise RuntimeError(
                "Feature boundary changed."
            )

        matrix = dataset[
            self.feature_columns
        ]

        if matrix.shape != (
            1,
            self.EXPECTED_TOTAL_FEATURES
        ):

            raise RuntimeError(
                "Unexpected model input shape."
            )

        if matrix.columns.tolist() != (
            self.feature_columns
        ):

            raise RuntimeError(
                "Feature ordering mismatch."
            )

        if np.isinf(
            matrix.to_numpy(dtype=float)
        ).any():

            raise RuntimeError(
                "Infinite model input values."
            )

        essential = [
            "kalshi_probability",
            "kalshi_yes_bid",
            "kalshi_yes_ask",
            "kalshi_no_bid",
            "kalshi_no_ask",
            "kalshi_spread",
            "contract_normalized_distance",
            "contract_minutes_remaining",
            "cross_statistical_probability"
        ]

        if matrix[essential].isna().any().any():

            raise RuntimeError(
                "Essential model inputs are missing."
            )

        if not (
            0 <= row["kalshi_probability"] <= 1
        ):

            raise RuntimeError(
                "Invalid market probability."
            )

        if not (
            0 <= row["kalshi_yes_bid"]
            <= row["kalshi_yes_ask"] <= 1
        ):

            raise RuntimeError(
                "Invalid YES quote."
            )

        if not (
            0 <= row["kalshi_no_bid"]
            <= row["kalshi_no_ask"] <= 1
        ):

            raise RuntimeError(
                "Invalid NO quote."
            )

        missing = matrix.isna().iloc[0]

        return {
            "schema_valid": True,
            "feature_order_valid": True,
            "timestamp_valid": True,
            "contract_valid": True,
            "eth_features": len(
                self.eth_feature_columns
            ),
            "market_features": (
                self.EXPECTED_MARKET_FEATURES
            ),
            "cross_market_features": (
                self.EXPECTED_CROSS_FEATURES
            ),
            "total_features": matrix.shape[1],
            "missing_features": int(
                missing.sum()
            ),
            "missing_feature_names": (
                missing[missing].index.tolist()
            ),
            "infinite_features": 0,
            "ready": True
        }

    # =========================================
    # 8. SAVE LIVE FEATURE OBSERVATIONS
    # =========================================

    def save_features(
        self,
        dataset,
        status
    ):

        ticker = dataset.iloc[0]["ticker"]

        self.atomic_csv(
            self.directory / "latest_features.csv",
            dataset
        )

        self.atomic_csv(
            self.directory / "latest_model_input.csv",
            dataset[self.feature_columns]
        )

        self.atomic_csv(
            self.directory / "feature_columns.csv",
            pd.DataFrame({
                "feature": self.feature_columns
            })
        )

        archive_path = (
            self.archive_directory
            / f"{ticker}_observations.csv"
        )

        archived = dataset.copy()

        archived["generated_at"] = (
            status["generated_at"]
        )

        archived["kalshi_received_at"] = (
            status["kalshi_received_at"]
        )

        # Append actual observations rather than
        # inventing earlier live prediction rows.

        archived.to_csv(
            archive_path,
            mode="a",
            header=not archive_path.exists(),
            index=False
        )

        # Readiness is published last.

        self.save_status(status)

    # =========================================
    # 9. MAIN FEATURE REFRESH
    # =========================================

    def refresh(self):

        started = time.monotonic()

        boundary = self.completed_boundary()

        active = self.kalshi_buffer.active_contract

        if (
            active is not None
            and self.last_feature_key == (
                active["ticker"],
                boundary
            )
            and self.utc_now() < active["contract_end"]
        ):

            return None

        self.invalidate_status(
            "SYNCHRONIZING_BUFFERS"
        )

        contract = self.refresh_buffers(
            boundary
        )

        if contract is None:

            self.invalidate_status(
                "WAITING_FOR_SYNCHRONIZED_DATA"
            )

            return None

        key = (
            contract["ticker"],
            boundary
        )

        if key == self.last_feature_key:

            return None

        eth = self.build_eth_features(
            contract,
            boundary
        )

        market, market_columns = (
            self.get_market_features(
                contract,
                boundary
            )
        )

        dataset = self.combine_features(
            eth,
            market,
            market_columns
        )

        quality = self.validate_features(
            dataset,
            contract,
            boundary
        )

        row = dataset.iloc[0]

        generated_at = self.utc_now()

        status = {
            "timestamp": generated_at.isoformat(),
            "generated_at": generated_at.isoformat(),
            "decision_time": boundary.isoformat(),
            "kalshi_received_at": (
                self.kalshi_status["received_at"]
            ),
            "ticker": contract["ticker"],
            "contract_start": (
                contract["contract_start"].isoformat()
            ),
            "contract_end": (
                contract["contract_end"].isoformat()
            ),
            "reference_price": float(
                row["reference_price"]
            ),
            "strike_price": float(
                row["strike_price"]
            ),
            "distance_from_strike": float(
                row["reference_price"]
                - row["strike_price"]
            ),
            "minutes_remaining_at_candle": float(
                row["contract_minutes_remaining"]
            ),
            "seconds_remaining_now": (
                contract["contract_end"]
                - generated_at
            ).total_seconds(),
            "market_probability": float(
                row["kalshi_probability"]
            ),
            "statistical_probability": float(
                row["cross_statistical_probability"]
            ),
            "yes_ask": float(
                row["kalshi_yes_ask"]
            ),
            "no_ask": float(
                row["kalshi_no_ask"]
            ),
            "spread": float(
                row["kalshi_spread"]
            ),
            "processing_seconds": (
                time.monotonic() - started
            ),
            **quality,
            "status": "READY",
            "mode": "paper",
            "live_trading_enabled": False
        }

        self.save_features(
            dataset,
            status
        )

        if (
            self.completed_boundary() != boundary
            or self.utc_now() >= contract["contract_end"]
        ):

            self.invalidate_status(
                "BOUNDARY_CHANGED_DURING_SAVE"
            )

            return None

        self.latest_features = dataset

        self.last_feature_key = key

        self.successful_updates += 1

        self.logger.info(
            "Ready | %s | %s | Features %s | "
            "Missing %s | Runtime %.2fs",
            contract["ticker"],
            boundary,
            status["total_features"],
            status["missing_features"],
            status["processing_seconds"]
        )

        return status

    # =========================================
    # 10. DISPLAY FEATURE STATUS
    # =========================================

    def display_status(self, status):

        print("\n" + "=" * 65)
        print("LIVE V4 FEATURE ENGINEERING")
        print("=" * 65)

        print(
            f"Generated at: "
            f"{status['generated_at']}"
        )

        print(
            f"Decision time: "
            f"{status['decision_time']}"
        )

        print(
            f"Ticker: {status['ticker']}"
        )

        print("-" * 65)

        print(
            f"ETH reference price: "
            f"${status['reference_price']:,.2f}"
        )

        print(
            f"Kalshi strike: "
            f"${status['strike_price']:,.2f}"
        )

        print(
            f"Distance from strike: "
            f"${status['distance_from_strike']:+,.2f}"
        )

        print(
            f"Minutes remaining at candle: "
            f"{status['minutes_remaining_at_candle']:.0f}"
        )

        print(
            f"Seconds remaining now: "
            f"{status['seconds_remaining_now']:.1f}"
        )

        print("-" * 65)

        print(
            f"Market probability: "
            f"{status['market_probability']:.2%}"
        )

        print(
            f"Statistical probability: "
            f"{status['statistical_probability']:.2%}"
        )

        print(
            f"YES ask: {status['yes_ask']:.4f}"
        )

        print(
            f"NO ask: {status['no_ask']:.4f}"
        )

        print("-" * 65)

        print(
            f"ETH features: "
            f"{status['eth_features']}"
        )

        print(
            f"Kalshi features: "
            f"{status['market_features']}"
        )

        print(
            f"Cross-market features: "
            f"{status['cross_market_features']}"
        )

        print(
            f"Total features: "
            f"{status['total_features']}"
        )

        print(
            f"Missing feature values: "
            f"{status['missing_features']}"
        )

        print(
            f"Infinite feature values: "
            f"{status['infinite_features']}"
        )

        print("-" * 65)

        print(
            f"Schema validation: "
            f"{status['schema_valid']}"
        )

        print(
            f"Feature ordering: "
            f"{status['feature_order_valid']}"
        )

        print(
            f"Timestamp validation: "
            f"{status['timestamp_valid']}"
        )

        print(
            f"Contract validation: "
            f"{status['contract_valid']}"
        )

        print(
            f"Processing time: "
            f"{status['processing_seconds']:.2f}s"
        )

        print(
            f"Model input ready: "
            f"{status['ready']}"
        )

        print("Live trading enabled: False")

    # =========================================
    # 11. CONTINUOUS FEATURE ENGINE
    # =========================================

    def run(self):

        print("=" * 65)
        print("ETH KALSHI BOT - LIVE FEATURE ENGINE")
        print("=" * 65)

        print("Version: V4")
        print("Mode: PAPER / READ ONLY")

        print(
            f"Expected features: "
            f"{self.EXPECTED_TOTAL_FEATURES}"
        )

        print(
            f"Timeframes: {self.TIMEFRAMES}"
        )

        print(
            f"Refresh interval: "
            f"{self.REFRESH_SECONDS}s"
        )

        print("Press Ctrl+C to stop.")

        self.invalidate_status("STARTING")

        try:

            while True:

                started = time.monotonic()

                try:

                    status = self.refresh()

                    if status is not None:

                        self.display_status(status)

                except Exception as error:

                    self.failed_updates += 1

                    self.invalidate_status(
                        f"FEATURE_ERROR: {error}"
                    )

                    self.logger.exception(
                        "Live feature refresh failed"
                    )

                    print(
                        f"FEATURE ERROR: {error}"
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
                "\nStopping live feature engine."
            )

        finally:

            self.invalidate_status("STOPPED")

            self.eth_buffer.invalidate_status(
                "Feature engine stopped."
            )

            self.kalshi_buffer.invalidate_status(
                "STOPPED"
            )

            self.kalshi_buffer.client.session.close()

            self.eth_buffer.collector.session.close()

            print("=" * 65)

            print(
                f"Successful feature updates: "
                f"{self.successful_updates}"
            )

            print(
                f"Failed feature updates: "
                f"{self.failed_updates}"
            )

            print("Live trading enabled: False")

            print("Live feature engine stopped.")


if __name__ == "__main__":

    engine = LiveFeatureEngineering()

    engine.run()
