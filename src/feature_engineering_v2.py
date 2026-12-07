from pathlib import Path

import numpy as np
import pandas as pd

from src.feature_engineering import FeatureEngineering
from src.market_structure import MarketStructure
from src.market_regime import MarketRegime


class AdvancedFeatureEngineering(FeatureEngineering):

    def __init__(self):

        super().__init__()

        self.structure = MarketStructure()
        self.regime = MarketRegime()

    def build_advanced_features(self, df, timeframe):

        # Original technical and pattern features
        original = self.build_features(df, timeframe)

        # Advanced market structure
        structure = self.structure.analyze(df)

        # Market regime detection
        regime = self.regime.analyze(df)

        advanced = pd.concat([
            structure.add_prefix("structure_"),
            regime.add_prefix("regime_")
        ], axis=1)

        # Only use candles after they have closed.
        advanced.index = (
            advanced.index +
            pd.Timedelta(minutes=timeframe)
        )

        advanced.index.name = "timestamp"

        advanced = advanced.add_prefix(
            f"tf_{timeframe}m_"
        )

        combined = pd.concat([
            original,
            advanced
        ], axis=1)

        return combined.astype("float32")

    def create_dataset(self):

        base = self.load_data(1)

        # Each timestamp represents a completed candle.
        price = base["close"].copy()

        price.index = (
            price.index +
            pd.Timedelta(minutes=1)
        )

        price.index.name = "timestamp"

        dataset = pd.DataFrame({
            "reference_price": price
        })

        # Align every timeframe by completed candle time.
        for timeframe in self.TIMEFRAMES:

            print(
                f"Building advanced "
                f"{timeframe}-minute features..."
            )

            raw = self.load_data(timeframe)

            features = self.build_advanced_features(
                raw, timeframe
            )

            print(
                f"Features for timeframe: "
                f"{len(features.columns)}"
            )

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

            del raw, features

        dataset = dataset.copy()

        # Fixed 15-minute contract periods.
        decision_time = dataset.index

        contract_start = decision_time.floor("15min")

        contract_end = (
            contract_start +
            pd.Timedelta(minutes=15)
        )

        opening_price = price.reindex(
            contract_start
        ).to_numpy()

        settlement_price = price.reindex(
            contract_end
        ).to_numpy()

        minutes_remaining = (
            (contract_end - decision_time)
            .total_seconds() / 60
        )

        current_price = (
            dataset["reference_price"].to_numpy()
        )

        distance = (
            current_price / opening_price - 1
        )

        # Estimate remaining volatility using only
        # historical returns available at decision time.
        volatility = (
            np.log(price)
            .diff()
            .rolling(60)
            .std()
        )

        remaining_volatility = (
            volatility.to_numpy() *
            np.sqrt(minutes_remaining)
        )

        normalized_distance = np.divide(
            distance,
            remaining_volatility,
            out=np.full(len(dataset), np.nan),
            where=remaining_volatility > 0
        )

        # Time-of-day features.
        minute_of_day = (
            decision_time.hour * 60 +
            decision_time.minute
        )

        angle = (
            2 * np.pi *
            minute_of_day / 1440
        )

        contract_features = pd.DataFrame({

            "contract_start": contract_start,
            "contract_end": contract_end,

            "contract_open_price": opening_price,

            "settlement_price": settlement_price,

            "contract_minutes_remaining":
                minutes_remaining,

            "contract_elapsed_fraction":
                1 - minutes_remaining / 15,

            "contract_distance":
                distance,

            "contract_normalized_distance":
                normalized_distance,

            "contract_remaining_volatility":
                remaining_volatility,

            "time_sin": np.sin(angle),

            "time_cos": np.cos(angle),

            "time_weekend":
                (decision_time.dayofweek >= 5)
                .astype(int)

        }, index=dataset.index)

        dataset = pd.concat([
            dataset,
            contract_features
        ], axis=1)

        dataset = dataset.replace(
            [np.inf, -np.inf],
            np.nan
        ).dropna()

        # Initial settlement proxy:
        # Did ETH finish above the opening price?
        dataset["target"] = (
            dataset["settlement_price"] >
            dataset["contract_open_price"]
        ).astype("int8")

        return dataset

    def get_feature_columns(self, dataset):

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

        return [
            column for column in dataset.columns

            if column.startswith("tf_")
            or column in additional_features
        ]

    def save_dataset(self):

        dataset = self.create_dataset()

        features = self.get_feature_columns(
            dataset
        )

        path = Path(
            "data/training_dataset_v2.pkl"
        )

        dataset.to_pickle(path)

        print("\nADVANCED FEATURE ENGINEERING REPORT")
        print("-" * 50)

        print(
            f"Usable samples: "
            f"{len(dataset):,}"
        )

        print(
            f"Total features: "
            f"{len(features)}"
        )

        print(
            f"Unique contract periods: "
            f"{dataset['contract_end'].nunique():,}"
        )

        print(
            f"UP samples: "
            f"{(dataset['target'] == 1).sum():,}"
        )

        print(
            f"DOWN/FLAT samples: "
            f"{(dataset['target'] == 0).sum():,}"
        )

        print(
            f"UP percentage: "
            f"{dataset['target'].mean():.2%}"
        )

        print(
            f"First sample: "
            f"{dataset.index.min()}"
        )

        print(
            f"Last sample: "
            f"{dataset.index.max()}"
        )

        memory_mb = (
            dataset.memory_usage(deep=True).sum()
            / 1024 ** 2
        )

        print(
            f"Dataset memory: "
            f"{memory_mb:.2f} MB"
        )

        print("\nSAMPLES BY MINUTES TO EXPIRATION")
        print("-" * 50)

        print(
            dataset.groupby(
                "contract_minutes_remaining"
            )["target"].agg(
                ["count", "mean"]
            ).to_string()
        )

        print(f"\nSaved dataset: {path}")

        return dataset


if __name__ == "__main__":

    print("=" * 60)
    print("ETH KALSHI BOT - ADVANCED FEATURE ENGINEERING")
    print("=" * 60)

    engine = AdvancedFeatureEngineering()

    engine.save_dataset()

    print("\nAdvanced feature engineering complete.")
