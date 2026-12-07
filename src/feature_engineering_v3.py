from pathlib import Path

import numpy as np
import pandas as pd

from src.feature_engineering_v2 import (
    AdvancedFeatureEngineering
)


class KalshiFeatureEngineering(
    AdvancedFeatureEngineering
):

    def __init__(self):

        super().__init__()

        self.kalshi_path = Path(
            "data/kalshi/combined/combined_markets.csv"
        )

        self.output_path = Path(
            "data/training_dataset_v3.pkl"
        )

    def load_kalshi_contracts(self):

        df = pd.read_csv(self.kalshi_path)

        for column in [
            "open_time",
            "close_time",
            "settlement_ts"
        ]:

            df[column] = pd.to_datetime(
                df[column],
                utc=True,
                errors="coerce"
            )

        df = df.drop_duplicates(
            subset="ticker"
        )

        df = df[
            df["result"].isin(["yes", "no"])
            & (df["strike_type"] == "greater_or_equal")
            & (df["duration_minutes"] == 15)
        ].copy()

        df = df.dropna(subset=[
            "open_time",
            "close_time",
            "strike_price",
            "settlement_ts"
        ])

        df["target"] = (
            df["result"] == "yes"
        ).astype("int8")

        if df["open_time"].duplicated().any():

            raise RuntimeError(
                "Multiple contracts share an opening time."
            )

        print(
            f"Usable Kalshi contracts: {len(df):,}"
        )

        return df.sort_values("open_time")

    def build_price_features(self, base):

        price = base["close"].copy()

        price.index += pd.Timedelta(minutes=1)

        price.index.name = "timestamp"

        returns = np.log(price).diff()

        features = pd.DataFrame(
            index=price.index
        )

        features["reference_price"] = price

        for period in [5, 15, 30, 60, 120]:

            features[
                f"price_volatility_{period}"
            ] = returns.rolling(period).std()

        # Approximate recent minute prices using
        # completed Coinbase OHLC candles.
        typical_price = (
            base["open"]
            + base["high"]
            + base["low"]
            + base["close"]
        ) / 4

        typical_price.index += pd.Timedelta(
            minutes=1
        )

        features["minute_price_proxy"] = (
            typical_price
        )

        for period in [3, 5, 10]:

            features[
                f"recent_average_{period}"
            ] = typical_price.rolling(
                period
            ).mean()

        return features

    def create_dataset(self):

        print("\nLOADING SOURCE DATA")
        print("-" * 60)

        base = self.load_data(1)

        contracts = self.load_kalshi_contracts()

        dataset = self.build_price_features(base)

        price = dataset[
            "reference_price"
        ].copy()

        print(
            f"Coinbase minute observations: "
            f"{len(dataset):,}"
        )

        print("\nBUILDING TECHNICAL FEATURES")
        print("-" * 60)

        for timeframe in self.TIMEFRAMES:

            print(
                f"Processing {timeframe}-minute chart..."
            )

            raw = self.load_data(timeframe)

            features = (
                self.build_advanced_features(
                    raw,
                    timeframe
                )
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

            print(
                f"Technical features: "
                f"{len(features.columns)}"
            )

            del raw, features

        print("\nMATCHING ACTUAL KALSHI CONTRACTS")
        print("-" * 60)

        dataset = dataset.copy()

        dataset["contract_start"] = (
            dataset.index.floor("15min")
        )

        dataset = dataset.reset_index()

        contract_data = contracts[[
            "ticker",
            "open_time",
            "close_time",
            "strike_price",
            "expiration_value",
            "settlement_ts",
            "target"
        ]].copy()

        contract_data = contract_data.rename(
            columns={
                "open_time": "contract_start",
                "close_time": "contract_end"
            }
        )

        dataset = dataset.merge(
            contract_data,
            on="contract_start",
            how="inner",
            validate="many_to_one"
        )

        dataset = dataset.set_index(
            "timestamp"
        ).sort_index()

        print(
            f"Matched observations: "
            f"{len(dataset):,}"
        )

        print("\nBUILDING CONTRACT FEATURES")
        print("-" * 60)

        current = dataset["reference_price"]

        strike = dataset["strike_price"]

        remaining = (
            dataset["contract_end"] -
            dataset.index
        ).dt.total_seconds() / 60

        opening = price.reindex(
            dataset["contract_start"]
        ).to_numpy()

        opening = pd.Series(
            opening,
            index=dataset.index
        )

        distance = current / strike - 1

        volatility = dataset[
            "price_volatility_60"
        ]

        remaining_volatility = (
            volatility *
            np.sqrt(remaining.clip(lower=0))
        )

        contract_features = pd.DataFrame(
            index=dataset.index
        )

        contract_features[
            "contract_minutes_remaining"
        ] = remaining

        contract_features[
            "contract_elapsed_fraction"
        ] = 1 - remaining / 15

        contract_features[
            "contract_distance"
        ] = distance

        contract_features[
            "contract_distance_dollars"
        ] = current - strike

        contract_features[
            "contract_remaining_volatility"
        ] = remaining_volatility

        contract_features[
            "contract_normalized_distance"
        ] = distance / (
            remaining_volatility.replace(
                0, np.nan
            )
        )

        contract_features[
            "contract_opening_basis"
        ] = opening / strike - 1

        contract_features[
            "contract_opening_basis_dollars"
        ] = opening - strike

        contract_features[
            "contract_move_since_open"
        ] = current / opening - 1

        contract_features[
            "contract_absolute_distance"
        ] = distance.abs()

        contract_features[
            "contract_above_strike"
        ] = (current >= strike).astype(int)

        for period in [5, 15, 30, 60, 120]:

            vol = dataset[
                f"price_volatility_{period}"
            ]

            contract_features[
                f"contract_volatility_{period}"
            ] = vol

            denominator = (
                vol *
                np.sqrt(remaining.clip(lower=0))
            ).replace(0, np.nan)

            contract_features[
                f"contract_normalized_distance_{period}"
            ] = distance / denominator

        contract_features[
            "contract_minute_proxy_distance"
        ] = (
            dataset["minute_price_proxy"]
            / strike - 1
        )

        for period in [3, 5, 10]:

            average = dataset[
                f"recent_average_{period}"
            ]

            contract_features[
                f"contract_average_distance_{period}"
            ] = average / strike - 1

            contract_features[
                f"contract_average_momentum_{period}"
            ] = current / average - 1

        contract_features[
            "contract_basis_adjusted_distance"
        ] = (
            current / opening - 1
        )

        minute_of_day = (
            dataset.index.hour * 60
            + dataset.index.minute
        )

        angle = (
            2 * np.pi *
            minute_of_day / 1440
        )

        contract_features[
            "time_sin"
        ] = np.sin(angle)

        contract_features[
            "time_cos"
        ] = np.cos(angle)

        contract_features[
            "time_weekend"
        ] = (
            dataset.index.day_of_week >= 5
        ).astype(int)

        dataset = pd.concat(
            [dataset, contract_features],
            axis=1
        )

        # Restrict observations to the contract
        # trading window.
        dataset = dataset[
            (
                dataset[
                    "contract_minutes_remaining"
                ] > 0
            )
            & (
                dataset[
                    "contract_minutes_remaining"
                ] <= 15
            )
        ].copy()

        print("\nCLEANING DATASET")
        print("-" * 60)

        feature_columns = (
            self.get_feature_columns(dataset)
        )

        before = len(dataset)

        dataset[feature_columns] = (
            dataset[feature_columns]
            .replace([np.inf, -np.inf], np.nan)
            .astype("float32")
        )

        # Only require prediction inputs and
        # essential metadata to be present.
        dataset = dataset.dropna(
            subset=feature_columns + [
                "target",
                "ticker",
                "contract_end",
                "settlement_ts"
            ]
        )

        print(
            f"Removed incomplete observations: "
            f"{before - len(dataset):,}"
        )

        self.validate_dataset(dataset)

        return dataset

    def get_feature_columns(self, dataset):

        return [
            column
            for column in dataset.columns
            if (
                column.startswith("tf_")
                or (
                    column.startswith("contract_")
                    and column not in [
                        "contract_start",
                        "contract_end"
                    ]
                )
                or column.startswith("time_")
            )
        ]

    def validate_dataset(self, dataset):

        print("\nDATASET VALIDATION")
        print("-" * 60)

        features = self.get_feature_columns(
            dataset
        )

        forbidden = {
            "target",
            "expiration_value",
            "settlement_ts",
            "contract_end",
            "contract_start",
            "ticker",
            "result",
            "settlement_value_dollars"
        }

        leaked = forbidden.intersection(
            features
        )

        if leaked:

            raise RuntimeError(
                f"Forbidden features: {leaked}"
            )

        if dataset.empty:

            raise RuntimeError(
                "Training dataset is empty."
            )

        if dataset.index.duplicated().any():

            raise RuntimeError(
                "Duplicate prediction timestamps."
            )

        if (
            dataset.index >=
            dataset["contract_end"]
        ).any():

            raise RuntimeError(
                "Prediction at or after closing."
            )

        if (
            dataset.index <
            dataset["contract_start"]
        ).any():

            raise RuntimeError(
                "Prediction before contract opening."
            )

        if (
            dataset["settlement_ts"] <
            dataset["contract_end"]
        ).any():

            raise RuntimeError(
                "Unexpected settlement timing."
            )

        targets_per_contract = (
            dataset.groupby("ticker")[
                "target"
            ].nunique()
        )

        if (targets_per_contract > 1).any():

            raise RuntimeError(
                "Inconsistent contract outcomes."
            )

        print("Forbidden feature check: PASSED")
        print("Timestamp uniqueness: PASSED")
        print("Contract timing checks: PASSED")
        print("Settlement timing check: PASSED")
        print("Outcome consistency: PASSED")

    def save_dataset(self):

        dataset = self.create_dataset()

        features = self.get_feature_columns(
            dataset
        )

        metadata_columns = [
            "ticker",
            "reference_price",
            "strike_price",
            "contract_start",
            "contract_end",
            "expiration_value",
            "settlement_ts",
            "target"
        ]

        dataset = dataset[
            metadata_columns + features
        ].copy()

        dataset.to_pickle(
            self.output_path
        )

        pd.Series(
            features,
            name="feature"
        ).to_csv(
            "data/feature_columns_v3.csv",
            index=False
        )

        contracts = dataset.drop_duplicates(
            "ticker"
        )

        print("\nKALSHI V3 FEATURE REPORT")
        print("=" * 60)

        print(
            f"Usable observations: "
            f"{len(dataset):,}"
        )

        print(
            f"Total features: "
            f"{len(features):,}"
        )

        print(
            f"Unique Kalshi contracts: "
            f"{len(contracts):,}"
        )

        print(
            f"YES contracts: "
            f"{(contracts['target'] == 1).sum():,}"
        )

        print(
            f"NO contracts: "
            f"{(contracts['target'] == 0).sum():,}"
        )

        print(
            f"YES percentage: "
            f"{contracts['target'].mean():.2%}"
        )

        print(
            f"First observation: "
            f"{dataset.index.min()}"
        )

        print(
            f"Last observation: "
            f"{dataset.index.max()}"
        )

        memory = (
            dataset.memory_usage(deep=True).sum()
            / 1024 ** 2
        )

        print(
            f"Dataset memory: {memory:.2f} MB"
        )

        print("\nOBSERVATIONS BY TIME REMAINING")
        print("-" * 60)

        print(
            dataset.groupby(
                "contract_minutes_remaining"
            )["target"]
            .agg(["count", "mean"])
            .to_string()
        )

        print("\nOBSERVATIONS PER CONTRACT")
        print("-" * 60)

        print(
            dataset.groupby("ticker")
            .size()
            .value_counts()
            .sort_index()
            .to_string()
        )

        print("\nFILES SAVED")
        print("-" * 60)

        print(self.output_path)

        print("data/feature_columns_v3.csv")

        return dataset


if __name__ == "__main__":

    print("=" * 60)
    print("ETH KALSHI BOT - V3 FEATURE ENGINEERING")
    print("=" * 60)

    engine = KalshiFeatureEngineering()

    engine.save_dataset()

    print("\nV3 feature engineering complete.")
