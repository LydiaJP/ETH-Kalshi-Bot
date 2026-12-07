from pathlib import Path

import numpy as np
import pandas as pd

from src.indicators import TechnicalAnalysis
from src.pattern_recognition import PatternRecognition


class FeatureEngineering:

    TIMEFRAMES = [1, 3, 5, 15, 30]

    PATTERNS = [
        "doji",
        "hammer",
        "shooting_star",
        "bullish_engulfing",
        "bearish_engulfing",
        "morning_star",
        "evening_star",
        "three_white_soldiers",
        "three_black_crows"
    ]

    def __init__(self):

        self.analyzer = TechnicalAnalysis()
        self.detector = PatternRecognition()
        self.data_dir = Path("data")

    def load_data(self, timeframe):

        path = self.data_dir / f"ETH_{timeframe}m.csv"

        df = pd.read_csv(path)

        df["timestamp"] = pd.to_datetime(
            df["timestamp"], utc=True
        )

        return (
            df.drop_duplicates("timestamp")
            .set_index("timestamp")
            .sort_index()
        )

    def build_features(self, df, timeframe):

        df = self.analyzer.calculate_indicators(df)
        df = self.detector.detect_patterns(df)

        close = df["close"]
        features = pd.DataFrame(index=df.index)

        # Price returns
        for period in [1, 3, 5, 10, 15]:

            features[f"return_{period}"] = (
                close.pct_change(period)
            )

        # Distance from moving averages
        for period in [9, 21, 50, 200]:

            features[f"ema_distance_{period}"] = (
                close / df[f"ema_{period}"] - 1
            )

        # Moving average relationships
        features["ema_9_21"] = (
            df["ema_9"] / df["ema_21"] - 1
        )

        features["ema_21_50"] = (
            df["ema_21"] / df["ema_50"] - 1
        )

        # Momentum
        features["rsi"] = df["rsi"] / 100

        features["macd"] = (
            df["macd"] / close
        )

        features["macd_histogram"] = (
            df["macd_histogram"] / close
        )

        # Volatility
        features["atr"] = df["atr"] / close

        features["bb_width"] = (
            df["bb_upper"] - df["bb_lower"]
        ) / close

        features["bb_position"] = (
            (close - df["bb_lower"]) /
            (df["bb_upper"] - df["bb_lower"])
        )

        # Support and resistance
        features["support_distance"] = (
            close / df["support"] - 1
        )

        features["resistance_distance"] = (
            close / df["resistance"] - 1
        )

        # Volume
        features["relative_volume"] = (
            df["relative_volume"]
        )

        # Candle structure
        candle_range = (
            df["high"] - df["low"]
        ).replace(0, np.nan)

        features["candle_body"] = (
            df["close"] - df["open"]
        ) / candle_range

        features["candle_range"] = (
            candle_range / close
        )

        features["upper_wick"] = (
            df["high"] -
            df[["open", "close"]].max(axis=1)
        ) / candle_range

        features["lower_wick"] = (
            df[["open", "close"]].min(axis=1) -
            df["low"]
        ) / candle_range

        # Candlestick patterns
        for pattern in self.PATTERNS:

            features[pattern] = (
                df[pattern].astype(int)
            )

        # A candle is only available after it closes.
        features.index = (
            features.index +
            pd.Timedelta(minutes=timeframe)
        )

        features.index.name = "timestamp"

        return features.add_prefix(
            f"tf_{timeframe}m_"
        )

    def create_dataset(self):

        base = self.load_data(1)

        # Decision time is the end of each 1m candle.
        dataset = pd.DataFrame(
            index=base.index +
            pd.Timedelta(minutes=1)
        )

        dataset.index.name = "timestamp"

        dataset["reference_price"] = (
            base["close"].to_numpy()
        )

        for timeframe in self.TIMEFRAMES:

            print(
                f"Building {timeframe}-minute features..."
            )

            raw = self.load_data(timeframe)

            features = self.build_features(
                raw, timeframe
            )

            dataset = pd.merge_asof(
                dataset.sort_index(),
                features.sort_index(),
                left_index=True,
                right_index=True,
                direction="backward",
                tolerance=pd.Timedelta(
                    minutes=timeframe
                )
            )
        
        dataset = dataset.copy()
        
        # Initial experiment:
        # Predict direction over the next 15 minutes.
        future_index = (
            dataset.index +
            pd.Timedelta(minutes=15)
        )

        future_price = dataset[
            "reference_price"
        ].reindex(future_index)

        dataset["future_price"] = (
            future_price.to_numpy()
        )

        dataset["future_return"] = (
            dataset["future_price"] /
            dataset["reference_price"] - 1
        )

        dataset = dataset.replace(
            [np.inf, -np.inf], np.nan
        ).dropna()

        dataset["target"] = (
            dataset["future_return"] > 0
        ).astype(int)

        return dataset

    def save_dataset(self):

        dataset = self.create_dataset()

        path = self.data_dir / "training_dataset.csv"

        dataset.to_csv(path)

        feature_columns = [
            column for column in dataset.columns
            if column.startswith("tf_")
        ]

        print("\nFEATURE ENGINEERING REPORT")
        print("-" * 45)

        print(f"Usable samples: {len(dataset):,}")
        print(f"Total features: {len(feature_columns)}")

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

        print(f"First sample: {dataset.index.min()}")
        print(f"Last sample: {dataset.index.max()}")

        print(f"\nSaved dataset: {path}")

        return dataset


if __name__ == "__main__":

    print("=" * 55)
    print("ETH KALSHI BOT - FEATURE ENGINEERING")
    print("=" * 55)

    engine = FeatureEngineering()
    engine.save_dataset()

    print("\nFeature engineering complete.")
