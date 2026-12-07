import time
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.special import ndtr


class MarketAwareFeatureEngineering:

    def __init__(self):

        self.data_dir = Path("data")

        self.pricing_path = (
            self.data_dir
            / "kalshi"
            / "pricing"
            / "full"
            / "all_contract_prices.pkl"
        )

        self.dataset_path = (
            self.data_dir
            / "training_dataset_v3.pkl"
        )

    def load_eth_dataset(self):

        print("\nLOADING V3 ETH DATASET")
        print("=" * 65)

        df = pd.read_pickle(
            self.dataset_path
        )

        df.index = pd.to_datetime(
            df.index,
            utc=True
        )

        df.index.name = "timestamp"

        df = df.reset_index()

        for column in [
            "contract_start",
            "contract_end",
            "settlement_ts"
        ]:

            df[column] = pd.to_datetime(
                df[column],
                utc=True
            )

        feature_columns = pd.read_csv(
            self.data_dir
            / "feature_columns_v3.csv"
        )["feature"].tolist()

        print(
            f"ETH observations: {len(df):,}"
        )

        print(
            f"Existing features: "
            f"{len(feature_columns):,}"
        )

        print(
            f"ETH contracts: "
            f"{df['ticker'].nunique():,}"
        )

        return df, feature_columns

    def load_market_prices(self):

        print("\nLOADING KALSHI PRICING")
        print("=" * 65)

        df = pd.read_pickle(
            self.pricing_path
        )

        df["timestamp"] = pd.to_datetime(
            df["timestamp"],
            utc=True
        )

        df = df.sort_values([
            "ticker",
            "timestamp"
        ]).reset_index(drop=True)

        if df.duplicated([
            "ticker",
            "timestamp"
        ]).any():

            raise RuntimeError(
                "Duplicate market observations."
            )

        if not df.groupby(
            "ticker"
        ).size().eq(15).all():

            raise RuntimeError(
                "Incomplete contract histories."
            )

        print(
            f"Market observations: {len(df):,}"
        )

        print(
            f"Market contracts: "
            f"{df['ticker'].nunique():,}"
        )

        return df

    @staticmethod
    def safe_logit(probability):

        probability = np.clip(
            probability,
            0.001,
            0.999
        )

        return np.log(
            probability / (1 - probability)
        )

    def build_market_features(self, df):

        print("\nBUILDING MARKET FEATURES")
        print("=" * 65)

        features = pd.DataFrame(
            index=df.index
        )

        group = df.groupby(
            "ticker",
            sort=False
        )

        midpoint = df["market_midpoint"]

        spread = df["spread"]

        volume = df["volume"]

        interest = df["open_interest"]

        # -------------------------------------
        # 1. MARKET PROBABILITY
        # -------------------------------------

        print("1. Market probability")

        features["kalshi_probability"] = (
            midpoint
        )

        features["kalshi_logit"] = (
            self.safe_logit(midpoint)
        )

        features["kalshi_confidence"] = (
            np.maximum(
                midpoint,
                1 - midpoint
            )
        )

        features["kalshi_distance_from_neutral"] = (
            midpoint - 0.5
        )

        features["kalshi_probability_uncertainty"] = (
            midpoint * (1 - midpoint)
        )

        features["kalshi_yes_bid"] = (
            df["yes_bid_close"]
        )

        features["kalshi_yes_ask"] = (
            df["yes_ask_close"]
        )

        features["kalshi_no_bid"] = (
            df["no_bid_close"]
        )

        features["kalshi_no_ask"] = (
            df["no_ask_close"]
        )

        # -------------------------------------
        # 2. PROBABILITY MOMENTUM
        # -------------------------------------

        print("2. Probability momentum")

        for period in [1, 2, 3, 5]:

            previous = group[
                "market_midpoint"
            ].shift(period)

            features[
                f"kalshi_momentum_{period}"
            ] = midpoint - previous

            features[
                f"kalshi_logit_momentum_{period}"
            ] = (
                self.safe_logit(midpoint)
                - self.safe_logit(previous)
            )

        momentum = features[
            "kalshi_momentum_1"
        ]

        previous_momentum = momentum.groupby(
            df["ticker"]
        ).shift(1)

        features["kalshi_acceleration"] = (
            momentum - previous_momentum
        )

        opening_midpoint = group[
            "market_midpoint"
        ].transform("first")

        features["kalshi_move_since_first_minute"] = (
            midpoint - opening_midpoint
        )

        # -------------------------------------
        # 3. PROBABILITY TREND AND VOLATILITY
        # -------------------------------------

        print("3. Probability trend and volatility")

        for period in [3, 5, 10]:

            average = group[
                "market_midpoint"
            ].transform(
                lambda s: s.rolling(
                    period,
                    min_periods=2
                ).mean()
            )

            volatility = group[
                "market_midpoint"
            ].transform(
                lambda s: s.rolling(
                    period,
                    min_periods=2
                ).std()
            )

            features[
                f"kalshi_probability_mean_{period}"
            ] = average

            features[
                f"kalshi_probability_std_{period}"
            ] = volatility

            features[
                f"kalshi_probability_deviation_{period}"
            ] = midpoint - average

        running_high = group[
            "market_midpoint"
        ].cummax()

        running_low = group[
            "market_midpoint"
        ].cummin()

        features["kalshi_running_range"] = (
            running_high - running_low
        )

        features["kalshi_distance_from_high"] = (
            midpoint - running_high
        )

        features["kalshi_distance_from_low"] = (
            midpoint - running_low
        )

        # -------------------------------------
        # 4. BID/ASK SPREAD
        # -------------------------------------

        print("4. Bid/ask spread")

        features["kalshi_spread"] = spread

        features["kalshi_spread_change"] = (
            group["spread"].diff()
        )

        features["kalshi_spread_relative"] = (
            spread
            / midpoint.clip(lower=0.001)
        )

        for period in [3, 5]:

            average_spread = group[
                "spread"
            ].transform(
                lambda s: s.rolling(
                    period,
                    min_periods=1
                ).mean()
            )

            features[
                f"kalshi_spread_mean_{period}"
            ] = average_spread

            features[
                f"kalshi_spread_ratio_{period}"
            ] = (
                spread
                / average_spread.clip(
                    lower=0.001
                )
            )

        # -------------------------------------
        # 5. CONTRACT CANDLESTICKS
        # -------------------------------------

        print("5. Contract candlesticks")

        candle_open = df["price_open"]
        candle_high = df["price_high"]
        candle_low = df["price_low"]
        candle_close = df["price_close"]

        candle_range = (
            candle_high - candle_low
        )

        candle_body = (
            candle_close - candle_open
        )

        features["kalshi_trade_price"] = (
            candle_close
        )

        features["kalshi_candle_range"] = (
            candle_range
        )

        features["kalshi_candle_body"] = (
            candle_body
        )

        features["kalshi_candle_body_ratio"] = (
            candle_body
            / candle_range.replace(0, np.nan)
        )

        features["kalshi_upper_wick"] = (
            candle_high
            - df[[
                "price_open",
                "price_close"
            ]].max(axis=1)
        )

        features["kalshi_lower_wick"] = (
            df[[
                "price_open",
                "price_close"
            ]].min(axis=1)
            - candle_low
        )

        features["kalshi_trade_midpoint_difference"] = (
            candle_close - midpoint
        )

        features["kalshi_bullish_candle"] = (
            candle_body.gt(0)
            .where(candle_body.notna())
        )

        features["kalshi_bearish_candle"] = (
            candle_body.lt(0)
            .where(candle_body.notna())
        )

        # -------------------------------------
        # 6. VOLUME ANALYSIS
        # -------------------------------------

        print("6. Volume analysis")

        features["kalshi_log_volume"] = (
            np.log1p(volume)
        )

        features["kalshi_cumulative_log_volume"] = (
            np.log1p(
                group["volume"].cumsum()
            )
        )

        features["kalshi_volume_change"] = (
            np.log1p(volume)
            - np.log1p(
                group["volume"].shift(1)
            )
        )

        for period in [3, 5]:

            previous_average = group[
                "volume"
            ].transform(
                lambda s: s.shift(1).rolling(
                    period,
                    min_periods=1
                ).mean()
            )

            features[
                f"kalshi_relative_volume_{period}"
            ] = (
                volume
                / previous_average.clip(
                    lower=1
                )
            )

        features["kalshi_zero_volume"] = (
            volume.eq(0).astype(int)
        )

        # -------------------------------------
        # 7. OPEN INTEREST
        # -------------------------------------

        print("7. Open interest")

        features["kalshi_log_open_interest"] = (
            np.log1p(interest)
        )

        features["kalshi_open_interest_change"] = (
            group["open_interest"].diff()
        )

        features["kalshi_open_interest_log_change"] = (
            np.log1p(interest)
            - np.log1p(
                group["open_interest"].shift(1)
            )
        )

        opening_interest = group[
            "open_interest"
        ].transform("first")

        features[
            "kalshi_open_interest_since_first_minute"
        ] = (
            np.log1p(interest)
            - np.log1p(opening_interest)
        )

        features["kalshi_volume_interest_ratio"] = (
            volume
            / interest.clip(lower=1)
        )

        # -------------------------------------
        # 8. VOLUME-WEIGHTED TRADE PRICE
        # -------------------------------------

        print("8. Volume-weighted trade price")

        traded = (
            candle_close.notna()
            & volume.gt(0)
        )

        effective_volume = volume.where(
            traded,
            0
        )

        weighted_price = (
            candle_close.fillna(0)
            * effective_volume
        )

        cumulative_value = weighted_price.groupby(
            df["ticker"]
        ).cumsum()

        cumulative_volume = effective_volume.groupby(
            df["ticker"]
        ).cumsum()

        vwap_proxy = (
            cumulative_value
            / cumulative_volume.replace(
                0,
                np.nan
            )
        )

        features["kalshi_vwap_proxy"] = (
            vwap_proxy
        )

        features["kalshi_vwap_distance"] = (
            midpoint - vwap_proxy
        )

        # -------------------------------------
        # 9. CONTRACT HISTORY AVAILABILITY
        # -------------------------------------

        print("9. Contract history availability")

        features["kalshi_observed_minutes"] = (
            group.cumcount() + 1
        )

        features["kalshi_trade_price_missing"] = (
            candle_close.isna().astype(int)
        )

        features = features.replace(
            [np.inf, -np.inf],
            np.nan
        ).astype(np.float32)

        feature_columns = (
            features.columns.tolist()
        )

        metadata = df[[
            "ticker",
            "timestamp",
            "valid_quote"
        ]].copy()

        result = pd.concat(
            [metadata, features],
            axis=1
        )

        print(
            f"Market features created: "
            f"{len(feature_columns):,}"
        )

        return result, feature_columns

    def build_cross_market_features(self, df):

        print("\nBUILDING CROSS-MARKET FEATURES")
        print("=" * 65)

        features = pd.DataFrame(
            index=df.index
        )

        statistical_probability = ndtr(
            df["contract_normalized_distance"]
        )

        market_probability = df[
            "kalshi_probability"
        ]

        features["cross_statistical_probability"] = (
            statistical_probability
        )

        features["cross_probability_difference"] = (
            statistical_probability
            - market_probability
        )

        features["cross_absolute_disagreement"] = (
            np.abs(
                statistical_probability
                - market_probability
            )
        )

        features["cross_logit_difference"] = (
            self.safe_logit(
                statistical_probability
            )
            - self.safe_logit(
                market_probability
            )
        )

        features["cross_direction_agreement"] = (
            (
                statistical_probability >= 0.5
            ) == (
                market_probability >= 0.5
            )
        ).astype(int)

        features["cross_yes_edge_before_fees"] = (
            statistical_probability
            - df["kalshi_yes_ask"]
        )

        features["cross_no_edge_before_fees"] = (
            1
            - statistical_probability
            - df["kalshi_no_ask"]
        )

        features["cross_eth_market_direction_agreement"] = (
            (
                df["contract_distance"] >= 0
            ) == (
                market_probability >= 0.5
            )
        ).astype(int)

        for period in [1, 3, 5]:

            eth_return = (
                f"tf_1m_return_{period}"
            )

            market_momentum = (
                f"kalshi_momentum_{period}"
            )

            features[
                f"cross_momentum_agreement_{period}"
            ] = (
                np.sign(df[eth_return])
                * np.sign(df[market_momentum])
            )

            features[
                f"cross_momentum_interaction_{period}"
            ] = (
                df[eth_return]
                * df[market_momentum]
            )

        features["cross_distance_spread_interaction"] = (
            df["contract_normalized_distance"]
            * df["kalshi_spread"]
        )

        features["cross_disagreement_time_interaction"] = (
            features["cross_probability_difference"]
            * df["contract_elapsed_fraction"]
        )

        features["cross_disagreement_volume_interaction"] = (
            features["cross_probability_difference"]
            * df["kalshi_log_volume"]
        )

        features = features.replace(
            [np.inf, -np.inf],
            np.nan
        ).astype(np.float32)

        return features

    def validate_dataset(
        self,
        df,
        feature_columns
    ):

        print("\nVALIDATING V4 DATASET")
        print("=" * 65)

        forbidden = {
            "target",
            "result",
            "expiration_value",
            "settlement_value",
            "settlement_value_dollars",
            "settlement_ts",
            "contract_start",
            "contract_end",
            "ticker",
            "timestamp"
        }

        leakage = (
            forbidden
            & set(feature_columns)
        )

        if leakage:

            raise RuntimeError(
                f"Forbidden features: {leakage}"
            )

        if len(feature_columns) != len(
            set(feature_columns)
        ):

            raise RuntimeError(
                "Duplicate feature names."
            )

        if df.duplicated([
            "ticker",
            "timestamp"
        ]).any():

            raise RuntimeError(
                "Duplicate training observations."
            )

        if not (
            df["timestamp"]
            > df["contract_start"]
        ).all():

            raise RuntimeError(
                "Opening-minute leakage."
            )

        if not (
            df["timestamp"]
            < df["contract_end"]
        ).all():

            raise RuntimeError(
                "Expiration-minute leakage."
            )

        if not (
            df["settlement_ts"]
            >= df["contract_end"]
        ).all():

            raise RuntimeError(
                "Invalid settlement timestamps."
            )

        if not df["target"].isin(
            [0, 1]
        ).all():

            raise RuntimeError(
                "Invalid target values."
            )

        if not df[
            "kalshi_probability"
        ].between(0, 1).all():

            raise RuntimeError(
                "Invalid market probabilities."
            )

        if np.isinf(
            df[feature_columns].to_numpy()
        ).any():

            raise RuntimeError(
                "Infinite feature values."
            )

        print("PASS: Feature whitelist")
        print("PASS: Unique observations")
        print("PASS: Opening-minute exclusion")
        print("PASS: Expiration-minute exclusion")
        print("PASS: Settlement chronology")
        print("PASS: Binary target validation")
        print("PASS: Probability validation")
        print("PASS: Infinite-value validation")

    def create_dataset(self):

        eth, eth_columns = (
            self.load_eth_dataset()
        )

        prices = self.load_market_prices()

        market, market_columns = (
            self.build_market_features(prices)
        )

        print("\nMERGING ETH AND KALSHI DATA")
        print("=" * 65)

        dataset = eth.merge(
            market,
            on=["ticker", "timestamp"],
            how="inner",
            validate="one_to_one"
        )

        print(
            f"Matched observations: "
            f"{len(dataset):,}"
        )

        dataset = dataset[
            dataset["valid_quote"]
            & (
                dataset["timestamp"]
                > dataset["contract_start"]
            )
            & (
                dataset["timestamp"]
                < dataset["contract_end"]
            )
        ].copy()

        cross_features = (
            self.build_cross_market_features(
                dataset
            )
        )

        cross_columns = (
            cross_features.columns.tolist()
        )

        dataset = pd.concat(
            [dataset, cross_features],
            axis=1
        )

        feature_columns = (
            eth_columns
            + market_columns
            + cross_columns
        )

        dataset = dataset.sort_values(
            "timestamp"
        ).reset_index(drop=True)

        self.validate_dataset(
            dataset,
            feature_columns
        )

        print("\nFEATURE COUNTS")
        print("=" * 65)

        print(
            f"ETH features: {len(eth_columns):,}"
        )

        print(
            f"Kalshi features: "
            f"{len(market_columns):,}"
        )

        print(
            f"Cross-market features: "
            f"{len(cross_columns):,}"
        )

        print(
            f"Total features: "
            f"{len(feature_columns):,}"
        )

        return dataset, feature_columns

    def report(self, dataset, feature_columns):

        print("\nV4 DATASET REPORT")
        print("=" * 65)

        print(
            f"Training observations: "
            f"{len(dataset):,}"
        )

        print(
            f"Unique contracts: "
            f"{dataset['ticker'].nunique():,}"
        )

        print(
            f"Total features: "
            f"{len(feature_columns):,}"
        )

        print(
            f"YES outcomes: "
            f"{dataset['target'].sum():,}"
        )

        print(
            f"NO outcomes: "
            f"{(dataset['target'] == 0).sum():,}"
        )

        print(
            f"YES outcome rate: "
            f"{dataset['target'].mean():.2%}"
        )

        print(
            f"First observation: "
            f"{dataset['timestamp'].min()}"
        )

        print(
            f"Last observation: "
            f"{dataset['timestamp'].max()}"
        )

        print("\nOBSERVATIONS BY MINUTES REMAINING")
        print("=" * 65)

        print(
            dataset.groupby(
                "contract_minutes_remaining"
            ).size().sort_index(
                ascending=False
            ).to_string()
        )

        print("\nMISSING FEATURE VALUES")
        print("=" * 65)

        missing = (
            dataset[feature_columns]
            .isna()
            .mean()
            .sort_values(ascending=False)
        )

        missing = missing[missing > 0]

        if missing.empty:

            print("No missing feature values.")

        else:

            print(
                (missing.head(20) * 100)
                .round(2)
                .to_string()
            )

        print("\nMARKET FEATURE SUMMARY")
        print("=" * 65)

        print(
            dataset[[
                "kalshi_probability",
                "kalshi_spread",
                "kalshi_confidence",
                "cross_statistical_probability",
                "cross_probability_difference",
                "cross_absolute_disagreement"
            ]].describe().to_string()
        )

    def save_dataset(
        self,
        dataset,
        feature_columns
    ):

        path = (
            self.data_dir
            / "training_dataset_v4.pkl"
        )

        dataset.to_pickle(path)

        pd.DataFrame({
            "feature": feature_columns
        }).to_csv(
            self.data_dir
            / "feature_columns_v4.csv",
            index=False
        )

        missing = (
            dataset[feature_columns]
            .isna()
            .mean()
            .rename("missing_fraction")
        )

        missing.to_csv(
            self.data_dir
            / "feature_missingness_v4.csv"
        )

        print("\nFILES SAVED")
        print("=" * 65)

        print(path)

        print(
            self.data_dir
            / "feature_columns_v4.csv"
        )

        print(
            self.data_dir
            / "feature_missingness_v4.csv"
        )

        print(
            f"Dataset size: "
            f"{path.stat().st_size / 1024**2:.2f} MB"
        )

    def run(self):

        started = time.time()

        dataset, feature_columns = (
            self.create_dataset()
        )

        self.report(
            dataset,
            feature_columns
        )

        self.save_dataset(
            dataset,
            feature_columns
        )

        elapsed = time.time() - started

        print(
            f"\nRuntime: {elapsed:.2f} seconds"
        )

        print(
            "V4 feature engineering complete."
        )


if __name__ == "__main__":

    print("=" * 65)
    print("ETH KALSHI BOT - V4 FEATURE ENGINEERING")
    print("=" * 65)

    engineer = MarketAwareFeatureEngineering()

    engineer.run()
