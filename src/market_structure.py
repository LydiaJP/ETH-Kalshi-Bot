import numpy as np
import pandas as pd


class MarketStructure:

    def analyze(self, df):

        df = df.copy().sort_index()

        o = df["open"]
        h = df["high"]
        l = df["low"]
        c = df["close"]
        v = df["volume"]

        features = pd.DataFrame(index=df.index)

        # Rolling market structure
        for period in [10, 20, 50]:

            resistance = h.shift(1).rolling(period).max()
            support = l.shift(1).rolling(period).min()

            price_range = (
                resistance - support
            ).replace(0, np.nan)

            features[f"range_position_{period}"] = (
                c - support
            ) / price_range

            features[f"range_width_{period}"] = (
                price_range / c
            )

            features[f"breakout_up_{period}"] = (
                c > resistance
            ).astype(int)

            features[f"breakout_down_{period}"] = (
                c < support
            ).astype(int)

            # Compare consecutive historical windows.
            previous_high = resistance.shift(period)
            previous_low = support.shift(period)

            features[f"higher_high_{period}"] = (
                resistance > previous_high
            ).astype(int)

            features[f"higher_low_{period}"] = (
                support > previous_low
            ).astype(int)

            features[f"lower_high_{period}"] = (
                resistance < previous_high
            ).astype(int)

            features[f"lower_low_{period}"] = (
                support < previous_low
            ).astype(int)

            # Failed breakouts / price rejection
            features[f"upper_rejection_{period}"] = (
                (h > resistance) &
                (c < resistance)
            ).astype(int)

            features[f"lower_rejection_{period}"] = (
                (l < support) &
                (c > support)
            ).astype(int)

        # Trend efficiency
        for period in [10, 20, 50]:

            net_movement = (
                c - c.shift(period)
            ).abs()

            total_movement = (
                c.diff().abs().rolling(period).sum()
            )

            features[f"efficiency_{period}"] = (
                net_movement /
                total_movement.replace(0, np.nan)
            )

        # Directional price movement
        for period in [5, 10, 20]:

            features[f"bullish_ratio_{period}"] = (
                (c > o).astype(float)
                .rolling(period).mean()
            )

            features[f"bearish_ratio_{period}"] = (
                (c < o).astype(float)
                .rolling(period).mean()
            )

        # Candle-based volume pressure proxy.
        # This is not actual order-book imbalance.
        candle_range = (h - l).replace(0, np.nan)

        close_location = (
            (2 * c - h - l) / candle_range
        )

        signed_volume = close_location * v

        for period in [5, 10, 20]:

            features[f"volume_pressure_{period}"] = (
                signed_volume.rolling(period).sum() /
                v.rolling(period).sum().replace(
                    0, np.nan
                )
            )

        # Volume expansion
        features["volume_expansion"] = (
            v.rolling(5).mean() /
            v.shift(5).rolling(20).mean().replace(
                0, np.nan
            )
        )

        return features.replace(
            [np.inf, -np.inf], np.nan
        )


if __name__ == "__main__":

    df = pd.read_csv(
        "data/ETH_1m.csv",
        parse_dates=["timestamp"]
    ).set_index("timestamp").sort_index()

    analyzer = MarketStructure()
    features = analyzer.analyze(df)

    print("=" * 55)
    print("ETH KALSHI BOT - MARKET STRUCTURE")
    print("=" * 55)

    print(f"Historical candles: {len(df):,}")
    print(f"Structure features: {len(features.columns)}")

    print("\nLATEST MARKET STRUCTURE")
    print("-" * 45)

    print(features.iloc[-1].to_string())

    print("\nMarket structure test complete.")
