import pandas as pd
import numpy as np

from src.market_data import MarketData


class PatternRecognition:

    def detect_patterns(self, df):

        df = df.copy().sort_index()

        o = df["open"]
        h = df["high"]
        l = df["low"]
        c = df["close"]

        body = (c - o).abs()
        candle_range = (h - l).replace(0, np.nan)

        upper_wick = h - pd.concat(
            [o, c], axis=1
        ).max(axis=1)

        lower_wick = pd.concat(
            [o, c], axis=1
        ).min(axis=1) - l

        bullish = c > o
        bearish = c < o

        prior_downtrend = c.shift(1) < c.shift(4)
        prior_uptrend = c.shift(1) > c.shift(4)

        # Doji
        df["doji"] = (
            body <= candle_range * 0.10
        )

        # Hammer
        df["hammer"] = (
            (lower_wick >= body * 2) &
            (upper_wick <= body * 0.5) &
            (body > candle_range * 0.10) &
            prior_downtrend
        )

        # Shooting star
        df["shooting_star"] = (
            (upper_wick >= body * 2) &
            (lower_wick <= body * 0.5) &
            (body > candle_range * 0.10) &
            prior_uptrend
        )

        # Bullish engulfing
        df["bullish_engulfing"] = (
            bullish &
            bearish.shift(1, fill_value=False) &
            (o <= c.shift(1)) &
            (c >= o.shift(1)) &
            (body > body.shift(1))
        )

        # Bearish engulfing
        df["bearish_engulfing"] = (
            bearish &
            bullish.shift(1, fill_value=False) &
            (o >= c.shift(1)) &
            (c <= o.shift(1)) &
            (body > body.shift(1))
        )

        # Morning star approximation
        df["morning_star"] = (
            bearish.shift(2, fill_value=False) &
            (body.shift(1) < body.shift(2) * 0.5) &
            bullish &
            (c > (
                o.shift(2) + c.shift(2)
            ) / 2)
        )

        # Evening star approximation
        df["evening_star"] = (
            bullish.shift(2, fill_value=False) &
            (body.shift(1) < body.shift(2) * 0.5) &
            bearish &
            (c < (
                o.shift(2) + c.shift(2)
            ) / 2)
        )

        # Three white soldiers
        df["three_white_soldiers"] = (
            bullish &
            bullish.shift(1, fill_value=False) &
            bullish.shift(2, fill_value=False) &
            (c > c.shift(1)) &
            (c.shift(1) > c.shift(2)) &
            (body > candle_range * 0.5) &
            (body.shift(1) >
             candle_range.shift(1) * 0.5) &
            (body.shift(2) >
             candle_range.shift(2) * 0.5)
        )

        # Three black crows
        df["three_black_crows"] = (
            bearish &
            bearish.shift(1, fill_value=False) &
            bearish.shift(2, fill_value=False) &
            (c < c.shift(1)) &
            (c.shift(1) < c.shift(2)) &
            (body > candle_range * 0.5) &
            (body.shift(1) >
             candle_range.shift(1) * 0.5) &
            (body.shift(2) >
             candle_range.shift(2) * 0.5)
        )

        return df

    def get_latest_patterns(self, df):

        pattern_names = [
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

        latest = df.iloc[-1]

        detected = []

        for pattern in pattern_names:

            if bool(latest[pattern]):
                detected.append(
                    pattern.replace("_", " ").title()
                )

        return detected


if __name__ == "__main__":

    market = MarketData()
    detector = PatternRecognition()

    print("=" * 55)
    print("ETH KALSHI BOT - PATTERN RECOGNITION")
    print("=" * 55)

    for timeframe in [1, 3, 5, 15, 30]:

        candles = market.get_candles(timeframe)

        analyzed = detector.detect_patterns(candles)

        patterns = detector.get_latest_patterns(
            analyzed
        )

        print(f"\n{timeframe}-MINUTE ANALYSIS")
        print("-" * 40)

        print(f"Latest candle: {analyzed.index[-1]}")
        print(f"Close: ${analyzed.iloc[-1]['close']:.2f}")

        if patterns:

            for pattern in patterns:
                print(f"Detected: {pattern}")

        else:
            print("No significant pattern detected.")

    print("\nPattern recognition test complete.")
