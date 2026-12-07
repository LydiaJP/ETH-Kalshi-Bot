import numpy as np
import pandas as pd


class MarketRegime:

    def analyze(self, df):

        df = df.copy().sort_index()

        high = df["high"]
        low = df["low"]
        close = df["close"]

        features = pd.DataFrame(index=df.index)

        # Exponential moving averages
        ema_20 = close.ewm(
            span=20,
            adjust=False,
            min_periods=20
        ).mean()

        ema_50 = close.ewm(
            span=50,
            adjust=False,
            min_periods=50
        ).mean()

        features["trend_strength"] = (
            ema_20 / ema_50 - 1
        )

        features["ema_slope"] = (
            ema_20.pct_change(5)
        )

        # Average Directional Index
        up_move = high.diff()
        down_move = -low.diff()

        plus_dm = up_move.where(
            (up_move > down_move) &
            (up_move > 0), 0.0
        )

        minus_dm = down_move.where(
            (down_move > up_move) &
            (down_move > 0), 0.0
        )

        true_range = pd.concat([
            high - low,
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs()
        ], axis=1).max(axis=1)

        atr = true_range.ewm(
            alpha=1 / 14,
            adjust=False,
            min_periods=14
        ).mean()

        plus_di = 100 * plus_dm.ewm(
            alpha=1 / 14,
            adjust=False,
            min_periods=14
        ).mean() / atr.replace(0, np.nan)

        minus_di = 100 * minus_dm.ewm(
            alpha=1 / 14,
            adjust=False,
            min_periods=14
        ).mean() / atr.replace(0, np.nan)

        dx = (
            100 * (plus_di - minus_di).abs() /
            (plus_di + minus_di).replace(
                0, np.nan
            )
        )

        adx = dx.ewm(
            alpha=1 / 14,
            adjust=False,
            min_periods=14
        ).mean()

        features["adx"] = adx / 100

        features["directional_balance"] = (
            plus_di - minus_di
        ) / 100

        # Historical volatility
        returns = np.log(close).diff()

        volatility = returns.rolling(20).std()

        historical_volatility = (
            volatility.shift(1)
            .rolling(100).median()
        )

        volatility_ratio = (
            volatility /
            historical_volatility.replace(
                0, np.nan
            )
        )

        features["volatility"] = volatility

        features["volatility_ratio"] = (
            volatility_ratio
        )

        features["atr_normalized"] = (
            atr / close
        )

        # Trend regime classifications
        bullish = (
            (adx >= 25) &
            (ema_20 > ema_50) &
            (plus_di > minus_di)
        )

        bearish = (
            (adx >= 25) &
            (ema_20 < ema_50) &
            (minus_di > plus_di)
        )

        ranging = adx < 20

        transitional = (
            ~bullish & ~bearish & ~ranging
        )

        features["regime_bullish"] = (
            bullish.astype(int)
        )

        features["regime_bearish"] = (
            bearish.astype(int)
        )

        features["regime_ranging"] = (
            ranging.astype(int)
        )

        features["regime_transitional"] = (
            transitional.astype(int)
        )

        # Volatility regime classifications
        features["volatility_low"] = (
            volatility_ratio < 0.75
        ).astype(int)

        features["volatility_normal"] = (
            (volatility_ratio >= 0.75) &
            (volatility_ratio < 1.5)
        ).astype(int)

        features["volatility_high"] = (
            (volatility_ratio >= 1.5) &
            (volatility_ratio < 2.5)
        ).astype(int)

        features["volatility_extreme"] = (
            volatility_ratio >= 2.5
        ).astype(int)

        return features.replace(
            [np.inf, -np.inf], np.nan
        )

    def describe(self, features):

        latest = features.iloc[-1]

        if latest.isna().any():
            return "INSUFFICIENT DATA", "UNKNOWN"

        if latest["regime_bullish"]:
            trend = "BULLISH"

        elif latest["regime_bearish"]:
            trend = "BEARISH"

        elif latest["regime_ranging"]:
            trend = "RANGING"

        else:
            trend = "TRANSITIONAL"

        if latest["volatility_extreme"]:
            volatility = "EXTREME"

        elif latest["volatility_high"]:
            volatility = "HIGH"

        elif latest["volatility_low"]:
            volatility = "LOW"

        else:
            volatility = "NORMAL"

        return trend, volatility


if __name__ == "__main__":

    analyzer = MarketRegime()

    print("=" * 55)
    print("ETH KALSHI BOT - MARKET REGIME")
    print("=" * 55)

    for timeframe in [1, 3, 5, 15, 30]:

        df = pd.read_csv(
            f"data/ETH_{timeframe}m.csv",
            parse_dates=["timestamp"]
        ).set_index("timestamp").sort_index()

        features = analyzer.analyze(df)

        trend, volatility = analyzer.describe(
            features
        )

        latest = features.iloc[-1]

        print(f"\n{timeframe}-MINUTE REGIME")
        print("-" * 45)

        print(f"Trend regime: {trend}")
        print(f"Volatility regime: {volatility}")
        print(f"ADX: {latest['adx'] * 100:.2f}")

        print(
            f"Trend strength: "
            f"{latest['trend_strength']:.4%}"
        )

        print(
            f"Volatility ratio: "
            f"{latest['volatility_ratio']:.2f}x"
        )

        print(f"Features: {len(features.columns)}")

    print("\nMarket regime test complete.")
