import pandas as pd
import numpy as np

from src.market_data import MarketData


class TechnicalAnalysis:

    def calculate_indicators(self, df):

        df = df.copy().sort_index()

        close = df["close"]
        high = df["high"]
        low = df["low"]
        volume = df["volume"]

        # Exponential moving averages
        for period in [9, 21, 50, 200]:
            df[f"ema_{period}"] = close.ewm(
                span=period,
                adjust=False,
                min_periods=period
            ).mean()

        # Relative Strength Index
        delta = close.diff()

        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)

        avg_gain = gain.ewm(
            alpha=1 / 14,
            adjust=False,
            min_periods=14
        ).mean()

        avg_loss = loss.ewm(
            alpha=1 / 14,
            adjust=False,
            min_periods=14
        ).mean()

        rs = avg_gain / avg_loss.replace(0, np.nan)

        df["rsi"] = 100 - (100 / (1 + rs))

        df.loc[
            (avg_loss == 0) & (avg_gain > 0),
            "rsi"
        ] = 100

        df.loc[
            (avg_loss == 0) & (avg_gain == 0),
            "rsi"
        ] = 50

        # MACD
        ema_12 = close.ewm(
            span=12, adjust=False
        ).mean()

        ema_26 = close.ewm(
            span=26, adjust=False
        ).mean()

        df["macd"] = ema_12 - ema_26

        df["macd_signal"] = df["macd"].ewm(
            span=9, adjust=False
        ).mean()

        df["macd_histogram"] = (
            df["macd"] - df["macd_signal"]
        )

        # Bollinger Bands
        df["bb_middle"] = close.rolling(20).mean()

        std = close.rolling(20).std(ddof=0)

        df["bb_upper"] = df["bb_middle"] + 2 * std
        df["bb_lower"] = df["bb_middle"] - 2 * std

        # Average True Range
        previous_close = close.shift(1)

        true_range = pd.concat([
            high - low,
            (high - previous_close).abs(),
            (low - previous_close).abs()
        ], axis=1).max(axis=1)

        df["atr"] = true_range.ewm(
            alpha=1 / 14,
            adjust=False,
            min_periods=14
        ).mean()

        # Daily VWAP (UTC session)
        typical_price = (high + low + close) / 3

        session = df.index.normalize()

        cumulative_value = (
            typical_price * volume
        ).groupby(session).cumsum()

        cumulative_volume = volume.groupby(
            session
        ).cumsum()

        df["vwap"] = (
            cumulative_value /
            cumulative_volume.replace(0, np.nan)
        )

        # Support and resistance
        df["support"] = low.shift(1).rolling(20).min()

        df["resistance"] = (
            high.shift(1).rolling(20).max()
        )

        # Relative volume
        df["average_volume"] = (
            volume.shift(1).rolling(20).mean()
        )

        df["relative_volume"] = (
            volume /
            df["average_volume"].replace(0, np.nan)
        )

        # Price momentum
        df["momentum_3"] = close.pct_change(3) * 100
        df["momentum_5"] = close.pct_change(5) * 100

        return df

    def analyze_trend(self, df):

        latest = df.iloc[-1]

        required = [
            "ema_9",
            "ema_21",
            "ema_50",
            "rsi",
            "macd_histogram"
        ]

        if latest[required].isna().any():
            return "INSUFFICIENT DATA"

        if (
            latest["ema_9"] > latest["ema_21"]
            > latest["ema_50"]
        ):
            return "BULLISH"

        if (
            latest["ema_9"] < latest["ema_21"]
            < latest["ema_50"]
        ):
            return "BEARISH"

        return "NEUTRAL"

    def analyze_all_timeframes(self):

        market = MarketData()
        results = {}

        for timeframe in [1, 3, 5, 15, 30]:

            candles = market.get_candles(timeframe)

            analyzed = self.calculate_indicators(
                candles
            )

            results[timeframe] = analyzed

        return results


if __name__ == "__main__":

    analyzer = TechnicalAnalysis()

    print("=" * 55)
    print("ETH KALSHI BOT - TECHNICAL ANALYSIS")
    print("=" * 55)

    results = analyzer.analyze_all_timeframes()

    for timeframe, df in results.items():

        latest = df.iloc[-1]
        trend = analyzer.analyze_trend(df)

        candle_end = (
            df.index[-1] +
            pd.Timedelta(minutes=timeframe)
        )

        age = (
            pd.Timestamp.now(tz="UTC") -
            candle_end
        ).total_seconds()

        print(f"\n{timeframe}-MINUTE ANALYSIS")
        print("-" * 40)

        print(f"Trend: {trend}")
        print(f"Close: ${latest['close']:.2f}")
        print(f"RSI: {latest['rsi']:.2f}")
        print(f"EMA 9: {latest['ema_9']:.2f}")
        print(f"EMA 21: {latest['ema_21']:.2f}")
        print(f"EMA 50: {latest['ema_50']:.2f}")
        print(f"EMA 200: {latest['ema_200']:.2f}")
        print(f"MACD: {latest['macd']:.4f}")
        print(f"ATR: {latest['atr']:.4f}")
        print(f"VWAP: {latest['vwap']:.2f}")
        print(f"Support: ${latest['support']:.2f}")
        print(f"Resistance: ${latest['resistance']:.2f}")
        print(f"Relative Volume: {latest['relative_volume']:.2f}x")
        print(f"Momentum: {latest['momentum_5']:.2f}%")
        print(f"Latest candle age: {age:.0f} seconds")

        if age < 0 or age > timeframe * 60 + 15:
            print("WARNING: Candle data is stale.")

    print("\nTechnical analysis test complete.")
