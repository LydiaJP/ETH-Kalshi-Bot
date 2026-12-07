import requests
import pandas as pd
from datetime import datetime, timezone


class MarketData:

    BASE_URL = "https://api.exchange.coinbase.com"

    def __init__(self, symbol="ETH-USD"):
        self.symbol = symbol
        self.session = requests.Session()
        self.session.headers.update({
            "Accept": "application/json",
            "User-Agent": "ETH-Kalshi-Bot/1.0"
        })

    def _get(self, endpoint, params=None):
        response = self.session.get(
            f"{self.BASE_URL}{endpoint}",
            params=params,
            timeout=15
        )
        response.raise_for_status()
        return response.json()

    def get_current_price(self):
        data = self._get(
            f"/products/{self.symbol}/ticker"
        )

        return float(data["price"])

    def get_candles(self, timeframe=1, limit=250):
        supported = {
            1: 60,
            3: 60,
            5: 300,
            15: 900,
            30: 900
        }

        if timeframe not in supported:
            raise ValueError("Unsupported timeframe")

        data = self._get(
            f"/products/{self.symbol}/candles",
            params={
                "granularity": supported[timeframe]
            }
        )

        df = pd.DataFrame(
            data,
            columns=[
                "timestamp",
                "low",
                "high",
                "open",
                "close",
                "volume"
            ]
        )

        if df.empty:
            raise RuntimeError("No candle data received")

        df["timestamp"] = pd.to_datetime(
            df["timestamp"],
            unit="s",
            utc=True
        )

        df = (
            df.drop_duplicates("timestamp")
            .sort_values("timestamp")
            .set_index("timestamp")
        )

        df = df.astype(float)

        # Aggregate candles for unsupported intervals.
        if timeframe in (3, 30):
            source_count = 3 if timeframe == 3 else 2

            df = df.resample(f"{timeframe}min").agg({
                "open": "first",
                "high": "max",
                "low": "min",
                "close": "last",
                "volume": "sum",
                "count": ("close", "count")
            }) if False else self._resample(
                df, timeframe, source_count
            )

        # Exclude candles that have not closed yet.
        now = pd.Timestamp.now(tz="UTC")

        df = df[
            df.index + pd.Timedelta(minutes=timeframe) <= now
        ]

        return df.tail(limit)

    def _resample(self, df, timeframe, source_count):
        grouped = df.resample(f"{timeframe}min")

        result = grouped.agg({
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "volume": "sum"
        })

        counts = grouped["close"].count()

        return result[counts == source_count].dropna()

    def get_all_timeframes(self):
        return {
            timeframe: self.get_candles(timeframe)
            for timeframe in [1, 3, 5, 15, 30]
        }


if __name__ == "__main__":

    market = MarketData()

    print("=" * 50)
    print("ETH KALSHI BOT - MARKET DATA TEST")
    print("=" * 50)

    try:
        price = market.get_current_price()

        print(f"Current ETH Price: ${price:,.2f}")
        print(f"UTC Time: {datetime.now(timezone.utc)}")

        for timeframe in [1, 3, 5, 15, 30]:

            candles = market.get_candles(timeframe)

            print(f"\n{timeframe}-MINUTE CANDLES")
            print(f"Records received: {len(candles)}")
            print(candles.tail(3).to_string())

        print("\nMarket data test successful.")

    except Exception as error:
        print(f"\nMarket data error: {error}")
