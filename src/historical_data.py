import time
from pathlib import Path

import pandas as pd
import requests


class HistoricalData:

    BASE_URL = "https://api.exchange.coinbase.com"

    def __init__(self, symbol="ETH-USD"):

        self.symbol = symbol
        self.session = requests.Session()

        self.session.headers.update({
            "Accept": "application/json",
            "User-Agent": "ETH-Kalshi-Bot/1.0"
        })

        self.data_dir = Path("data")
        self.data_dir.mkdir(exist_ok=True)

    def download(self, days=30):

        end = pd.Timestamp.now(tz="UTC").floor("min")
        start = end - pd.Timedelta(days=days)

        cursor = start
        frames = []

        total_batches = (days * 1440 + 299) // 300
        batch = 0

        while cursor < end:

            batch_end = min(
                cursor + pd.Timedelta(minutes=300),
                end
            )

            params = {
                "start": cursor.isoformat(),
                "end": batch_end.isoformat(),
                "granularity": 60
            }

            url = (
                f"{self.BASE_URL}/products/"
                f"{self.symbol}/candles"
            )

            for attempt in range(5):

                try:

                    response = self.session.get(
                        url,
                        params=params,
                        timeout=20
                    )

                    response.raise_for_status()
                    data = response.json()
                    break

                except requests.RequestException:

                    if attempt == 4:
                        raise

                    time.sleep(2 ** attempt)

            if data:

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

                frames.append(df)

            batch += 1

            print(
                f"Batch {batch}/{total_batches} "
                f"| Records: {len(data)}"
            )

            cursor = batch_end

            time.sleep(0.35)

        if not frames:
            raise RuntimeError("No historical data received.")

        df = pd.concat(frames, ignore_index=True)

        df["timestamp"] = pd.to_datetime(
            df["timestamp"],
            unit="s",
            utc=True
        )

        df = (
            df.drop_duplicates("timestamp")
            .sort_values("timestamp")
            .set_index("timestamp")
            .astype(float)
        )

        df = df[
            (df.index >= start) &
            (df.index < end)
        ]

        return df

    def resample(self, df, timeframe):

        grouped = df.resample(f"{timeframe}min")

        result = grouped.agg({
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "volume": "sum"
        })

        counts = grouped["close"].count()

        return result[
            counts == timeframe
        ].dropna()

    def save_all(self, days=30):

        df = self.download(days)

        expected = days * 1440

        print("\nDATA QUALITY REPORT")
        print("-" * 45)
        print(f"Expected candles: {expected:,}")
        print(f"Received candles: {len(df):,}")
        print(f"Missing candles: {expected - len(df):,}")
        print(f"Coverage: {len(df) / expected:.2%}")

        for timeframe in [1, 3, 5, 15, 30]:

            if timeframe == 1:
                result = df
            else:
                result = self.resample(
                    df, timeframe
                )

            filename = (
                self.data_dir /
                f"ETH_{timeframe}m.csv"
            )

            result.to_csv(filename)

            print(
                f"Saved {filename} "
                f"| {len(result):,} candles"
            )

        print("\nHistorical data collection complete.")


if __name__ == "__main__":

    collector = HistoricalData()

    print("=" * 55)
    print("ETH KALSHI BOT - HISTORICAL DATA COLLECTION")
    print("=" * 55)

    collector.save_all(days=180)
