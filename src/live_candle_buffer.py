import time
import json

from pathlib import Path

import numpy as np
import pandas as pd
import requests

from src.historical_data import HistoricalData


class LiveCandleBuffer:
    TIMEFRAMES = [1, 3, 5, 15, 30]

    BUFFER_DAYS = 30
    BATCH_SIZE = 300
    MINIMUM_CANDLES = 250
    PUBLICATION_DELAY_SECONDS = 10
    REFRESH_SECONDS = 5

    COLUMNS = ["open", "high", "low", "close", "volume"]

    def __init__(self):

        self.collector = HistoricalData()

        self.directory = Path("data/live/candles")

        self.directory.mkdir(parents=True, exist_ok=True)

        self.cache_path = self.directory / "ETH_1m_buffer.pkl"

        self.historical_path = Path("data/ETH_1m.csv")

        self.buffer = None
        self.timeframes = {}
        self.last_refresh = None

    @staticmethod
    def utc_now():

        return pd.Timestamp.now(tz="UTC")

    def completed_boundary(self):

        return (
            self.utc_now() - pd.Timedelta(seconds=self.PUBLICATION_DELAY_SECONDS)
        ).floor("min")

    def normalize(self, df):

        df = df.copy()

        if "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

            df = df.set_index("timestamp")

        else:
            df.index = pd.to_datetime(df.index, utc=True)

        df.index.name = "timestamp"

        df = df[self.COLUMNS].astype(float)

        df = df[~df.index.duplicated(keep="last")].sort_index()

        finite = np.isfinite(df).all(axis=1)

        valid = (
            finite
            & (df["open"] > 0)
            & (df["close"] > 0)
            & (df["low"] > 0)
            & (df["high"] >= df["low"])
            & (df["high"] >= df["open"])
            & (df["high"] >= df["close"])
            & (df["low"] <= df["open"])
            & (df["low"] <= df["close"])
            & (df["volume"] >= 0)
            & (df.index == df.index.floor("min"))
        )

        suspicious = (
            (df["volume"] == 0)
            & (df["open"] == df["high"])
            & (df["high"] == df["low"])
            & (df["low"] == df["close"])
        )

        return df.loc[valid & ~suspicious]

    def download_coinbase_range(self, start, end):

        start = pd.Timestamp(start)
        end = pd.Timestamp(end)

        frames = []
        cursor = start

        url = f"{self.collector.BASE_URL}/products/{self.collector.symbol}/candles"

        while cursor < end:
            batch_end = min(cursor + pd.Timedelta(minutes=self.BATCH_SIZE), end)

            params = {
                "start": cursor.isoformat(),
                "end": batch_end.isoformat(),
                "granularity": 60,
            }

            for attempt in range(5):
                try:
                    response = self.collector.session.get(
                        url, params=params, timeout=20
                    )

                    response.raise_for_status()

                    data = response.json()

                    if not isinstance(data, list):
                        raise RuntimeError("Unexpected candle response.")

                    break

                except requests.RequestException:
                    if attempt == 4:
                        raise

                    time.sleep(2**attempt)

            if data:
                df = pd.DataFrame(
                    data,
                    columns=["timestamp", "low", "high", "open", "close", "volume"],
                )

                df["timestamp"] = pd.to_datetime(df["timestamp"], unit="s", utc=True)

                df = self.normalize(df)

                df = df[(df.index >= cursor) & (df.index < batch_end)]

                frames.append(df)

            cursor = batch_end

            time.sleep(0.35)

        if not frames:
            return pd.DataFrame(
                columns=self.COLUMNS,
                index=pd.DatetimeIndex([], tz="UTC", name="timestamp"),
            )

        return self.normalize(pd.concat(frames))


    def source_path(self):
        return self.directory / "fallback_sources.json"

    def load_sources(self):
        path = self.source_path()

        if not path.exists():
            return {}

        return json.loads(
            path.read_text(encoding="utf-8")
        )

    def save_sources(self, sources):
        path = self.source_path()
        temporary = path.with_suffix(".tmp")

        temporary.write_text(
            json.dumps(sources, indent=2),
            encoding="utf-8",
        )

        temporary.replace(path)

    def download_kraken_range(self, start, end):

        start = pd.Timestamp(start)
        end = pd.Timestamp(end)

        response = requests.get(
            "https://api.kraken.com/0/public/OHLC",
            params={
                "pair": "ETHUSD",
                "interval": 1,
                "since": int(start.timestamp()),
            },
            timeout=20,
        )

        response.raise_for_status()
        data = response.json()

        if data.get("error"):
            raise RuntimeError(str(data["error"]))

        result = data["result"]
        pair = next(k for k in result if k != "last")

        df = pd.DataFrame(
            result[pair],
            columns=[
                "timestamp", "open", "high", "low",
                "close", "vwap", "volume", "count",
            ],
        )

        df["timestamp"] = pd.to_datetime(
            pd.to_numeric(df["timestamp"]),
            unit="s",
            utc=True,
        )

        df = self.normalize(df)

        df = df[
            (df.index >= start)
            & (df.index < end)
            & (df.index < self.completed_boundary())
            & (df["volume"] > 0)
        ]

        return df

    def download_range(self, start, end):

        start = pd.Timestamp(start)
        end = pd.Timestamp(end)

        primary = self.download_coinbase_range(
            start, end
        )

        expected = pd.date_range(
            start, end,
            freq="min",
            inclusive="left",
        )

        missing = expected.difference(primary.index)

        if missing.empty:
            return primary

        print(
            f"Coinbase missing {len(missing)} candles. "
            "Checking Kraken fallback..."
        )

        try:
            fallback = self.download_kraken_range(
                missing[0],
                missing[-1] + pd.Timedelta(minutes=1),
            )

        except Exception as error:
            print(f"Kraken recovery failed: {error}")
            return primary

        fallback = fallback[
            fallback.index.isin(missing)
        ]

        if fallback.empty:
            return primary

        sources = self.load_sources()

        for timestamp in fallback.index:
            sources[timestamp.isoformat()] = "kraken"

        self.save_sources(sources)

        print(
            f"Kraken recovered {len(fallback)} candles."
        )

        return self.normalize(
            pd.concat([fallback, primary])
        )

    def retry_primary_recovery(self, start, end):

        sources = self.load_sources()

        sources = {
            key: value
            for key, value in sources.items()
            if start <= pd.Timestamp(key) < end
        }

        if not sources:
            self.save_sources(sources)
            return

        now = self.utc_now()

        last = getattr(
            self, "_last_primary_retry", None
        )

        if last is not None:
            if (now - last).total_seconds() < 900:
                return

        self._last_primary_retry = now

        timestamps = sorted(
            pd.Timestamp(key) for key in sources
        )

        try:
            recovered = self.download_coinbase_range(
                timestamps[0],
                min(
                    timestamps[0] + pd.Timedelta(minutes=300),
                    timestamps[-1] + pd.Timedelta(minutes=1),
                ),
            )

            recovered = recovered[
                recovered.index.isin(timestamps)
            ]

            if not recovered.empty:
                self.buffer = self.normalize(
                    pd.concat([self.buffer, recovered])
                )

                # Persist replacement data before removing
                # fallback provenance.
                temporary = self.cache_path.with_suffix(".tmp")
                self.buffer.to_pickle(temporary)
                temporary.replace(self.cache_path)

                for timestamp in recovered.index:
                    sources.pop(timestamp.isoformat(), None)

                print(
                    f"Coinbase restored {len(recovered)} "
                    "fallback candles."
                )

            self.save_sources(sources)

        except Exception as error:
            print(f"Primary recovery deferred: {error}")

    def load_existing_history(self):

        end = self.completed_boundary()

        start = end - pd.Timedelta(days=self.BUFFER_DAYS)

        frames = []

        if self.historical_path.exists():
            print("Loading existing historical ETH data...")

            historical = pd.read_csv(self.historical_path)

            historical = self.normalize(historical)

            frames.append(historical)

        if self.cache_path.exists():
            print("Loading saved live candle buffer...")

            cached = pd.read_pickle(self.cache_path)

            cached = self.normalize(cached)

            frames.append(cached)

        if frames:
            self.buffer = self.normalize(pd.concat(frames))

            self.buffer = self.buffer[
                (self.buffer.index >= start) & (self.buffer.index < end)
            ]

        else:
            raise FileNotFoundError(
                "ETH_WARMUP_SEED_MISSING: restore data/ETH_1m.csv or data/live/candles/ETH_1m_buffer.pkl"
            )

        print(f"Existing usable candles: {len(self.buffer):,}")

    def missing_ranges(self, start, end):

        expected = pd.date_range(start=start, end=end, freq="min", inclusive="left")

        missing = expected.difference(self.buffer.index)

        if len(missing) == 0:
            return []

        ranges = []

        range_start = missing[0]
        previous = missing[0]

        for timestamp in missing[1:]:
            if timestamp - previous > pd.Timedelta(minutes=1):
                ranges.append((range_start, previous + pd.Timedelta(minutes=1)))

                range_start = timestamp

            previous = timestamp

        ranges.append((range_start, previous + pd.Timedelta(minutes=1)))

        return ranges

    def repair_missing_candles(self, start, end):

        before = len(self.buffer)
        self.buffer = self.normalize(self.buffer)
        removed = before - len(self.buffer)

        if removed:
            print(f"Removed {removed} suspicious candles.")

        ranges = self.missing_ranges(start, end)

        if not ranges:
            return

        print(f"Repairing {len(ranges)} missing ranges...")

        # Repair one bounded window each cycle, prioritizing the oldest gap.
        range_start, range_end = ranges[0]
        batch_end = min(range_end, range_start + pd.Timedelta(minutes=self.BATCH_SIZE))
        downloaded = self.download_range(range_start, batch_end)
        if not downloaded.empty:
            self.buffer = self.normalize(pd.concat([self.buffer, downloaded]))
            temporary = self.cache_path.with_suffix(".tmp")
            self.buffer.to_pickle(temporary)
            temporary.replace(self.cache_path)

    def rebuild_timeframes(self, end):

        self.timeframes = {}

        for timeframe in self.TIMEFRAMES:
            if timeframe == 1:
                result = self.buffer.copy()

            else:
                result = self.collector.resample(self.buffer, timeframe)

            result = result[result.index + pd.Timedelta(minutes=timeframe) <= end]

            self.timeframes[timeframe] = result

    def quality_report(self, end):

        start = end - pd.Timedelta(days=self.BUFFER_DAYS)

        expected = int((end - start).total_seconds() / 60)

        missing = expected - len(self.buffer)

        report = {
            "timestamp": self.utc_now().isoformat(),
            "completed_boundary": end.isoformat(),
            "expected_1m_candles": expected,
            "received_1m_candles": len(self.buffer),
            "missing_1m_candles": missing,
            "coverage": len(self.buffer) / expected,
            "timeframes": {},
            "ready": True,
            "live_trading_enabled": False,
        }

        for timeframe, df in self.timeframes.items():
            expected_close = end.floor(f"{timeframe}min")

            if df.empty:
                report["timeframes"][str(timeframe)] = {"candles": 0, "ready": False}

                report["ready"] = False
                continue

            latest_close = df.index[-1] + pd.Timedelta(minutes=timeframe)

            age = (self.utc_now() - latest_close).total_seconds()

            # Check the most recent 250 candles for gaps.

            recent = df.tail(self.MINIMUM_CANDLES)

            expected_recent = pd.date_range(
                end=(expected_close - pd.Timedelta(minutes=timeframe)),
                periods=self.MINIMUM_CANDLES,
                freq=f"{timeframe}min",
            )

            continuous = recent.index.equals(expected_recent)

            ready = (
                len(df) >= self.MINIMUM_CANDLES
                and latest_close == expected_close
                and continuous
            )

            report["timeframes"][str(timeframe)] = {
                "candles": len(df),
                "latest_open": df.index[-1].isoformat(),
                "latest_close": latest_close.isoformat(),
                "expected_close": expected_close.isoformat(),
                "age_seconds": age,
                "recent_history_continuous": continuous,
                "latest_price": float(df["close"].iloc[-1]),
                "ema_200_supported": len(df) >= 200,
                "ready": ready,
            }

            if not ready:
                report["ready"] = False

        # Fail closed if any minute is missing
        # from the intended warm-up window.

        if missing != 0:
            report["ready"] = False

        if self.completed_boundary() != end:
            report["ready"] = False

        sources = self.load_sources()

        fallback_count = sum(
            start <= pd.Timestamp(key) < end
            for key in sources
        )

        report["fallback_candles"] = fallback_count
        report["mixed_source_data"] = fallback_count > 0
        report["primary_provider"] = "coinbase"
        report["fallback_provider"] = "kraken"
        report["production_data_approved"] = False

        return report

    def save(self, report):

        temporary = self.directory / "ETH_1m_buffer.tmp"

        self.buffer.to_pickle(temporary)

        temporary.replace(self.cache_path)

        for timeframe, df in self.timeframes.items():
            destination = self.directory / f"ETH_{timeframe}m.csv"

            temporary = destination.with_suffix(".tmp")

            df.to_csv(temporary)

            temporary.replace(destination)

        destination = self.directory / "buffer_status.json"

        temporary = destination.with_suffix(".tmp")

        with open(temporary, "w", encoding="utf-8") as file:
            json.dump(report, file, indent=2, allow_nan=False)

        temporary.replace(destination)

    def invalidate_status(self, error):

        destination = self.directory / "buffer_status.json"

        temporary = destination.with_suffix(".tmp")

        payload = {
            "timestamp": self.utc_now().isoformat(),
            "ready": False,
            "error": str(error),
            "live_trading_enabled": False,
        }

        with open(temporary, "w", encoding="utf-8") as file:
            json.dump(payload, file, indent=2)

        temporary.replace(destination)

    def refresh(self):

        end = self.completed_boundary()

        start = end - pd.Timedelta(days=self.BUFFER_DAYS)

        self.invalidate_status("Refreshing candle buffer.")

        if self.buffer is None:
            self.load_existing_history()

        self.repair_missing_candles(start, end)
        # Historical provider recovery deferred to maintenance.

        self.buffer = self.buffer[
            (self.buffer.index >= start) & (self.buffer.index < end)
        ]

        remaining = self.missing_ranges(start, end)

        if remaining:
            report = {
                "timestamp": self.utc_now().isoformat(), "completed_boundary": end.isoformat(),
                "ready": False, "status": "CANDLE_RECOVERY_INCOMPLETE",
                "remaining_ranges": len(remaining),
                "missing_1m_candles": sum(int((b - a).total_seconds() / 60) for a, b in remaining),
            }
            temporary = self.directory / "buffer_status.tmp"
            temporary.write_text(json.dumps(report), encoding="utf-8")
            temporary.replace(self.directory / "buffer_status.json")
            return report

        self.rebuild_timeframes(end)

        report = self.quality_report(end)

        self.save(report)

        self.last_refresh = end

        return report

    def get_candles(self, timeframe):

        if timeframe not in self.TIMEFRAMES:
            raise ValueError("Unsupported timeframe.")

        if timeframe not in self.timeframes:
            raise RuntimeError("Candle buffer not initialized.")

        return self.timeframes[timeframe].copy()

    def display_report(self, report):

        print("\n" + "=" * 65)
        print("LIVE CANDLE BUFFER STATUS")
        print("=" * 65)

        print(f"UTC: {report['timestamp']}")

        print(f"Expected candles: {report['expected_1m_candles']:,}")

        print(f"Received candles: {report['received_1m_candles']:,}")

        print(f"Missing candles: {report['missing_1m_candles']:,}")

        print(f"Coverage: {report['coverage']:.2%}")

        print("-" * 65)

        for timeframe, details in report["timeframes"].items():
            print(
                f"{timeframe:>2}m | "
                f"Candles: {details['candles']:>6,} | "
                f"EMA 200: "
                f"{details.get('ema_200_supported', False)} | "
                f"Ready: {details['ready']}"
            )

            if "latest_close" in details:
                print(f"    Latest close: {details['latest_close']}")

                print(f"    ETH: ${details['latest_price']:,.2f}")

        print("-" * 65)

        print(f"Feature engine ready: {report['ready']}")

        print("Live trading enabled: False")

    def run(self):

        print("=" * 65)
        print("ETH KALSHI BOT - LIVE CANDLE BUFFER")
        print("=" * 65)

        print(f"Buffer days: {self.BUFFER_DAYS}")

        print(f"Timeframes: {self.TIMEFRAMES}")

        print("Mode: PAPER / READ ONLY")

        print("Press Ctrl+C to stop.")

        try:
            while True:
                try:
                    boundary = self.completed_boundary()

                    if self.last_refresh is None or boundary != self.last_refresh:
                        report = self.refresh()

                        self.display_report(report)

                except Exception as error:
                    self.invalidate_status(error)

                    print(f"CANDLE BUFFER ERROR: {error}")

                time.sleep(self.REFRESH_SECONDS)

        except KeyboardInterrupt:
            print("\nStopping candle buffer.")

        finally:
            self.invalidate_status("Candle buffer stopped.")

            print("Candle buffer stopped.")
            print("Live trading enabled: False")


if __name__ == "__main__":
    buffer = LiveCandleBuffer()

    buffer.run()
