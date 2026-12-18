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

    COLUMNS = [
        "open",
        "high",
        "low",
        "close",
        "volume"
    ]

    def __init__(self):

        self.collector = HistoricalData()

        self.directory = Path("data/live/candles")

        self.directory.mkdir(
            parents=True,
            exist_ok=True
        )

        self.cache_path = (
            self.directory / "ETH_1m_buffer.pkl"
        )

        self.historical_path = Path(
            "data/ETH_1m.csv"
        )

        self.buffer = None
        self.timeframes = {}
        self.last_refresh = None
        self.flat_retry_after = None

    @staticmethod
    def utc_now():

        return pd.Timestamp.now(tz="UTC")

    def completed_boundary(self):

        return (
            self.utc_now()
            - pd.Timedelta(
                seconds=self.PUBLICATION_DELAY_SECONDS
            )
        ).floor("min")

    def normalize(self, df):

        df = df.copy()

        if "timestamp" in df.columns:

            df["timestamp"] = pd.to_datetime(
                df["timestamp"],
                utc=True
            )

            df = df.set_index("timestamp")

        else:

            df.index = pd.to_datetime(
                df.index,
                utc=True
            )

        df.index.name = "timestamp"

        df = df[self.COLUMNS].astype(float)

        df = df[
            ~df.index.duplicated(keep="last")
        ].sort_index()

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

        return df.loc[valid]

    def download_range(self, start, end):

        start = pd.Timestamp(start)
        end = pd.Timestamp(end)

        frames = []
        cursor = start

        url = (
            f"{self.collector.BASE_URL}/products/"
            f"{self.collector.symbol}/candles"
        )

        while cursor < end:

            batch_end = min(
                cursor + pd.Timedelta(
                    minutes=self.BATCH_SIZE
                ),
                end
            )

            params = {
                "start": cursor.isoformat(),
                "end": batch_end.isoformat(),
                "granularity": 60
            }

            for attempt in range(5):

                try:

                    response = self.collector.session.get(
                        url,
                        params=params,
                        timeout=20
                    )

                    response.raise_for_status()

                    data = response.json()

                    if not isinstance(data, list):
                        raise RuntimeError(
                            "Unexpected candle response."
                        )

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

                df["timestamp"] = pd.to_datetime(
                    df["timestamp"],
                    unit="s",
                    utc=True
                )

                df = self.normalize(df)

                df = df[
                    (df.index >= cursor)
                    & (df.index < batch_end)
                ]

                frames.append(df)

            cursor = batch_end

            time.sleep(0.35)

        if not frames:

            return pd.DataFrame(
                columns=self.COLUMNS,
                index=pd.DatetimeIndex(
                    [],
                    tz="UTC",
                    name="timestamp"
                )
            )

        return self.normalize(
            pd.concat(frames)
        )

    def load_existing_history(self):

        end = self.completed_boundary()

        start = end - pd.Timedelta(
            days=self.BUFFER_DAYS
        )

        frames = []

        if self.historical_path.exists():

            print(
                "Loading existing historical ETH data..."
            )

            historical = pd.read_csv(
                self.historical_path
            )

            historical = self.normalize(
                historical
            )

            frames.append(historical)

        if self.cache_path.exists():

            print(
                "Loading saved live candle buffer..."
            )

            cached = pd.read_pickle(
                self.cache_path
            )

            cached = self.normalize(cached)

            frames.append(cached)

        if frames:

            self.buffer = self.normalize(
                pd.concat(frames)
            )

            self.buffer = self.buffer[
                (self.buffer.index >= start)
                & (self.buffer.index < end)
            ]

        else:

            self.buffer = self.download_range(
                start,
                end
            )

        print(
            f"Existing usable candles: "
            f"{len(self.buffer):,}"
        )

    def missing_ranges(self, start, end):

        expected = pd.date_range(
            start=start,
            end=end,
            freq="min",
            inclusive="left"
        )

        missing = expected.difference(
            self.buffer.index
        )

        if len(missing) == 0:
            return []

        ranges = []

        range_start = missing[0]
        previous = missing[0]

        for timestamp in missing[1:]:

            if timestamp - previous > pd.Timedelta(
                minutes=1
            ):

                ranges.append(
                    (
                        range_start,
                        previous + pd.Timedelta(minutes=1)
                    )
                )

                range_start = timestamp

            previous = timestamp

        ranges.append(
            (
                range_start,
                previous + pd.Timedelta(minutes=1)
            )
        )

        return ranges

    def repair_missing_candles(self, start, end):

        ranges = self.missing_ranges(
            start,
            end
        )

        if not ranges:
            return

        print(
            f"Repairing {len(ranges)} missing ranges..."
        )

        frames = [self.buffer]

        for range_start, range_end in ranges:

            downloaded = self.download_range(
                range_start,
                range_end
            )

            if not downloaded.empty:
                frames.append(downloaded)

        self.buffer = self.normalize(
            pd.concat(frames)
        )

    def rebuild_timeframes(self, end):

        self.timeframes = {}

        for timeframe in self.TIMEFRAMES:

            if timeframe == 1:

                result = self.buffer.copy()

            else:

                result = self.collector.resample(
                    self.buffer,
                    timeframe
                )

            result = result[
                result.index
                + pd.Timedelta(minutes=timeframe)
                <= end
            ]

            self.timeframes[timeframe] = result

    def quality_report(self, end):

        start = end - pd.Timedelta(
            days=self.BUFFER_DAYS
        )

        expected = int(
            (end - start).total_seconds() / 60
        )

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
            "live_trading_enabled": False
        }

        for timeframe, df in self.timeframes.items():

            expected_close = end.floor(
                f"{timeframe}min"
            )

            if df.empty:

                report["timeframes"][str(timeframe)] = {
                    "candles": 0,
                    "ready": False
                }

                report["ready"] = False
                continue

            latest_close = (
                df.index[-1]
                + pd.Timedelta(minutes=timeframe)
            )

            age = (
                self.utc_now() - latest_close
            ).total_seconds()

            # Check the most recent 250 candles for gaps.

            recent = df.tail(
                self.MINIMUM_CANDLES
            )

            expected_recent = pd.date_range(
                end=(
                    expected_close
                    - pd.Timedelta(minutes=timeframe)
                ),
                periods=self.MINIMUM_CANDLES,
                freq=f"{timeframe}min"
            )

            continuous = recent.index.equals(
                expected_recent
            )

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
                "latest_price": float(
                    df["close"].iloc[-1]
                ),
                "ema_200_supported": len(df) >= 200,
                "ready": ready
            }

            if not ready:
                report["ready"] = False

        # Fail closed if any minute is missing
        # from the intended warm-up window.

        if missing != 0:
            report["ready"] = False

        if self.completed_boundary() != end:
            report["ready"] = False

        return report

    def save(self, report):

        temporary = (
            self.directory / "ETH_1m_buffer.tmp"
        )

        self.buffer.to_pickle(temporary)

        temporary.replace(self.cache_path)

        for timeframe, df in self.timeframes.items():

            destination = (
                self.directory
                / f"ETH_{timeframe}m.csv"
            )

            temporary = destination.with_suffix(
                ".tmp"
            )

            df.to_csv(temporary)

            temporary.replace(destination)

        destination = (
            self.directory / "buffer_status.json"
        )

        temporary = destination.with_suffix(".tmp")

        with open(
            temporary,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                report,
                file,
                indent=2,
                allow_nan=False
            )

        temporary.replace(destination)

    def invalidate_status(self, error):

        destination = (
            self.directory / "buffer_status.json"
        )

        temporary = destination.with_suffix(".tmp")

        payload = {
            "timestamp": self.utc_now().isoformat(),
            "ready": False,
            "error": str(error),
            "live_trading_enabled": False
        }

        with open(
            temporary,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                payload,
                file,
                indent=2
            )

        temporary.replace(destination)

    def recheck_flat(self, end):
        # Only revise the live cache. Never backfill past forecasts or trades.
        start = end - pd.Timedelta(minutes=20)
        recent = self.buffer.loc[(self.buffer.index >= start) & (self.buffer.index < end)]
        flat = recent.index[recent.high.eq(recent.low)]
        if not len(flat):
            return
        try:
            r = self.collector.session.get(
                f"{self.collector.BASE_URL}/products/{self.collector.symbol}/candles",
                params={"start": int(start.timestamp()), "end": int(end.timestamp()), "granularity": 60},
                headers={"Cache-Control": "no-cache"}, timeout=4,
            )
            r.raise_for_status()
            df = pd.DataFrame(r.json(), columns=["timestamp","low","high","open","close","volume"])
            if df.timestamp.duplicated().any():
                return
            df["timestamp"] = pd.to_datetime(df.timestamp, unit="s", utc=True)
            fresh = self.normalize(df)
            for t in flat.intersection(fresh.index):
                row = fresh.loc[t]
                if row.high <= row.low or row.volume <= 0:
                    continue
                record = dict(observed=self.utc_now().isoformat(), candle=t.isoformat(),
                              old=recent.loc[t].to_dict(), new=row.to_dict())
                with (self.directory / "revisions.jsonl").open("a", encoding="utf-8") as log:
                    log.write(json.dumps(record) + "\n")
                self.buffer.loc[t] = row
        except (requests.RequestException, ValueError, TypeError, OverflowError, OSError) as exc:
            print("Flat candle recheck unavailable", type(exc).__name__)

    def retry_due(self, boundary):
        return (
            self.last_refresh == boundary
            and self.flat_retry_after is not None
            and self.flat_retry_after <= self.utc_now()
            and self.completed_boundary() == boundary
        )

    def schedule_flat_retry(self, end):
        # Revisit a provisional flat bar during this minute, without
        # using a partly formed candle or weakening the V4 input rules.
        recent = self.buffer.loc[
            (self.buffer.index >= end - pd.Timedelta(minutes=20))
            & (self.buffer.index < end)
        ]
        self.flat_retry_after = None
        if recent.high.eq(recent.low).any():
            now = self.utc_now()
            self.flat_retry_after = next(
                (t for t in (end + pd.Timedelta(seconds=s) for s in (30, 50)) if t > now),
                None,
            )

    def refresh(self):

        end = self.completed_boundary()

        start = end - pd.Timedelta(
            days=self.BUFFER_DAYS
        )

        self.invalidate_status(
            "Refreshing candle buffer."
        )

        if self.buffer is None:

            self.load_existing_history()

        self.repair_missing_candles(
            start,
            end
        )

        self.buffer = self.buffer[
            (self.buffer.index >= start)
            & (self.buffer.index < end)
        ]

        self.recheck_flat(end)
        self.schedule_flat_retry(end)
        self.rebuild_timeframes(end)

        report = self.quality_report(end)

        self.save(report)

        self.last_refresh = end

        return report

    def get_candles(self, timeframe):

        if timeframe not in self.TIMEFRAMES:

            raise ValueError(
                "Unsupported timeframe."
            )

        if timeframe not in self.timeframes:

            raise RuntimeError(
                "Candle buffer not initialized."
            )

        return self.timeframes[
            timeframe
        ].copy()

    def display_report(self, report):

        print("\n" + "=" * 65)
        print("LIVE CANDLE BUFFER STATUS")
        print("=" * 65)

        print(
            f"UTC: {report['timestamp']}"
        )

        print(
            f"Expected candles: "
            f"{report['expected_1m_candles']:,}"
        )

        print(
            f"Received candles: "
            f"{report['received_1m_candles']:,}"
        )

        print(
            f"Missing candles: "
            f"{report['missing_1m_candles']:,}"
        )

        print(
            f"Coverage: {report['coverage']:.2%}"
        )

        print("-" * 65)

        for timeframe, details in (
            report["timeframes"].items()
        ):

            print(
                f"{timeframe:>2}m | "
                f"Candles: {details['candles']:>6,} | "
                f"EMA 200: "
                f"{details.get('ema_200_supported', False)} | "
                f"Ready: {details['ready']}"
            )

            if "latest_close" in details:

                print(
                    f"    Latest close: "
                    f"{details['latest_close']}"
                )

                print(
                    f"    ETH: "
                    f"${details['latest_price']:,.2f}"
                )

        print("-" * 65)

        print(
            f"Feature engine ready: {report['ready']}"
        )

        print("Live trading enabled: False")

    def run(self):

        print("=" * 65)
        print("ETH KALSHI BOT - LIVE CANDLE BUFFER")
        print("=" * 65)

        print(f"Buffer days: {self.BUFFER_DAYS}")

        print(
            f"Timeframes: {self.TIMEFRAMES}"
        )

        print(
            "Mode: PAPER / READ ONLY"
        )

        print("Press Ctrl+C to stop.")

        try:

            while True:

                try:

                    boundary = (
                        self.completed_boundary()
                    )

                    if (
                        self.last_refresh is None
                        or boundary != self.last_refresh
                    ):

                        report = self.refresh()

                        self.display_report(report)

                except Exception as error:

                    self.invalidate_status(error)

                    print(
                        f"CANDLE BUFFER ERROR: {error}"
                    )

                time.sleep(
                    self.REFRESH_SECONDS
                )

        except KeyboardInterrupt:

            print("\nStopping candle buffer.")

        finally:

            self.invalidate_status(
                "Candle buffer stopped."
            )

            print("Candle buffer stopped.")
            print("Live trading enabled: False")


if __name__ == "__main__":

    buffer = LiveCandleBuffer()

    buffer.run()
