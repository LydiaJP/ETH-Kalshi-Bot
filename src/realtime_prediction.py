
import argparse
from src.reliable_io import (
    read_json as safe_read_json,
    atomic_json,
    retry_io,
    worker_lock,
)
import json
import math
import time
from pathlib import Path
from datetime import datetime, timezone
from uuid import uuid4

import numpy as np
import pandas as pd

from src.market_data import MarketData
from src.kalshi_client import KalshiClient
from src.stream_execution import read_book


class RealtimePrediction:

    ROOT = Path("data/live/realtime")
    LIVE = Path("data/live")

    INTERVAL = 5
    MAX_ETH_REQUEST_SECONDS = 3
    MAX_BASELINE_AGE = 90

    def __init__(self):
        self.ROOT.mkdir(parents=True, exist_ok=True)
        self.market = MarketData()
        self.kalshi = KalshiClient()
        self.cached_market = None

    @staticmethod
    def now():
        return datetime.now(timezone.utc)

    @staticmethod
    def timestamp(value):
        result = datetime.fromisoformat(
            str(value).replace("Z", "+00:00")
        )

        if result.tzinfo is None:
            raise ValueError("Timezone required")

        return result

    @staticmethod
    def read_json(path):
        return safe_read_json(path)

    @staticmethod
    def probability(value):
        value = float(value)

        if not math.isfinite(value):
            raise ValueError("Invalid probability")

        if not 0 <= value <= 1:
            raise ValueError("Probability outside range")

        return value

    @staticmethod
    def normal_cdf(value):
        return 0.5 * (
            1 + math.erf(value / math.sqrt(2))
        )

    def publish(self, record):

        record.update(
            timestamp=self.now().isoformat(),
            mode="research_only",
            live_trading_enabled=False,
            order_placed=False,
        )

        target = self.ROOT / "latest_prediction.json"

        atomic_json(target, record)

        if record.get("status") == "READY":

            with (
                self.ROOT / "prediction_history.jsonl"
            ).open("a", encoding="utf-8") as file:

                file.write(
                    json.dumps(
                        record,
                        allow_nan=False,
                    ) + "\n"
                )

        return record

    def volatility(self, now):

        path = (
            self.LIVE
            / "candles"
            / "ETH_1m.csv"
        )

        df = retry_io(lambda: pd.read_csv(path))

        df["timestamp"] = pd.to_datetime(
            df["timestamp"],
            utc=True,
        )

        df = (
            df.sort_values("timestamp")
            .drop_duplicates("timestamp")
        )

        df = df[
            df["timestamp"]
            + pd.Timedelta(minutes=1)
            <= pd.Timestamp(now)
        ].tail(121)

        if len(df) < 61:
            raise ValueError("Insufficient candle history")

        age = (
            pd.Timestamp(now)
            - df["timestamp"].iloc[-1]
            - pd.Timedelta(minutes=1)
        ).total_seconds()

        if not 0 <= age <= 120:
            raise ValueError("Stale volatility data")

        gaps = df["timestamp"].diff().dropna()

        if not (
            gaps == pd.Timedelta(minutes=1)
        ).all():
            raise ValueError("Missing volatility candles")

        close = df["close"].astype(float).to_numpy()

        if not np.isfinite(close).all():
            raise ValueError("Invalid candle prices")

        if (close <= 0).any():
            raise ValueError("Nonpositive candle price")

        returns = np.diff(np.log(close))

        short = float(
            np.std(returns[-15:], ddof=1)
        )

        medium = float(
            np.std(returns[-60:], ddof=1)
        )

        long = float(
            np.std(returns, ddof=1)
        )

        sigma = (
            0.50 * short
            + 0.30 * medium
            + 0.20 * long
        )

        if not math.isfinite(sigma) or sigma <= 0:
            raise ValueError("Invalid volatility")

        return {
            "sigma": sigma,
            "short": short,
            "medium": medium,
            "long": long,
            "candle_age_seconds": age,
        }

    def baseline(self):

        record = self.read_json(
            self.LIVE
            / "predictions"
            / "latest_prediction.json"
        )

        if (
            record.get("ready") is not True
            or record.get("prediction_parity_passed")
            is not True
            or record.get("mode") != "paper"
            or record.get("live_trading_enabled")
            is not False
        ):
            raise ValueError("Invalid baseline prediction")

        return record

    def active_contract(self):

        stream = self.read_json(
            self.LIVE / "stream" / "stream_status.json"
        )

        now = self.now()

        if stream.get("status") != "STREAMING":
            raise ValueError("Stream unavailable")

        if stream.get("connected") is not True:
            raise ValueError("Stream disconnected")

        if stream.get("live_trading_enabled") is not False:
            raise ValueError("Unsafe stream mode")

        heartbeat = (
            now - self.timestamp(stream["timestamp"])
        ).total_seconds()

        if not 0 <= heartbeat <= 3:
            raise ValueError("Stale stream heartbeat")

        ticker = stream["ticker"]

        start = self.timestamp(stream["contract_start"])
        end = self.timestamp(stream["contract_end"])

        if not ticker.startswith("KXETH15M-"):
            raise ValueError("Unexpected contract series")

        if not start <= now < end:
            raise ValueError("Inactive contract")

        if (end - start).total_seconds() != 900:
            raise ValueError("Invalid contract duration")

        if (
            self.cached_market is None
            or self.cached_market["ticker"] != ticker
        ):
            market = self.kalshi.get_market(ticker)

            if market.get("ticker") != ticker:
                raise ValueError("Market ticker mismatch")

            if self.timestamp(market["close_time"]) != end:
                raise ValueError("Market close mismatch")

            if self.timestamp(market["open_time"]) != start:
                raise ValueError("Market open mismatch")

            strike = float(market["floor_strike"])

            if not math.isfinite(strike) or strike <= 0:
                raise ValueError("Strike unavailable")

            self.cached_market = {
                "ticker": ticker,
                "strike": strike,
            }

        return ticker, end, self.cached_market["strike"]

    def optional_baseline(self, ticker, end):

        try:
            baseline = self.baseline()

            if baseline["ticker"] != ticker:
                return None

            if self.timestamp(baseline["contract_end"]) != end:
                return None

            generated = self.timestamp(baseline["timestamp"])
            decision = self.timestamp(baseline["decision_time"])
            now = self.now()

            if not decision <= generated <= now < end:
                return None

            if (now - generated).total_seconds() > 30:
                return None

            if (now - decision).total_seconds() > 60:
                return None

            self.probability(baseline["probability_combined"])
            self.probability(baseline["probability_market_correction"])

            return baseline

        except Exception:
            return None

    def refresh(self):

        ticker, end, strike = self.active_contract()

        now = self.now()

        volatility = self.volatility(now)

        started = time.monotonic()

        eth = float(
            self.market.get_current_price()
        )

        eth_received = self.now()

        request_seconds = time.monotonic() - started

        if request_seconds > self.MAX_ETH_REQUEST_SECONDS:
            raise ValueError("Slow ETH price request")

        if not math.isfinite(eth) or eth <= 0:
            raise ValueError("Invalid ETH price")

        book = read_book(
            ticker,
            end.isoformat(),
        )

        now = self.now()

        remaining = (end - now).total_seconds()

        # Exclude the final averaging window.
        if remaining <= 60:
            raise ValueError("Final settlement window")

        book_received = self.timestamp(
            book["received_at"]
        )

        source_skew = abs(
            (eth_received - book_received).total_seconds()
        )

        if source_skew > 3:
            raise ValueError("Source synchronization failed")

        if not 0 <= (now - eth_received).total_seconds() <= 3:
            raise ValueError("Stale ETH observation")

        if not 0 <= (now - book_received).total_seconds() <= 2:
            raise ValueError("Stale order book")

        horizon = remaining / 60

        sigma = volatility["sigma"]

        distance = math.log(eth / strike)

        uncertainty = sigma * math.sqrt(horizon)

        statistical = self.normal_cdf(
            distance / uncertainty
        )

        statistical = min(
            0.9999,
            max(0.0001, statistical),
        )

        market_probability = self.probability(
            (book["yes_bid"] + book["yes_ask"]) / 2
        )

        # Experimental research candidates.
        # These weights have not been calibrated.
        probabilities = {
            "live_market": market_probability,
            "live_statistical": statistical,
            "realtime_blend_25": (
                0.75 * market_probability
                + 0.25 * statistical
            ),
            "realtime_blend_50": (
                0.50 * market_probability
                + 0.50 * statistical
            ),
            "realtime_blend_75": (
                0.25 * market_probability
                + 0.75 * statistical
            ),
        }

        baseline = self.optional_baseline(ticker, end)

        baseline_age = None
        baseline_decision = None
        baseline_generated = None

        if baseline is not None:

            baseline_generated = baseline["timestamp"]
            baseline_decision = baseline["decision_time"]

            baseline_age = (
                self.now() - self.timestamp(baseline_generated)
            ).total_seconds()

            probabilities["baseline_combined"] = self.probability(
                baseline["probability_combined"]
            )

            probabilities["baseline_correction"] = self.probability(
                baseline["probability_market_correction"]
            )

        now = self.now()

        remaining = (end - now).total_seconds()

        if remaining <= 60:
            raise ValueError("Final settlement window")

        if not 0 <= (now - book_received).total_seconds() <= 2:
            raise ValueError("Order book expired during calculation")

        if not 0 <= (now - eth_received).total_seconds() <= 3:
            raise ValueError("ETH price expired during calculation")

        return {
            "status": "READY",
            "ticker": ticker,
            "contract_end": end.isoformat(),
            "decision_time": now.isoformat(),
            "baseline_available": baseline is not None,
            "baseline_decision_time": baseline_decision,
            "baseline_generated_at": baseline_generated,
            "baseline_age_seconds": baseline_age,
            "eth_received_at": eth_received.isoformat(),
            "book_received_at": book_received.isoformat(),
            "book_sequence": book["sequence"],
            "eth_price": eth,
            "strike_price": strike,
            "distance_from_strike": eth - strike,
            "seconds_remaining": remaining,
            "volatility": volatility,
            "eth_request_seconds": request_seconds,
            "source_skew_seconds": source_skew,
            "yes_bid": book["yes_bid"],
            "yes_ask": book["yes_ask"],
            "no_bid": book["no_bid"],
            "no_ask": book["no_ask"],
            "spread": book["spread"],
            "probabilities": probabilities,
            "yes_asks": [
                [str(p), str(q)]
                for p, q in book["yes_asks"]
            ],
            "no_asks": [
                [str(p), str(q)]
                for p, q in book["no_asks"]
            ],
            "calibrated": False,
            "execution_authorized": False,
        }

    def cycle(self):

        try:
            record = self.publish(
                self.refresh()
            )

            p = record["probabilities"]

            print(
                f"{record['ticker']} | "
                f"ETH ${record['eth_price']:.2f} | "
                f"Delta {record['distance_from_strike']:+.2f} | "
                f"Market {p['live_market']:.2%} | "
                f"Statistical {p['live_statistical']:.2%} | "
                f"Blend {p['realtime_blend_50']:.2%} | "
                f"V4 available: "
                f"{record['baseline_available']}"
            )

            return record

        except Exception as error:

            print("WAIT:", error)

            return self.publish({
                "status": "WAIT",
                "reason": str(error),
                "execution_authorized": False,
            })

    def run(self, seconds=0):

        print("=" * 65)
        print("REALTIME PREDICTION V5")
        print("Mode: RESEARCH ONLY")
        print("Refresh: 5 seconds")
        print("Real-money trading: DISABLED")
        print("=" * 65)

        started = time.monotonic()
        ready = 0
        blocked = 0

        try:

            while (
                seconds == 0
                or time.monotonic() - started < seconds
            ):

                cycle_started = time.monotonic()

                result = self.cycle()

                if result["status"] == "READY":
                    ready += 1
                else:
                    blocked += 1

                elapsed = time.monotonic() - cycle_started

                time.sleep(
                    max(0.1, self.INTERVAL - elapsed)
                )

        except KeyboardInterrupt:
            pass

        finally:

            self.publish({
                "status": "STOPPED",
                "execution_authorized": False,
            })

            self.market.session.close()
            self.kalshi.session.close()

            print("\n=== REALTIME SUMMARY ===")
            print("Successful observations:", ready)
            print("Blocked observations:", blocked)
            print("Real orders placed: 0")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--seconds",
        type=int,
        default=0,
    )

    args = parser.parse_args()

    with worker_lock(
        RealtimePrediction.ROOT / "prediction.lock"
    ):
        RealtimePrediction().run(args.seconds)
