import json
import math
import time
import logging

from datetime import datetime, timezone
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

from src.market_data import MarketData
from src.kalshi_client import KalshiClient


class LiveMarketData:

    REFRESH_SECONDS = 5
    MAX_SNAPSHOT_SECONDS = 10
    SERIES_TICKER = "KXETH15M"

    def __init__(self):

        self.coinbase = MarketData()
        self.kalshi = KalshiClient()

        self.directory = Path("data/live")
        self.directory.mkdir(
            parents=True,
            exist_ok=True
        )

        Path("logs").mkdir(exist_ok=True)

        self.logger = logging.getLogger(
            "live_market_data"
        )

        self.logger.setLevel(logging.INFO)

        if not self.logger.handlers:

            handler = logging.FileHandler(
                "logs/live_market_data.log"
            )

            handler.setFormatter(
                logging.Formatter(
                    "%(asctime)s | %(levelname)s | %(message)s"
                )
            )

            self.logger.addHandler(handler)

        self.executor = ThreadPoolExecutor(
            max_workers=2
        )

        self.active_ticker = None
        self.last_snapshot = None
        self.successful_snapshots = 0
        self.failed_snapshots = 0

    @staticmethod
    def utc_now():

        return datetime.now(timezone.utc)

    @staticmethod
    def parse_time(value):

        if not value:
            return None

        result = datetime.fromisoformat(
            str(value).replace("Z", "+00:00")
        )

        if result.tzinfo is None:
            raise ValueError("Missing timezone.")

        return result.astimezone(timezone.utc)

    @staticmethod
    def number(value):

        try:

            result = float(value)

            return (
                result
                if math.isfinite(result)
                else None
            )

        except (TypeError, ValueError):

            return None

    def get_eth_price(self):

        price = self.coinbase.get_current_price()

        if isinstance(price, dict):

            price = price.get(
                "price",
                price.get("current_price")
            )

        price = self.number(price)

        if price is None or price <= 0:

            raise RuntimeError(
                "Invalid Coinbase ETH price."
            )

        return {
            "price": price,
            "received_at": (
                self.utc_now().isoformat()
            )
        }

    def get_active_contract(self):

        response = self.kalshi.get(
            "/markets",
            params={
                "series_ticker": self.SERIES_TICKER,
                "status": "open",
                "limit": 100
            }
        )

        markets = response.get("markets", [])

        now = self.utc_now()

        active = []

        for market in markets:

            opened = self.parse_time(
                market.get("open_time")
            )

            closed = self.parse_time(
                market.get("close_time")
            )

            if opened is None or closed is None:
                continue

            if opened <= now < closed:
                active.append(market)

        if not active:

            raise RuntimeError(
                "No active ETH contract found."
            )

        active.sort(
            key=lambda market: self.parse_time(
                market["close_time"]
            )
        )

        ticker = active[0]["ticker"]

        response = self.kalshi.get(
            f"/markets/{ticker}"
        )

        market = response.get("market")

        if not market:

            raise RuntimeError(
                "Market details unavailable."
            )

        return {
            "market": market,
            "received_at": (
                self.utc_now().isoformat()
            )
        }

    def parse_contract(self, market):

        now = self.utc_now()

        opened = self.parse_time(
            market.get("open_time")
        )

        closed = self.parse_time(
            market.get("close_time")
        )

        if opened is None or closed is None:

            raise RuntimeError(
                "Missing contract timestamps."
            )

        if not opened <= now < closed:

            raise RuntimeError(
                "Contract expired or not yet open."
            )

        duration = (
            closed - opened
        ).total_seconds()

        if duration != 900:

            raise RuntimeError(
                "Unexpected contract duration."
            )

        strike = self.number(
            market.get("floor_strike")
        )

        if strike is None or strike <= 0:

            raise RuntimeError(
                "Strike price not yet available."
            )

        yes_bid = self.number(
            market.get("yes_bid_dollars")
        )

        yes_ask = self.number(
            market.get("yes_ask_dollars")
        )

        no_bid = self.number(
            market.get("no_bid_dollars")
        )

        no_ask = self.number(
            market.get("no_ask_dollars")
        )

        quotes = [
            yes_bid,
            yes_ask,
            no_bid,
            no_ask
        ]

        if any(q is None for q in quotes):

            raise RuntimeError(
                "Incomplete market quotes."
            )

        if not all(0 <= q <= 1 for q in quotes):

            raise RuntimeError(
                "Invalid market quote."
            )

        if yes_bid > yes_ask or no_bid > no_ask:

            raise RuntimeError(
                "Crossed market quotes."
            )

        midpoint = (
            yes_bid + yes_ask
        ) / 2

        remaining = (
            closed - now
        ).total_seconds()

        return {
            "ticker": market["ticker"],
            "title": market.get("title"),
            "status": market.get("status"),
            "strike_type": market.get("strike_type"),
            "strike_price": strike,
            "open_time": opened.isoformat(),
            "close_time": closed.isoformat(),
            "seconds_remaining": remaining,
            "minutes_remaining": remaining / 60,
            "yes_bid": yes_bid,
            "yes_ask": yes_ask,
            "no_bid": no_bid,
            "no_ask": no_ask,
            "market_probability": midpoint,
            "market_confidence": max(
                midpoint,
                1 - midpoint
            ),
            "spread": yes_ask - yes_bid,
            "last_price": self.number(
                market.get("last_price_dollars")
            ),
            "volume": self.number(
                market.get("volume_fp")
            ),
            "open_interest": self.number(
                market.get("open_interest_fp")
            )
        }

    def collect_snapshot(self):

        started = time.monotonic()

        eth_future = self.executor.submit(
            self.get_eth_price
        )

        kalshi_future = self.executor.submit(
            self.get_active_contract
        )

        eth = eth_future.result()
        kalshi = kalshi_future.result()

        contract = self.parse_contract(
            kalshi["market"]
        )

        elapsed = time.monotonic() - started

        eth_received = self.parse_time(
            eth["received_at"]
        )

        kalshi_received = self.parse_time(
            kalshi["received_at"]
        )

        source_skew = abs(
            (
                eth_received - kalshi_received
            ).total_seconds()
        )

        fresh = (
            elapsed <= self.MAX_SNAPSHOT_SECONDS
            and source_skew <= 5
        )

        price = eth["price"]
        strike = contract["strike_price"]

        distance = price - strike

        snapshot = {
            "timestamp": self.utc_now().isoformat(),
            "mode": "paper",
            "live_trading_enabled": False,
            "eth_price": price,
            "eth_received_at": eth["received_at"],
            "kalshi_received_at": kalshi["received_at"],
            **contract,
            "distance_from_strike": distance,
            "distance_pct": (
                distance / strike * 100
            ),
            "eth_above_strike": price >= strike,
            "request_duration_seconds": elapsed,
            "source_skew_seconds": source_skew,
            "fresh_snapshot": fresh,
            "new_contract": (
                contract["ticker"]
                != self.active_ticker
            )
        }

        self.active_ticker = contract["ticker"]
        self.last_snapshot = snapshot

        self.successful_snapshots += 1

        return snapshot

    def save_snapshot(self, snapshot):

        destination = (
            self.directory / "latest_snapshot.json"
        )

        temporary = (
            self.directory / "latest_snapshot.tmp"
        )

        with open(
            temporary, "w", encoding="utf-8"
        ) as file:

            json.dump(
                snapshot,
                file,
                indent=2,
                allow_nan=False
            )

        temporary.replace(destination)

        with open(
            self.directory / "market_snapshots.jsonl",
            "a",
            encoding="utf-8"
        ) as file:

            file.write(
                json.dumps(
                    snapshot,
                    allow_nan=False
                ) + "\n"
            )

    def save_error(self, error):

        # Invalidate the latest snapshot so another
        # component cannot mistake it for fresh data.

        destination = (
            self.directory / "latest_snapshot.json"
        )

        temporary = (
            self.directory / "latest_snapshot.tmp"
        )

        payload = {
            "timestamp": self.utc_now().isoformat(),
            "mode": "paper",
            "live_trading_enabled": False,
            "fresh_snapshot": False,
            "error": str(error)
        }

        with open(
            temporary, "w", encoding="utf-8"
        ) as file:

            json.dump(payload, file, indent=2)

        temporary.replace(destination)

    def display_snapshot(self, snapshot):

        if snapshot["new_contract"]:

            print("\n" + "=" * 65)
            print("NEW ETH CONTRACT DETECTED")
            print("=" * 65)

            print(
                f"Ticker: {snapshot['ticker']}"
            )

            print(
                f"Strike: "
                f"${snapshot['strike_price']:,.2f}"
            )

            print(
                f"Close: {snapshot['close_time']}"
            )

            print("-" * 65)

        timestamp = self.parse_time(
            snapshot["timestamp"]
        ).strftime("%H:%M:%S")

        remaining = max(
            0,
            int(snapshot["seconds_remaining"])
        )

        minutes, seconds = divmod(
            remaining, 60
        )

        freshness = (
            "OK"
            if snapshot["fresh_snapshot"]
            else "STALE"
        )

        print(
            f"{timestamp} UTC | "
            f"ETH ${snapshot['eth_price']:,.2f} | "
            f"Strike ${snapshot['strike_price']:,.2f} | "
            f"Delta {snapshot['distance_from_strike']:+.2f} | "
            f"Time {minutes:02d}:{seconds:02d}"
        )

        print(
            f"YES {snapshot['yes_bid']:.3f}/"
            f"{snapshot['yes_ask']:.3f} | "
            f"NO {snapshot['no_bid']:.3f}/"
            f"{snapshot['no_ask']:.3f} | "
            f"Market {snapshot['market_probability']:.1%} | "
            f"Spread {snapshot['spread']:.3f} | "
            f"{freshness}"
        )

    def run(self):

        print("=" * 65)
        print("ETH KALSHI BOT - LIVE MARKET DATA")
        print("=" * 65)

        print("Mode: PAPER / READ ONLY")
        print("Live trading enabled: False")
        print(f"Series: {self.SERIES_TICKER}")
        print(f"Refresh: {self.REFRESH_SECONDS} seconds")
        print("Press Ctrl+C to stop.")

        try:

            while True:

                started = time.monotonic()

                try:

                    snapshot = self.collect_snapshot()

                    self.save_snapshot(snapshot)

                    self.display_snapshot(snapshot)

                    self.logger.info(
                        "Snapshot | %s | ETH %.2f | "
                        "Market %.4f | Fresh %s",
                        snapshot["ticker"],
                        snapshot["eth_price"],
                        snapshot["market_probability"],
                        snapshot["fresh_snapshot"]
                    )

                except Exception as error:

                    self.failed_snapshots += 1

                    self.logger.exception(
                        "Snapshot failed"
                    )

                    self.save_error(error)

                    print(f"DATA ERROR: {error}")

                elapsed = (
                    time.monotonic() - started
                )

                time.sleep(
                    max(
                        1,
                        self.REFRESH_SECONDS - elapsed
                    )
                )

        except KeyboardInterrupt:

            print("\nStopping market data engine.")

        finally:

            self.executor.shutdown(
                wait=True
            )

            self.save_error(
                "Market data engine stopped."
            )

            print("=" * 65)

            print(
                f"Successful snapshots: "
                f"{self.successful_snapshots}"
            )

            print(
                f"Failed snapshots: "
                f"{self.failed_snapshots}"
            )

            print("Live trading enabled: False")
            print("Market data engine stopped.")


if __name__ == "__main__":

    engine = LiveMarketData()

    engine.run()
