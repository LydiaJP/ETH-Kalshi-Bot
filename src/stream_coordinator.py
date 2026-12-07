import argparse
import asyncio
import json
import time
import requests
from urllib.parse import quote

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from websockets.asyncio.client import connect

from src.kalshi_websocket import KalshiWebSocket
from src.kalshi_client import KalshiClient
from src.live_orderbook import LiveOrderBook
from src.account_sync import atomic_write


ROOT = Path(__file__).resolve().parents[1]

OUTPUT = ROOT / "data" / "live" / "stream"

STATUS_FILE = OUTPUT / "stream_status.json"
BOOK_FILE = OUTPUT / "latest_orderbook.json"
TICKER_FILE = OUTPUT / "latest_ticker.json"

PUBLISH_INTERVAL = 0.25
RECORD_INTERVAL = 1.0
STATUS_INTERVAL = 1.0
ADVANCE_SECONDS = 60
ADVANCE_RETRY = 10
ROLLOVER_RETRY = 1


class StreamCoordinator:

    def __init__(self):

        self.ws_client = KalshiWebSocket()
        self.market_client = KalshiClient()

        self.book = None
        self.market = None
        self.latest_ticker = None

        self.counts = Counter()

        self.connected = False
        self.reconnects = 0
        self.rollovers = 0

        self.previous_ticker = None
        self.last_message_at = None
        self.last_error = None

        self.started_at = self.utc_now()

        self.confirmed = set()
        self.last_publish = 0
        self.last_record = 0
        self.last_status = 0
        self.last_ticker_publish = None
        self.rollover_trace = None
        self.connection_started = None
        self.upcoming = None
        self.advance_task = None
        self.last_advance = 0

        OUTPUT.mkdir(
            parents=True,
            exist_ok=True
        )

    @staticmethod
    def utc_now():
        return datetime.now(timezone.utc)

    def diagnostic(self, event, **details):
        now = self.utc_now()
        row = {"timestamp": now.isoformat(), "event": event,
               "ticker": self.market["ticker"] if self.market else None,
               **details}
        if self.rollover_trace:
            row["rollover_from"] = self.rollover_trace["ticker"]
            row["seconds_since_expiration"] = (now - self.rollover_trace["end"]).total_seconds()
        try:
            with (OUTPUT / "rollover_diagnostics.jsonl").open("a", encoding="utf-8") as file:
                file.write(json.dumps(row, allow_nan=False) + "\n")
        except OSError as error:
            print(f"DIAGNOSTIC WRITE ERROR: {error}", flush=True)
        print("DIAGNOSTIC " + json.dumps(row), flush=True)

    @staticmethod
    def fetch_public(endpoint, params=None):
        # Separate short-lived session: never share the streaming REST session
        # with a background worker. No authentication or write requests.
        with requests.Session() as session:
            response = session.get(KalshiClient.BASE_URL + endpoint,
                                   params=params, timeout=(2, 3))
            if response.status_code == 404:
                return None
            response.raise_for_status()
            return response.json()

    def find_upcoming(self, end):
        cursor = None
        candidates = {}
        seen = set()
        for _ in range(5):
            params = {"series_ticker": "KXETH15M", "limit": 100,
                      "min_close_ts": int(end.timestamp()) + 1,
                      "max_close_ts": int(end.timestamp()) + 900}
            if cursor:
                params["cursor"] = cursor
            payload = self.fetch_public("/markets", params) or {}
            for market in payload.get("markets", []):
                if self.matches_next(market, end):
                    candidates[market["ticker"]] = market
            cursor = payload.get("cursor")
            if not cursor:
                return next(iter(candidates.values())) if len(candidates) == 1 else None
            if cursor in seen:
                return None
            seen.add(cursor)
        return None

    def matches_next(self, market, end):
        try:
            start = self.market_client.parse_time(market.get("open_time"))
            close = self.market_client.parse_time(market.get("close_time"))
            return (market.get("ticker", "").startswith("KXETH15M-")
                    and start == end and (close-start).total_seconds() == 900)
        except (TypeError, ValueError, AttributeError):
            return False

    async def prepare_next(self, end):
        started = time.monotonic()
        try:
            market = await asyncio.to_thread(self.find_upcoming, end)
            if market and self.utc_now() < end:
                self.upcoming = market
            self.diagnostic("ADVANCE_DISCOVERY", candidate=market.get("ticker") if market else None,
                            candidate_status=market.get("status") if market else None,
                            duration_ms=(time.monotonic()-started)*1000)
        except Exception as error:
            self.diagnostic("ADVANCE_DISCOVERY_ERROR", error=str(error))

    async def discover_market(self):
        started = time.monotonic()
        self.diagnostic("DISCOVERY_STARTED")

        markets = []
        if self.upcoming and self.rollover_trace:
            end = self.rollover_trace["end"]
            ticker = self.upcoming["ticker"]
            if self.matches_next(self.upcoming, end) and (self.utc_now()-end).total_seconds() < 900:
                try:
                    payload = await asyncio.to_thread(self.fetch_public, "/markets/" + quote(ticker, safe=""))
                    candidate = (payload or {}).get("market", {})
                    now = self.utc_now()
                    active = (candidate.get("ticker") == ticker
                              and self.matches_next(candidate, end)
                              and candidate.get("status") in ("active", "open")
                              and end <= now < self.market_client.parse_time(candidate["close_time"]))
                    self.diagnostic("DIRECT_ACTIVATION_CHECK", candidate=ticker,
                                    candidate_status=candidate.get("status"), active=active)
                    if active:
                        markets = [candidate]
                except Exception as error:
                    self.diagnostic("DIRECT_ACTIVATION_ERROR", error=str(error))
        if not markets:
            markets = await asyncio.to_thread(self.market_client.get_active_markets)

        self.diagnostic("DISCOVERY_FINISHED", duration_ms=(time.monotonic()-started)*1000,
                        active_count=len(markets), candidates=[m.get("ticker") for m in markets])
        if len(markets) != 1:
            return None

        market = markets[0]

        if not market["ticker"].startswith(
            "KXETH15M-"
        ):
            raise ValueError(
                "Unexpected market series."
            )

        return market

    def classify(self, summary, now, close_time):
        valid = summary.get("book_valid", summary.get("ready")) is True
        fresh = valid and summary.get("fresh") is True
        yes = summary.get("yes_bid") is not None
        no = summary.get("no_bid") is not None
        if not self.connected:
            reason = "DISCONNECTED"
        elif close_time is None or now >= close_time:
            reason = "CONTRACT_EXPIRED"
        elif not {"ticker", "orderbook_delta", "fill"}.issubset(self.confirmed):
            reason = "SUBSCRIPTION_PENDING"
        elif not valid:
            reason = "WAITING_FOR_SNAPSHOT"
        elif not fresh:
            reason = "STALE_ORDERBOOK"
        elif not yes and not no:
            reason = "EMPTY_ORDERBOOK"
        elif not (yes and no):
            reason = "ONE_SIDED_LIQUIDITY"
        else:
            reason = "READY"
        return {
            "book_valid": valid,
            "fresh": fresh,
            "two_sided_liquidity": yes and no,
            "market_data_ready": reason in ("READY", "ONE_SIDED_LIQUIDITY"),
            "execution_ready": reason == "READY",
            "readiness_reason": reason,
        }

    def save_status(self, status, summary=None):

        now = self.utc_now()

        if summary is None:
            summary = (
                self.book.summary()
                if self.book else {}
            )

        close_time = (
            self.market_client.parse_time(
                self.market["close_time"]
            )
            if self.market else None
        )

        remaining = (
            max(
                0,
                (close_time - now).total_seconds()
            )
            if close_time else None
        )

        health = self.classify(summary, now, close_time)
        ready = health["execution_ready"]

        atomic_write(
            STATUS_FILE,
            {
                "timestamp": now.isoformat(),
                "started_at": self.started_at.isoformat(),
                "status": status,
                "connected": self.connected,
                "ready": ready,
                **health,
                "ticker": (
                    self.market["ticker"]
                    if self.market else None
                ),
                "contract_start": (
                    self.market["open_time"]
                    if self.market else None
                ),
                "contract_end": (
                    self.market["close_time"]
                    if self.market else None
                ),
                "seconds_remaining": remaining,
                "subscriptions": sorted(
                    self.confirmed
                ),
                "message_counts": dict(self.counts),
                "publish_interval_ms": PUBLISH_INTERVAL * 1000,
                "record_interval_ms": RECORD_INTERVAL * 1000,
                "status_interval_ms": STATUS_INTERVAL * 1000,
                "max_book_age_seconds": 2.0,
                "reconnects": self.reconnects,
                "rollovers": self.rollovers,
                "last_message_at": self.last_message_at,
                "last_error": self.last_error,
                "orderbook_ready": summary.get(
                    "book_valid", False
                ),
                "orderbook_age_seconds": summary.get(
                    "age_seconds"
                ),
                "mode": "read_only",
                "live_trading_enabled": False,
            }
        )

    def invalidate(self, status):

        self.connected = False
        self.confirmed.clear()

        if self.book:
            self.book.reset()

        self.latest_ticker = None
        self.last_ticker_publish = None

        atomic_write(
            BOOK_FILE,
            {
                "timestamp": self.utc_now().isoformat(),
                "ready": False,
                "fresh": False,
                "status": status,
                "connected": False,
                **self.classify({}, self.utc_now(), None),
                "live_trading_enabled": False,
            }
        )

        atomic_write(
            TICKER_FILE,
            {
                "timestamp": self.utc_now().isoformat(),
                "ready": False,
                "status": status,
                "connected": False,
                **self.classify({}, self.utc_now(), None),
                "live_trading_enabled": False,
            }
        )

        self.save_status(status)

    def publish(self):

        if not self.book:
            return

        now = self.utc_now()

        summary = self.book.summary()

        close_time = (
            self.market_client.parse_time(
                self.market["close_time"]
            )
        )

        summary["timestamp"] = now.isoformat()
        summary["contract_end"] = close_time.isoformat()
        summary["connected"] = self.connected

        summary.update(self.classify(summary, now, close_time))
        summary["ready"] = summary["execution_ready"]
        summary["status"] = "STREAMING"

        atomic_write(
            BOOK_FILE,
            summary
        )

        if (
            self.latest_ticker
            and (self.latest_ticker["timestamp"], summary["readiness_reason"])
            != self.last_ticker_publish
        ):
            atomic_write(
                TICKER_FILE,
                {**self.latest_ticker, **{k: summary[k] for k in ("book_valid", "fresh", "two_sided_liquidity", "market_data_ready", "execution_ready", "readiness_reason")}, "connected": self.connected, "ready": summary["market_data_ready"]}
            )

            self.last_ticker_publish = (
                self.latest_ticker["timestamp"], summary["readiness_reason"]
            )

        trace = self.rollover_trace
        if trace and self.book.ticker != trace["ticker"]:
            for field, event in (("market_data_ready", "FIRST_MARKET_DATA"),
                                 ("execution_ready", "FIRST_EXECUTION_READY")):
                if summary[field] and not trace.get(field):
                    trace[field] = True
                    self.diagnostic(event)
            if trace.get("execution_ready"):
                self.rollover_trace = None

        # Record public liquidity for research.
        # Maximum sampling frequency: once per second.

        if (
            summary["market_data_ready"]
            and time.monotonic() - self.last_record
            >= RECORD_INTERVAL
        ):

            self.last_record = time.monotonic()

            folder = OUTPUT / "contracts"

            folder.mkdir(
                parents=True,
                exist_ok=True
            )

            path = folder / (
                f"{self.book.ticker}_orderbook.jsonl"
            )

            with path.open(
                "a",
                encoding="utf-8"
            ) as file:

                file.write(
                    json.dumps(
                        summary,
                        allow_nan=False
                    ) + "\n"
                )

        if (
            time.monotonic() - self.last_status
            >= STATUS_INTERVAL
        ):
            self.save_status("STREAMING", summary)
            self.last_status = time.monotonic()

    def process_message(self, message):

        kind = message.get("type", "unknown")

        self.counts[kind] += 1

        self.last_message_at = (
            self.utc_now().isoformat()
        )

        data = message.get("msg", {})

        if kind == "error":

            raise RuntimeError(
                f"Subscription error: {data}"
            )

        if kind == "subscribed":

            channel = data.get("channel")

            if channel:
                self.confirmed.add(channel)
                self.diagnostic("SUBSCRIPTION_CONFIRMED", channel=channel, elapsed_ms=(time.monotonic()-self.connection_started)*1000)

            print(
                f"PASS: Subscription: {channel}",
                flush=True
            )

        elif kind in (
            "orderbook_snapshot",
            "orderbook_delta"
        ):

            accepted = self.book.apply(message)

            if (
                accepted
                and kind == "orderbook_snapshot"
            ):

                self.diagnostic("SNAPSHOT_RECEIVED", elapsed_ms=(time.monotonic()-self.connection_started)*1000)
                print(
                    "PASS: ETH order book snapshot",
                    flush=True
                )

        elif kind == "ticker":

            if data.get(
                "market_ticker"
            ) != self.book.ticker:

                self.counts["unexpected_ticker"] += 1
                return

            self.latest_ticker = {
                "timestamp": self.utc_now().isoformat(),
                "ticker": self.book.ticker,
                "contract_end": self.market["close_time"],
                "ready": True,
                "data": data,
                "live_trading_enabled": False,
            }

        elif kind == "fill":

            # Count personal fill notifications.
            # Do not place orders or persist private
            # transaction payloads here.

            print(
                "PERSONAL FILL EVENT RECEIVED",
                flush=True
            )

    async def stream_market(self, market, deadline):

        self.market = market
        self.upcoming = None
        self.last_advance = 0

        ticker = market["ticker"]

        close_time = (
            self.market_client.parse_time(
                market["close_time"]
            )
        )

        self.invalidate("CONNECTING")

        self.book = LiveOrderBook(ticker)

        if (
            self.previous_ticker is not None
            and ticker != self.previous_ticker
        ):

            self.rollovers += 1

            print(
                f"CONTRACT ROLLOVER: "
                f"{self.previous_ticker} -> {ticker}"
            )

        self.previous_ticker = ticker

        print(f"\nActive contract: {ticker}")
        print(f"Closing time: {close_time.isoformat()}")

        self.connection_started = time.monotonic()
        self.diagnostic("CONNECT_STARTED")
        async with connect(
            self.ws_client.WS_URL,
            additional_headers=(
                self.ws_client.create_headers()
            ),
            open_timeout=15,
            ping_interval=20,
            ping_timeout=20,
            close_timeout=0.5,
            max_size=8 * 1024 * 1024,
        ) as websocket:

            self.connected = True
            self.last_error = None
            self.diagnostic("CONNECTED", duration_ms=(time.monotonic()-self.connection_started)*1000)

            subscriptions = [
                self.ws_client.subscription(
                    ["ticker"], ticker
                ),
                self.ws_client.subscription(
                    ["orderbook_delta"], ticker
                ),
                self.ws_client.subscription(
                    ["fill"]
                ),
            ]

            for subscription in subscriptions:

                await websocket.send(
                    json.dumps(subscription)
                )

            print(
                "PASS: Authenticated stream connected",
                flush=True
            )

            connected_at = time.monotonic()
            last_received = connected_at

            self.last_publish = 0
            self.last_record = 0
            self.last_status = 0

            while True:

                now = self.utc_now()

                if (0 < (close_time-now).total_seconds() <= ADVANCE_SECONDS
                        and not self.upcoming
                        and (self.advance_task is None or self.advance_task.done())
                        and time.monotonic()-self.last_advance >= ADVANCE_RETRY):
                    self.last_advance = time.monotonic()
                    self.advance_task = asyncio.create_task(self.prepare_next(close_time))

                if now >= close_time:
                    self.rollover_trace = {"ticker": ticker, "end": close_time,
                                           "close_started": time.monotonic()}
                    self.diagnostic("CONTRACT_EXPIRED", contract_end=close_time.isoformat())
                    return "ROLLOVER"

                if (
                    deadline is not None
                    and time.monotonic() >= deadline
                ):
                    return "COMPLETED"

                try:

                    raw = await asyncio.wait_for(
                        websocket.recv(),
                        timeout=PUBLISH_INTERVAL
                    )

                except asyncio.TimeoutError:
                    raw = None

                if raw is not None:

                    message = json.loads(raw)

                    self.process_message(message)

                    last_received = time.monotonic()

                if (
                    time.monotonic() - connected_at > 15
                    and (
                        not self.book.ready
                        or not {
                            "ticker",
                            "orderbook_delta",
                            "fill"
                        }.issubset(self.confirmed)
                    )
                ):

                    raise RuntimeError(
                        "Subscription or snapshot timeout."
                    )

                if (
                    time.monotonic() - last_received > 30
                ):

                    raise RuntimeError(
                        "Stream inactivity timeout."
                    )

                if (
                    time.monotonic()
                    - self.last_publish >= PUBLISH_INTERVAL
                ):

                    self.publish()

                    self.last_publish = time.monotonic()

    async def run(self, minutes=None):

        deadline = (
            time.monotonic() + minutes * 60
            if minutes is not None else None
        )

        failures = 0

        print("=" * 65)
        print("ETH KALSHI LIVE STREAM COORDINATOR")
        print("=" * 65)
        print("Series: KXETH15M")
        print("Mode: READ ONLY")
        print("Live trading: DISABLED")

        self.invalidate("STARTING")

        try:

            while (
                deadline is None
                or time.monotonic() < deadline
            ):

                try:

                    market = await self.discover_market()

                    if market is None:

                        self.invalidate(
                            "WAITING_FOR_CONTRACT"
                        )

                        await asyncio.sleep(ROLLOVER_RETRY if self.rollover_trace else 3)
                        continue

                    result = await self.stream_market(
                        market,
                        deadline
                    )

                    failures = 0
                    if result == "ROLLOVER" and self.rollover_trace:
                        self.diagnostic("WEBSOCKET_CLOSED", duration_ms=(time.monotonic()-self.rollover_trace["close_started"])*1000)

                    self.invalidate(result)

                    if result == "COMPLETED":
                        break

                    if result != "ROLLOVER":
                        await asyncio.sleep(1)

                except Exception as error:

                    failures += 1
                    self.reconnects += 1

                    self.last_error = (
                        f"{type(error).__name__}: {error}"
                    )

                    self.diagnostic("STREAM_ERROR", error=self.last_error)
                    self.invalidate("RECONNECTING")

                    print(
                        f"STREAM ERROR: {self.last_error}",
                        flush=True
                    )

                    delay = min(
                        30,
                        2 ** min(failures, 5)
                    )

                    if deadline is not None:

                        delay = min(
                            delay,
                            max(
                                0,
                                deadline - time.monotonic()
                            )
                        )

                    await asyncio.sleep(delay)

        finally:

            if self.advance_task and not self.advance_task.done():
                self.advance_task.cancel()
                await asyncio.gather(self.advance_task, return_exceptions=True)
            self.invalidate("STOPPED")

            self.ws_client.auth.session.close()
            self.market_client.session.close()

            print("\n" + "=" * 65)
            print("STREAM SESSION SUMMARY")
            print("=" * 65)

            for kind, count in sorted(
                self.counts.items()
            ):

                print(f"{kind}: {count}")

            print(f"Reconnects: {self.reconnects}")
            print(f"Contract rollovers: {self.rollovers}")
            print("Orders placed: 0")
            print("Live trading: DISABLED")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--minutes",
        type=float,
        default=None
    )

    args = parser.parse_args()

    if (
        args.minutes is not None
        and args.minutes <= 0
    ):

        parser.error(
            "Runtime must be positive."
        )

    try:

        asyncio.run(
            StreamCoordinator().run(
                minutes=args.minutes
            )
        )

    except KeyboardInterrupt:

        print("\nStream coordinator stopped.")


if __name__ == "__main__":
    main()