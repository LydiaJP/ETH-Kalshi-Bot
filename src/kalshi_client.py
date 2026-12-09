import json
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

import requests

from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


class KalshiClient:

    BASE_URL = (
        "https://external-api.kalshi.com/trade-api/v2"
    )

    SERIES_TICKER = "KXETH15M"

    def __init__(self):

        self.session = requests.Session()

        retry = Retry(
            total=3,
            backoff_factor=1,
            status_forcelist=[
                429, 500, 502, 503, 504
            ],
            allowed_methods=["GET"]
        )

        self.session.mount(
            "https://",
            HTTPAdapter(max_retries=retry)
        )

        self.session.headers.update({
            "Accept": "application/json",
            "User-Agent": "ETH-Kalshi-Research-Bot/1.0"
        })

    def get(self, endpoint, params=None):

        response = self.session.get(
            f"{self.BASE_URL}{endpoint}",
            params=params,
            timeout=15,
            allow_redirects=False,
        )
        if 300 <= response.status_code < 400:
            raise RuntimeError("UNEXPECTED_PUBLIC_KALSHI_REDIRECT")
        if endpoint.endswith("/orderbook") and (
            response.elapsed.total_seconds() > 3 or int(response.headers.get("Age", "0")) > 3
        ):
            raise RuntimeError("STALE_PUBLIC_ORDERBOOK")
        response.raise_for_status()

        return response.json()

    def get_exchange_status(self):

        return self.get("/exchange/status")

    def get_series(self):

        return self.get(
            f"/series/{self.SERIES_TICKER}"
        ).get("series", {})

    def get_open_markets(self):

        markets = []
        cursor = None

        while True:

            params = {
                "series_ticker": self.SERIES_TICKER,
                "status": "open",
                "limit": 100
            }

            if cursor:
                params["cursor"] = cursor

            response = self.get(
                "/markets",
                params=params
            )

            markets.extend(
                response.get("markets", [])
            )

            cursor = response.get("cursor")

            if not cursor:
                break

        return markets

    def get_market(self, ticker):

        return self.get(
            f"/markets/{ticker}"
        ).get("market", {})

    def get_orderbook(self, ticker):

        return self.get(
            f"/markets/{ticker}/orderbook",
            params={"depth": 10}
        )

    @staticmethod
    def parse_price(value):

        if value is None or value == "":
            return None

        return Decimal(str(value))

    @staticmethod
    def parse_time(value):

        if not value:
            return None

        return datetime.fromisoformat(
            value.replace("Z", "+00:00")
        )

    def get_market_quotes(self, market):

        return {
            "yes_bid": self.parse_price(
                market.get("yes_bid_dollars")
            ),

            "yes_ask": self.parse_price(
                market.get("yes_ask_dollars")
            ),

            "no_bid": self.parse_price(
                market.get("no_bid_dollars")
            ),

            "no_ask": self.parse_price(
                market.get("no_ask_dollars")
            ),

            "last_price": self.parse_price(
                market.get("last_price_dollars")
            )
        }

    def get_active_markets(self):

        now = datetime.now(timezone.utc)

        active = []

        for market in self.get_open_markets():

            open_time = self.parse_time(
                market.get("open_time")
            )

            close_time = self.parse_time(
                market.get("close_time")
            )

            if open_time is None or close_time is None:
                continue

            if open_time <= now < close_time:
                active.append(market)

        return sorted(
            active,
            key=lambda market: self.parse_time(
                market["close_time"]
            )
        )

    def summarize_market(self, market):

        now = datetime.now(timezone.utc)

        close_time = self.parse_time(
            market.get("close_time")
        )

        minutes_remaining = (
            (close_time - now).total_seconds() / 60
            if close_time else None
        )

        quotes = self.get_market_quotes(market)

        return {
            "ticker": market.get("ticker"),
            "title": market.get("title"),
            "subtitle": market.get("subtitle"),
            "status": market.get("status"),

            "open_time": market.get("open_time"),
            "close_time": market.get("close_time"),
            "expiration_time": market.get(
                "expiration_time"
            ),

            "minutes_remaining": minutes_remaining,

            "strike_type": market.get("strike_type"),
            "floor_strike": market.get("floor_strike"),
            "cap_strike": market.get("cap_strike"),
            "custom_strike": market.get("custom_strike"),
            "functional_strike": market.get(
                "functional_strike"
            ),

            "yes_sub_title": market.get(
                "yes_sub_title"
            ),

            "no_sub_title": market.get(
                "no_sub_title"
            ),

            "quotes": quotes,

            "volume": market.get("volume_fp"),

            "open_interest": market.get(
                "open_interest_fp"
            ),

            "rules_primary": market.get(
                "rules_primary"
            ),

            "rules_secondary": market.get(
                "rules_secondary"
            )
        }

    def save_snapshot(self, name, data):

        directory = Path("data/kalshi")
        directory.mkdir(
            parents=True,
            exist_ok=True
        )

        path = directory / f"{name}.json"

        snapshot = {
            "retrieved_at": datetime.now(
                timezone.utc
            ).isoformat(),

            "data": data
        }

        with open(
            path, "w", encoding="utf-8"
        ) as file:

            json.dump(
                snapshot,
                file,
                indent=4,
                default=str
            )

        print(f"Saved snapshot: {path}")


def main():

    print("=" * 60)
    print("ETH KALSHI BOT - API CONNECTION")
    print("=" * 60)

    client = KalshiClient()

    print("\nEXCHANGE STATUS")
    print("-" * 55)

    status = client.get_exchange_status()

    print(json.dumps(status, indent=4))

    print("\nETH 15-MINUTE SERIES")
    print("-" * 55)

    series = client.get_series()

    print(json.dumps(series, indent=4))

    client.save_snapshot(
        "series_details",
        series
    )

    print("\nACTIVE ETH MARKETS")
    print("-" * 55)

    markets = client.get_active_markets()

    print(f"Active markets: {len(markets)}")

    if not markets:

        print("No active markets found.")
        return

    for market in markets:

        ticker = market["ticker"]

        details = client.get_market(ticker)

        summary = client.summarize_market(
            details
        )

        print(json.dumps(
            summary,
            indent=4,
            default=str
        ))

        client.save_snapshot(
            "latest_market",
            details
        )

        print("\nORDER BOOK")
        print("-" * 55)

        try:

            orderbook = client.get_orderbook(
                ticker
            )

            print(json.dumps(
                orderbook,
                indent=4
            ))

            client.save_snapshot(
                "latest_orderbook",
                orderbook
            )

        except requests.RequestException as error:

            print(
                f"Order book unavailable: {error}"
            )

        break

    print("\nKalshi API connection test complete.")


if __name__ == "__main__":

    main()
