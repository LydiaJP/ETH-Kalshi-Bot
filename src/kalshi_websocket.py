
import asyncio
import json
from collections import Counter

from websockets.asyncio.client import connect
from src.kalshi_auth import KalshiAuth


class KalshiWebSocket:

    WS_URL = (
    "wss://api.elections.kalshi.com/trade-api/ws/v2"
)

    WS_PATH = "/trade-api/ws/v2"

    def __init__(self):
        self.auth = KalshiAuth()
        self.message_id = 0

    def create_headers(self):
        return self.auth.create_headers(self.WS_PATH)

    def subscription(self, channels, ticker=None):
        self.message_id += 1

        params = {
            "channels": channels,
        }

        if ticker:
            params["market_tickers"] = [ticker]

        return {
            "id": self.message_id,
            "cmd": "subscribe",
            "params": params,
        }

    async def test_connection(self, seconds=30):
        counts = Counter()
        confirmed = set()

        headers = self.create_headers()

        async with connect(
            self.WS_URL,
            additional_headers=headers,
            open_timeout=15,
            ping_interval=20,
            ping_timeout=20,
            close_timeout=5,
            max_size=8 * 1024 * 1024,
        ) as websocket:

            print("PASS: Authenticated WebSocket connection")

            subscriptions = [
                self.subscription(["ticker"]),
                self.subscription(["fill"]),
            ]

            expected = {
                item["id"] for item in subscriptions
            }

            for item in subscriptions:
                await websocket.send(json.dumps(item))

            print("Subscription requests sent.")
            print(f"Listening for {seconds} seconds...\n")

            loop = asyncio.get_running_loop()
            deadline = loop.time() + seconds

            while loop.time() < deadline:
                remaining = deadline - loop.time()

                try:
                    raw = await asyncio.wait_for(
                        websocket.recv(),
                        timeout=remaining,
                    )
                except asyncio.TimeoutError:
                    break

                message = json.loads(raw)
                message_type = message.get("type", "unknown")

                counts[message_type] += 1

                if message_type == "error":
                    details = message.get("msg", {})

                    raise RuntimeError(
                        f"Subscription error: {details}"
                    )

                if message_type == "subscribed":
                    details = message.get("msg", {})
                    channel = details.get("channel", "unknown")

                    confirmed.add(message.get("id"))

                    print(
                        f"PASS: Subscription confirmed: "
                        f"{channel}"
                    )

                elif message_type == "ticker":
                    if counts["ticker"] <= 5:
                        details = message.get("msg", {})

                        print(
                            "MARKET UPDATE |",
                            details.get("market_ticker"),
                            "| YES bid:",
                            details.get(
                                "yes_bid_dollars",
                                details.get("yes_bid"),
                            ),
                            "| YES ask:",
                            details.get(
                                "yes_ask_dollars",
                                details.get("yes_ask"),
                            ),
                        )

                elif message_type == "fill":
                    print("PERSONAL FILL EVENT RECEIVED")

        print("\n" + "=" * 60)
        print("WEBSOCKET TEST SUMMARY")
        print("=" * 60)

        for name, count in sorted(counts.items()):
            print(f"{name}: {count}")

        print(
            f"Subscriptions confirmed: "
            f"{len(confirmed & expected)}/{len(expected)}"
        )

        if not expected.issubset(confirmed):
            raise RuntimeError(
                "Not all subscriptions were confirmed."
            )

        if counts["ticker"] == 0:
            raise RuntimeError(
                "No market ticker updates received."
            )

        print("PASS: Live market data received")
        print("PASS: Personal fill subscription confirmed")
        print("Live trading: DISABLED")
        print("Orders placed: 0")
        print("WEBSOCKET TEST PASSED")


async def main():
    print("=" * 60)
    print("KALSHI WEBSOCKET CONNECTION TEST")
    print("=" * 60)
    print("Environment: Production")
    print("Authentication: Ed25519")
    print("Mode: Read-only")
    print("Live trading: DISABLED\n")

    client = KalshiWebSocket()

    try:
        await client.test_connection(seconds=30)

    except Exception as error:
        print(
            f"\nFAILED: "
            f"{type(error).__name__}: {error}"
        )
        raise SystemExit(1)

    finally:
        client.auth.session.close()


if __name__ == "__main__":
    asyncio.run(main())
