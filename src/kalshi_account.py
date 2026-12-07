
from datetime import datetime, timezone

from src.kalshi_auth import KalshiAuth


class KalshiAccount(KalshiAuth):

    ENDPOINTS = {
        "balance": "/portfolio/balance",
        "positions": "/portfolio/positions",
        "orders": "/portfolio/orders",
        "fills": "/portfolio/fills",
        "settlements": "/portfolio/settlements",
    }

    def get(self, endpoint, params=None):
        if endpoint not in self.ENDPOINTS.values():
            raise ValueError("Endpoint not permitted.")

        path = self.API_PREFIX + endpoint

        response = self.session.get(
            self.BASE_URL + path,
            headers=self.create_headers(path),
            params=params,
            timeout=15,
            allow_redirects=False,
        )

        if response.status_code != 200:
            raise RuntimeError(
                f"{endpoint}: HTTP {response.status_code}"
            )

        data = response.json()

        if not isinstance(data, dict):
            raise ValueError("Unexpected API response.")

        return data

    def get_balance(self):
        return self.get(self.ENDPOINTS["balance"])

    def get_pages(self, endpoint, fields, max_pages=10):
        result = {field: [] for field in fields}
        cursor = None
        seen = set()

        for _ in range(max_pages):
            params = {"limit": 100}

            if cursor:
                params["cursor"] = cursor

            data = self.get(endpoint, params)

            for field in fields:
                rows = data.get(field)

                if not isinstance(rows, list):
                    raise ValueError(
                        f"Missing or invalid field: {field}"
                    )

                result[field].extend(rows)

            cursor = data.get("cursor")

            if not cursor:
                return {
                    **result,
                    "complete": True,
                }

            if cursor in seen:
                raise RuntimeError("Repeated pagination cursor.")

            seen.add(cursor)

        return {
            **result,
            "complete": False,
        }

    def get_positions(self):
        return self.get_pages(
            self.ENDPOINTS["positions"],
            ["market_positions", "event_positions"],
        )

    def get_orders(self):
        return self.get_pages(
            self.ENDPOINTS["orders"],
            ["orders"],
        )

    def get_fills(self):
        return self.get_pages(
            self.ENDPOINTS["fills"],
            ["fills"],
        )

    def get_settlements(self):
        return self.get_pages(
            self.ENDPOINTS["settlements"],
            ["settlements"],
        )

    def snapshot(self):
        started_at = datetime.now(timezone.utc).isoformat()

        balance = self.get_balance()
        positions = self.get_positions()
        orders = self.get_orders()
        fills = self.get_fills()
        settlements = self.get_settlements()

        return {
            "started_at": started_at,
            "timestamp": datetime.now(
                timezone.utc
            ).isoformat(),
            "connected": True,
            "environment": "production",
            "mode": "read_only",
            "live_trading_enabled": False,
            "balance": balance,
            "positions": positions,
            "orders": orders,
            "fills": fills,
            "settlements": settlements,
        }


def main():
    print("=" * 60)
    print("KALSHI ACCOUNT CONNECTION TEST")
    print("=" * 60)

    client = KalshiAccount()

    tests = [
        ("Balance", client.get_balance),
        ("Positions", client.get_positions),
        ("Orders", client.get_orders),
        ("Fills", client.get_fills),
        ("Settlements", client.get_settlements),
    ]

    failures = 0

    for name, method in tests:
        try:
            data = method()

            print(f"\nPASS: {name}")

            if name == "Balance":
                print(
                    f"Available cash: "
                    f"${data['balance'] / 100:.2f}"
                )
                print(
                    f"Portfolio value: "
                    f"${data['portfolio_value'] / 100:.2f}"
                )
            else:
                for field, value in data.items():
                    if isinstance(value, list):
                        print(f"  {field}: {len(value)}")

                print(
                    "  Pagination complete:",
                    data.get("complete"),
                )

        except Exception as error:
            failures += 1
            print(f"FAIL: {name}: {error}")

    print("\nLive trading: DISABLED")
    print("Orders placed: 0")
    print(f"Tests passed: {5 - failures}/5")

    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
