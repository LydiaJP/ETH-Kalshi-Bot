
import json
from pathlib import Path

from src.demo_client import DemoClient
from src.exchange_response import ExchangeResponse
from src.reliable_io import atomic_json

class DemoReconciliation:

    def __init__(self, client=None):
        self.client = client if client is not None else DemoClient()

        if self.client.BASE_URL != "https://external-api.demo.kalshi.co":
            raise PermissionError("DEMO_HOST_REQUIRED")

    @staticmethod
    def number(value):
        return ExchangeResponse.number(value)

    @staticmethod
    def require(condition, reason):
        if not condition:
            raise ValueError(reason)

    def fetch(self, endpoint, key, ticker=None, *, account_scoped=True, **filters):
        records = []
        cursor = None
        seen = set()

        for _ in range(20):
            params = {"limit": 100, **filters}
            if account_scoped:
                params["subaccount"] = 0
            if ticker is not None:
                params["ticker"] = ticker

            if cursor:
                params["cursor"] = cursor

            result = self.client.get(endpoint, params)
            records.extend(result[key])

            cursor = result.get("cursor")

            if not cursor:
                return records

            if cursor in seen:
                raise RuntimeError("REPEATED_CURSOR")

            seen.add(cursor)

        raise RuntimeError("INCOMPLETE_PAGINATION")

    def reconcile(self, request, response):
        from src.demo_recovery import verify

        parsed = ExchangeResponse.parse(request, response)
        result = verify({
            "environment": "demo", "request": request["payload"], "intent": request["intent"],
        }, self)
        self.require(
            result["state"] == "FILLS_VERIFIED"
            and result["order_id"] == parsed["order_id"]
            and self.number(result["quantity"]) == self.number(parsed["filled_quantity"]),
            "FILL_RECONCILIATION_FAILED",
        )
        return result


def main():
    path = Path("data/demo_execution/first_buy.json")
    record = json.loads(path.read_text(encoding="utf-8"))

    if record["environment"] != "demo":
        raise PermissionError("DEMO_RECORD_REQUIRED")

    payload = record["request"]

    request = {
        "payload": payload,
        "intent": {
            "side": "YES",
            "action": "BUY",
            "price": payload["price"]
        }
    }

    result = DemoReconciliation().reconcile(
        request, record["response"]
    )

    output = path.parent / "first_buy_reconciled.json"

    atomic_json(output, result)

    print(json.dumps(result, indent=2))
    print("PASS: Official order and fill reconciliation")
    print("Additional orders placed: 0")

if __name__ == "__main__":
    main()
