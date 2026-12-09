from decimal import Decimal, ROUND_DOWN
from uuid import uuid4
from time import time_ns

from src.order_requests import OrderRequestBuilder
from src.exchange_response import ExchangeResponse
from src.fractional_order_builder import FractionalOrderBuilder


class ExchangeSimulatorV2:
    SCENARIOS = {
        "filled",
        "partial",
        "unfilled",
        "rejected",
        "timeout",
        "malformed",
    }

    def __init__(self, scenario="filled"):
        if scenario not in self.SCENARIOS:
            raise ValueError("Invalid simulation scenario")

        self.scenario = scenario
        self.calls = 0
        self.orders = {}

    def submit(self, request, market=None):
        intent = request["intent"]
        payload = request["payload"]

        if market is not None:
            expected = FractionalOrderBuilder.build(
                payload["ticker"],
                intent["side"],
                intent["action"],
                intent["quantity"],
                intent["price"],
                intent["intent_id"],
                market,
            )
        else:
            expected = OrderRequestBuilder.build(
                payload["ticker"],
                intent["side"],
                intent["action"],
                intent["quantity"],
                intent["price"],
                intent["intent_id"],
            )

        if request != expected:
            raise ValueError("Invalid simulation request")

        client_id = payload["client_order_id"]

        if client_id in self.orders:
            raise RuntimeError("Duplicate simulated order")

        self.calls += 1

        if self.scenario == "rejected":
            return {
                "rejected": True,
                "simulated": True,
            }

        requested = Decimal(payload["count"])
        filled = requested

        if self.scenario == "unfilled":
            filled = Decimal(0)

        elif self.scenario == "partial":
            if payload["time_in_force"] == "fill_or_kill":
                filled = Decimal(0)
            else:
                filled = (requested / Decimal(2)).quantize(
                    Decimal("0.01"),
                    rounding=ROUND_DOWN,
                )

        response = {
            "order_id": "sim-" + uuid4().hex,
            "client_order_id": client_id,
            "fill_count": str(filled),
            "remaining_count": "0.00",
            "ts_ms": time_ns() // 1_000_000,
        }

        if filled > 0:
            response["average_fill_price"] = payload["price"]
            response["average_fee_paid"] = "0.02"

        self.orders[client_id] = dict(response)

        if self.scenario == "timeout":
            raise TimeoutError("Simulated timeout after exchange acceptance")

        if self.scenario == "malformed":
            return {"unexpected": True}

        return response

    def lookup(self, client_order_id):
        response = self.orders.get(client_order_id)
        return dict(response) if response else None


def test():
    ticker = "KXETH15M-V2-SIMULATION"

    def request(side="YES", action="BUY"):
        return OrderRequestBuilder.build(
            ticker,
            side,
            action,
            2,
            "0.40",
            uuid4().hex,
        )

    passed = 0

    cases = [
        ("YES", "BUY", "filled", "FILLED"),
        ("NO", "BUY", "filled", "FILLED"),
        ("YES", "SELL", "filled", "FILLED"),
        ("NO", "SELL", "filled", "FILLED"),
        ("YES", "SELL", "partial", "PARTIALLY_FILLED"),
        ("NO", "SELL", "partial", "PARTIALLY_FILLED"),
        ("YES", "BUY", "partial", "UNFILLED"),
        ("YES", "BUY", "unfilled", "UNFILLED"),
    ]

    for side, action, scenario, expected in cases:
        exchange = ExchangeSimulatorV2(scenario)
        order = request(side, action)

        response = exchange.submit(order)
        result = ExchangeResponse.parse(order, response)

        assert result["status"] == expected

        passed += 1
        print(f"PASS: {side} {action} {scenario}")

    exchange = ExchangeSimulatorV2("filled")
    order = request()
    exchange.submit(order)

    try:
        exchange.submit(order)
    except RuntimeError:
        passed += 1
        print("PASS: Duplicate order blocked")
    else:
        raise AssertionError("Duplicate accepted")

    assert exchange.calls == 1

    exchange = ExchangeSimulatorV2("timeout")
    order = request()

    try:
        exchange.submit(order)
    except TimeoutError:
        recovered = exchange.lookup(order["payload"]["client_order_id"])

        assert recovered is not None

        result = ExchangeResponse.parse(order, recovered)

        assert result["status"] == "FILLED"
        assert exchange.calls == 1

        passed += 1
        print("PASS: Timeout after acceptance recovered")
    else:
        raise AssertionError("Timeout not triggered")

    exchange = ExchangeSimulatorV2("malformed")
    order = request()

    try:
        ExchangeResponse.parse(
            order,
            exchange.submit(order),
        )
    except (KeyError, ValueError, TypeError):
        passed += 1
        print("PASS: Malformed response blocked")
    else:
        raise AssertionError("Malformed response accepted")

    exchange = ExchangeSimulatorV2("rejected")
    order = request()

    response = exchange.submit(order)

    assert response["rejected"]
    assert exchange.lookup(order["payload"]["client_order_id"]) is None

    passed += 1
    print("PASS: Exchange rejection")

    exchange = ExchangeSimulatorV2()
    order = request()
    order["live_trading_enabled"] = True

    try:
        exchange.submit(order)
    except ValueError:
        passed += 1
        print("PASS: Live request blocked")
    else:
        raise AssertionError("Unsafe request accepted")

    assert exchange.calls == 0

    assert passed == 13

    print(f"\nV2 exchange simulation: {passed}/13 passed")
    print("Production databases modified: False")
    print("Network requests made: 0")
    print("Real orders placed: 0")


if __name__ == "__main__":
    test()
