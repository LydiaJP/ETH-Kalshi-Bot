import re
import hashlib
from decimal import Decimal


class OrderRequestBuilder:
    ENDPOINT = "/trade-api/v2/portfolio/events/orders"

    @staticmethod
    def build(ticker, side, action, quantity, price, intent_id):

        if not isinstance(ticker, str) or not re.fullmatch(
            r"KXETH15M-[A-Z0-9-]+", ticker
        ):
            raise ValueError("Unsupported market.")

        side = side.upper()
        action = action.upper()

        if side not in ("YES", "NO"):
            raise ValueError("Invalid outcome side.")

        if action not in ("BUY", "SELL"):
            raise ValueError("Invalid order action.")

        if type(quantity) is not int or quantity < 1:
            raise ValueError("Invalid contract quantity.")

        price = Decimal(str(price))

        if not price.is_finite() or not 0 < price < 1:
            raise ValueError("Invalid contract price.")

        if price != price.quantize(Decimal("0.000001")):
            raise ValueError("Unsupported price precision.")

        if not isinstance(intent_id, str) or not intent_id.strip():
            raise ValueError("Missing order intent ID.")

        if side == "YES":
            api_side = "bid" if action == "BUY" else "ask"

            api_price = price

        else:
            api_side = "ask" if action == "BUY" else "bid"

            api_price = Decimal("1") - price

        client_order_id = (
            "eth-"
            + hashlib.sha256(
                f"{ticker}|{intent_id}|{side}|{action}".encode()
            ).hexdigest()[:48]
        )

        return {
            "method": "POST",
            "path": OrderRequestBuilder.ENDPOINT,
            "payload": {
                "ticker": ticker,
                "client_order_id": client_order_id,
                "side": api_side,
                "count": f"{quantity:.2f}",
                "price": format(api_price, ".6f"),
                "time_in_force": (
                    "immediate_or_cancel" if action == "SELL" else "fill_or_kill"
                ),
                "exchange_index": -1,
                "self_trade_prevention_type": "taker_at_cross",
                "cancel_order_on_pause": True,
                "reduce_only": action == "SELL",
            },
            "intent": {
                "side": side,
                "action": action,
                "quantity": quantity,
                "price": str(price),
                "intent_id": intent_id,
            },
            "mode": "simulation",
            "live_trading_enabled": False,
            "order_placed": False,
        }


def test():

    builder = OrderRequestBuilder()

    ticker = "KXETH15M-ORDER-TEST"

    cases = [
        ("YES", "BUY", "bid", "0.400000"),
        ("NO", "BUY", "ask", "0.600000"),
        ("YES", "SELL", "ask", "0.400000"),
        ("NO", "SELL", "bid", "0.600000"),
    ]

    passed = 0

    for side, action, api_side, api_price in cases:
        result = builder.build(ticker, side, action, 2, "0.40", f"test-{side}-{action}")

        payload = result["payload"]

        assert payload["side"] == api_side
        assert payload["price"] == api_price
        assert payload["count"] == "2.00"
        assert payload["reduce_only"] == (action == "SELL")
        assert result["order_placed"] is False

        passed += 1

        print(f"PASS: {action} {side} translation")

    first = builder.build(ticker, "YES", "BUY", 1, "0.40", "intent-1")

    second = builder.build(ticker, "YES", "BUY", 1, "0.40", "intent-1")

    assert first["payload"]["client_order_id"] == second["payload"]["client_order_id"]

    passed += 1
    print("PASS: Stable client order ID")

    invalid_cases = [
        ("OTHER-MARKET", "YES", "BUY", 1, "0.40", "test"),
        (ticker, "INVALID", "BUY", 1, "0.40", "test"),
        (ticker, "YES", "INVALID", 1, "0.40", "test"),
        (ticker, "YES", "BUY", 0, "0.40", "test"),
        (ticker, "YES", "BUY", 1, "1.00", "test"),
        (ticker, "YES", "BUY", 1, "NaN", "test"),
        (ticker, "YES", "BUY", 1, "0.40", ""),
    ]

    for arguments in invalid_cases:
        try:
            builder.build(*arguments)
        except ValueError:
            passed += 1
            print("PASS: Invalid request rejected")
        else:
            raise AssertionError("Invalid request accepted")

    assert first["live_trading_enabled"] is False
    assert first["order_placed"] is False

    passed += 1

    print("PASS: Simulation-only protection")

    print(f"\nOrder request tests: {passed}/13 passed")
    print("Network requests made: 0")
    print("Real orders placed: 0")


if __name__ == "__main__":
    test()
