from decimal import Decimal, InvalidOperation

from src.order_requests import OrderRequestBuilder
from src.market_price_validator import MarketPriceValidator


class FractionalOrderBuilder:
    @staticmethod
    def build(ticker, side, action, quantity, price, intent_id, market):
        try:
            quantity = Decimal(str(quantity))
            price = Decimal(str(price))
        except (InvalidOperation, ValueError, TypeError) as exc:
            raise ValueError("Invalid numeric input") from exc

        if not quantity.is_finite() or quantity < Decimal("0.01"):
            raise ValueError("Invalid quantity")

        if quantity != quantity.quantize(Decimal("0.01")):
            raise ValueError("Unsupported quantity precision")

        if not price.is_finite() or not 0 < price < 1:
            raise ValueError("Invalid price")

        if price != price.quantize(Decimal("0.0001")):
            raise ValueError("Unsupported price precision")

        if market.get("ticker") != ticker:
            raise ValueError("Market ticker mismatch")

        if not MarketPriceValidator.validate(price, market):
            raise ValueError("Invalid market price")

        request = OrderRequestBuilder.build(
            ticker,
            side,
            action,
            1,
            price,
            intent_id,
        )

        api_price = Decimal(request["payload"]["price"])

        if not MarketPriceValidator.validate(api_price, market):
            raise ValueError("Invalid translated price")

        request["payload"]["count"] = format(quantity, ".2f")
        request["payload"]["price"] = format(api_price, ".4f")
        request["intent"]["quantity"] = format(quantity, ".2f")

        return request


def test():
    ticker = "KXETH15M-FRACTIONAL-TEST"

    market = {
        "ticker": ticker,
        "exchange_index": 2,
        "status": "active",
        "price_ranges": [
            {"start": "0", "end": "0.10", "step": "0.001"},
            {"start": "0.10", "end": "0.90", "step": "0.01"},
            {"start": "0.90", "end": "1", "step": "0.001"},
        ],
    }

    def build(quantity, price="0.40", side="YES", action="BUY"):
        return FractionalOrderBuilder.build(
            ticker,
            side,
            action,
            quantity,
            price,
            "fractional-test",
            market,
        )

    passed = 0

    for quantity in ("0.01", "0.25", "0.50", "1.00", "2.75"):
        request = build(quantity)

        assert request["payload"]["count"] == quantity
        assert request["payload"]["price"] == "0.4000"
        assert request["live_trading_enabled"] is False
        assert request["order_placed"] is False

        passed += 1
        print(f"PASS: Quantity {quantity}")

    for quantity in ("0", "-0.01", "0.001", "NaN", "Infinity"):
        try:
            build(quantity)
        except ValueError:
            passed += 1
            print(f"PASS: Invalid quantity {quantity} rejected")
        else:
            raise AssertionError("Invalid quantity accepted")

    for price in ("0.405", "0.0001", "1.00"):
        try:
            build("0.25", price)
        except ValueError:
            passed += 1
            print(f"PASS: Invalid price {price} rejected")
        else:
            raise AssertionError("Invalid price accepted")

    request = build("0.25", side="NO")

    assert request["payload"]["side"] == "ask"
    assert request["payload"]["price"] == "0.6000"

    passed += 1
    print("PASS: Fractional NO purchase")

    request = build("0.25", side="YES", action="SELL")

    assert request["payload"]["reduce_only"] is True
    assert request["payload"]["time_in_force"] == "immediate_or_cancel"

    passed += 1
    print("PASS: Fractional reduce-only exit")

    assert passed == 15

    print(f"\nFractional order tests: {passed}/15 passed")
    print("Network requests made: 0")
    print("Real orders placed: 0")


if __name__ == "__main__":
    test()
