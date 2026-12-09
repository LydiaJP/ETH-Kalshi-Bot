from decimal import Decimal


class ExchangeResponse:
    @staticmethod
    def number(value):
        result = Decimal(str(value))

        if not result.is_finite() or result < 0:
            raise ValueError("Invalid exchange number")

        return result

    @classmethod
    def parse(cls, request, response):
        payload = request["payload"]
        intent = request["intent"]

        if not isinstance(response, dict):
            raise TypeError("Invalid response")

        order_id = response["order_id"]

        if not isinstance(order_id, str) or not order_id.strip():
            raise ValueError("Missing exchange order ID")

        client_id = response.get("client_order_id")

        if client_id != payload["client_order_id"]:
            raise ValueError("Client order ID missing or mismatched")

        timestamp = response["ts_ms"]

        if type(timestamp) is not int or timestamp <= 0:
            raise ValueError("Invalid exchange timestamp")

        requested = cls.number(payload["count"])
        filled = cls.number(response["fill_count"])
        remaining = cls.number(response["remaining_count"])

        step = Decimal("0.01")

        if requested <= 0:
            raise ValueError("Invalid requested quantity")

        for quantity in (requested, filled, remaining):
            if quantity % step != 0:
                raise ValueError("Invalid fractional precision")

        if filled + remaining > requested:
            raise ValueError("Invalid fill quantities")

        if remaining != 0:
            raise ValueError("Unresolved remaining quantity")

        if payload["time_in_force"] == "fill_or_kill" and filled not in (
            Decimal(0),
            requested,
        ):
            raise ValueError("Unexpected partial FOK fill")

        price = Decimal(0)
        fee = Decimal(0)

        if filled > 0:
            yes_price = cls.number(response["average_fill_price"])

            if not 0 < yes_price < 1:
                raise ValueError("Invalid fill price")

            price = yes_price if intent["side"] == "YES" else Decimal(1) - yes_price

            limit = cls.number(intent["price"])

            if intent["action"] == "BUY" and price > limit:
                raise ValueError("Buy price exceeds limit")

            if intent["action"] == "SELL" and price < limit:
                raise ValueError("Sell price below limit")

            fee = cls.number(response["average_fee_paid"]) * filled

        gross = filled * price

        cash_change = -(gross + fee) if intent["action"] == "BUY" else gross - fee

        status = (
            "UNFILLED"
            if filled == 0
            else "FILLED"
            if filled == requested
            else "PARTIALLY_FILLED"
        )

        return {
            "order_id": order_id,
            "client_order_id": client_id,
            "ticker": payload["ticker"],
            "side": intent["side"],
            "action": intent["action"],
            "status": status,
            "requested_quantity": str(requested),
            "filled_quantity": str(filled),
            "unfilled_quantity": str(requested - filled),
            "average_fill_price": str(price),
            "estimated_total_fee": str(fee),
            "gross_amount": str(gross),
            "estimated_cash_change": str(cash_change),
            "exchange_timestamp_ms": timestamp,
            "requires_reconciliation": True,
        }


def test():
    from src.order_requests import OrderRequestBuilder

    ticker = "KXETH15M-RESPONSE-TEST"

    cases = [
        ("YES", "BUY", "0.40", "2.00", "0.39"),
        ("NO", "BUY", "0.40", "2.00", "0.61"),
        ("YES", "SELL", "0.40", "1.00", "0.42"),
        ("NO", "SELL", "0.40", "1.00", "0.58"),
    ]

    for side, action, limit, count, price in cases:
        request = OrderRequestBuilder.build(
            ticker, side, action, 2, limit, f"{side}-{action}"
        )

        response = {
            "order_id": "synthetic-test-order",
            "client_order_id": request["payload"]["client_order_id"],
            "fill_count": count,
            "remaining_count": "0.00",
            "average_fill_price": price,
            "average_fee_paid": "0.01",
            "ts_ms": 1796689866000,
        }

        result = ExchangeResponse.parse(request, response)

        expected = "FILLED" if action == "BUY" else "PARTIALLY_FILLED"

        assert result["status"] == expected

        print(
            f"PASS: {action} {side} | "
            f"{result['status']} | "
            f"Cash change: "
            f"{result['estimated_cash_change']}"
        )

    print("\nResponse validation tests: 4/4 passed")
    print("Network requests made: 0")
    print("Real orders placed: 0")


if __name__ == "__main__":
    test()
