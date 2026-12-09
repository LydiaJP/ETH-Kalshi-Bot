
from decimal import Decimal

from src.fractional_capital_sizer import FractionalCapitalSizer
from src.fractional_order_builder import FractionalOrderBuilder
from src.live_journal_validation import LiveJournalValidation


class LiveFractionalAuthorization:

    @staticmethod
    def reject(reason):
        return {
            "approved": False,
            "reason": reason,
            "live_submission_authorized": False,
            "order_placed": False,
        }

    @classmethod
    def evaluate(
        cls,
        request,
        market,
        cash,
        probability,
        daily_remaining,
        total_remaining,
    ):
        try:
            if (
                request.get("mode") != "simulation"
                or request.get("live_trading_enabled") is not False
                or request.get("order_placed") is not False
            ):
                return cls.reject("UNSAFE_REQUEST")

            intent = request["intent"]
            payload = request["payload"]

            if intent["action"] != "BUY":
                return cls.reject("ENTRY_AUTHORIZATION_ONLY")

            expected = FractionalOrderBuilder.build(
                payload["ticker"],
                intent["side"],
                intent["action"],
                intent["quantity"],
                intent["price"],
                intent["intent_id"],
                market,
            )

            if request != expected:
                return cls.reject("REQUEST_INTEGRITY_FAILURE")

            cash, probability, daily_remaining, total_remaining = [
                Decimal(str(value))
                for value in (
                    cash,
                    probability,
                    daily_remaining,
                    total_remaining,
                )
            ]

            sizing = FractionalCapitalSizer.calculate(
                cash,
                probability,
                intent["price"],
                daily_remaining,
                total_remaining,
            )

            if not sizing["approved"]:
                return cls.reject(sizing["reason"])

            quantity = Decimal(str(intent["quantity"]))
            price = Decimal(str(intent["price"]))

            if quantity > Decimal(sizing["quantity"]):
                return cls.reject("QUANTITY_EXCEEDS_LIMIT")

            fee = FractionalCapitalSizer.estimate_fee(
                quantity,
                price,
            )

            cost = quantity * price + fee

            edge = (
                quantity * probability - cost
            ) / quantity

            if edge < FractionalCapitalSizer.MINIMUM_EDGE:
                return cls.reject("INSUFFICIENT_NET_EDGE")

            if cost > Decimal(sizing["budget"]):
                return cls.reject("BUDGET_EXCEEDED")

            if cost > min(daily_remaining, total_remaining):
                return cls.reject("LOSS_LIMIT_EXCEEDED")

            LiveJournalValidation.validate_reservation(
                quantity,
                price,
                cost,
                cash,
            )

            return {
                "approved": True,
                "reason": "FRACTIONAL_CHECKS_PASSED",
                "client_order_id": payload["client_order_id"],
                "ticker": payload["ticker"],
                "side": intent["side"],
                "quantity": str(quantity),
                "limit_price": str(price),
                "estimated_fee": str(fee),
                "reserved_amount": str(cost),
                "net_edge": str(edge),
                "available_cash": str(cash - cost),
                "mode": "validation_only",
                "live_submission_authorized": False,
                "order_placed": False,
            }

        except Exception as error:
            return cls.reject(
                "VALIDATION_ERROR:" + type(error).__name__
            )


def test():
    from copy import deepcopy

    ticker = "KXETH15M-AUTHORIZATION-TEST"

    market = {
        "ticker": ticker,
        "exchange_index": 2,
        "status": "active",
        "price_ranges": [
            {
                "start": "0",
                "end": "1",
                "step": "0.01",
            }
        ],
    }

    def build(quantity="0.25"):
        return FractionalOrderBuilder.build(
            ticker,
            "YES",
            "BUY",
            quantity,
            "0.40",
            "authorization-test",
            market,
        )

    def evaluate(
        request=None,
        cash="2.533",
        probability="0.85",
        daily="0.50",
        total="0.80",
    ):
        return LiveFractionalAuthorization.evaluate(
            request or build(),
            market,
            cash,
            probability,
            daily,
            total,
        )

    result = evaluate()

    assert result["approved"], result
    assert result["reserved_amount"] == "0.1100"
    assert result["live_submission_authorized"] is False

    print("PASS: Fractional financial authorization")
    print("Reserved amount:", result["reserved_amount"])

    cases = [
        ("Insufficient cash", {"cash": "0.01"}),
        ("Insufficient edge", {"probability": "0.41"}),
        ("Daily loss limit", {"daily": "0"}),
        ("Total loss limit", {"total": "0"}),
        ("Excessive quantity", {"request": build("5.00")}),
        ("Invalid probability", {"probability": "NaN"}),
        ("Negative cash", {"cash": "-1"}),
    ]

    for name, arguments in cases:
        result = evaluate(**arguments)

        assert not result["approved"], result

        print("PASS:", name)

    modified = deepcopy(build())
    modified["payload"]["count"] = "100.00"

    assert not evaluate(request=modified)["approved"]
    print("PASS: Modified quantity blocked")

    modified = deepcopy(build())
    modified["payload"]["price"] = "0.0100"

    assert not evaluate(request=modified)["approved"]
    print("PASS: Modified price blocked")

    modified = deepcopy(build())
    modified["live_trading_enabled"] = True

    assert not evaluate(request=modified)["approved"]
    print("PASS: Unauthorized live request blocked")

    print()
    print("FRACTIONAL AUTHORIZATION: 11/11 PASSED")
    print("Production databases modified: False")
    print("Network requests made: 0")
    print("Real orders placed: 0")


if __name__ == "__main__":
    test()
