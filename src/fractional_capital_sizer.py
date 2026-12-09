from decimal import Decimal, ROUND_DOWN, ROUND_UP

from src.demo_policy import MAX_ALLOCATION, MIN_EDGE


class FractionalCapitalSizer:
    ALLOCATION = MAX_ALLOCATION
    KELLY_FRACTION = Decimal("0.25")
    FEE_RATE = Decimal("0.07")
    MINIMUM_EDGE = MIN_EDGE
    QUANTITY_STEP = Decimal("0.01")

    @classmethod
    def estimate_fee(cls, quantity, price, fee_rate=None):
        fee = (cls.FEE_RATE if fee_rate is None else fee_rate) * quantity * price * (1 - price)

        return fee.quantize(
            Decimal("0.01"),
            rounding=ROUND_UP,
        )

    @classmethod
    def calculate(
        cls,
        cash,
        probability,
        price,
        daily_remaining,
        total_remaining,
        *,
        max_quantity=None,
        allocation=MAX_ALLOCATION,
        minimum_edge=MIN_EDGE,
        quantity_step=QUANTITY_STEP,
        fee_rate=None,
    ):
        cash, probability, price, daily_remaining, total_remaining = (
            Decimal(str(value))
            for value in (
                cash,
                probability,
                price,
                daily_remaining,
                total_remaining,
            )
        )

        def reject(reason):
            return {
                "approved": False,
                "reason": reason,
                "quantity": "0.00",
                "live_trading_enabled": False,
            }

        values = (
            cash,
            probability,
            price,
            daily_remaining,
            total_remaining,
        )

        if not all(value.is_finite() for value in values):
            return reject("INVALID_INPUT")

        if not 0 < price < 1 or not 0 <= probability <= 1:
            return reject("INVALID_PRICE_OR_PROBABILITY")

        if min(cash, daily_remaining, total_remaining) <= 0:
            return reject("RISK_LIMIT_REACHED")

        if probability < Decimal("0.50"):
            return reject("INSUFFICIENT_PROBABILITY")

        if probability - price < minimum_edge:
            return reject("INSUFFICIENT_EDGE")

        kelly = max(
            Decimal(0),
            (probability - price) / (1 - price),
        )

        budget = min(
            cash,
            cash * allocation,
            cash * cls.KELLY_FRACTION * kelly,
            daily_remaining,
            total_remaining,
        )

        quantity = (budget / price).quantize(
            quantity_step,
            rounding=ROUND_DOWN,
        )

        if max_quantity is not None:
            quantity = min(quantity, Decimal(str(max_quantity)).quantize(
                quantity_step, rounding=ROUND_DOWN,
            ))

        while quantity >= quantity_step:
            fee = cls.estimate_fee(quantity, price, fee_rate)
            cost = quantity * price + fee
            expected_profit = quantity * probability - cost
            net_edge = expected_profit / quantity

            if cost <= budget and net_edge >= minimum_edge:
                return {
                    "approved": True,
                    "reason": "FRACTIONAL_SIZE_VALIDATED",
                    "quantity": str(quantity),
                    "price": str(price),
                    "probability": str(probability),
                    "budget": str(budget),
                    "estimated_fee": str(fee),
                    "estimated_cost": str(cost),
                    "expected_profit": str(expected_profit),
                    "net_edge": str(net_edge),
                    "maximum_loss": str(cost),
                    "remaining_cash": str(cash - cost),
                    "mode": "simulation",
                    "live_trading_enabled": False,
                }

            quantity -= quantity_step

        return reject("NO_AFFORDABLE_POSITIVE_EDGE")


def test():
    cases = [
        ("2.533", "0.75", "0.40", "0.50", "0.80", True),
        ("2.533", "0.85", "0.50", "0.50", "0.80", True),
        ("17.0232", "0.75", "0.40", "3", "5", True),
        ("2.533", "0.52", "0.50", "0.50", "0.80", False),
        ("0", "0.75", "0.40", "0.50", "0.80", False),
        ("2.533", "0.75", "0.40", "0", "0.80", False),
        ("2.533", "0.75", "0.40", "0.50", "0", False),
        ("2.533", "NaN", "0.40", "0.50", "0.80", False),
        ("2.533", "0.75", "1.00", "0.50", "0.80", False),
        ("0.01", "0.75", "0.40", "0.50", "0.80", False),
    ]

    for index, case in enumerate(cases, 1):
        result = FractionalCapitalSizer.calculate(*case[:-1])

        assert result["approved"] == case[-1], result

        if result["approved"]:
            assert Decimal(result["estimated_cost"]) <= Decimal(result["budget"])

            assert Decimal(result["net_edge"]) >= Decimal("0.075")

            assert Decimal(result["remaining_cash"]) >= 0

        assert result["live_trading_enabled"] is False

        print(
            f"PASS: Test {index} | {result['reason']} | Quantity: {result['quantity']}"
        )

    print("\nFractional capital sizing: 10/10 passed")
    print("Network requests made: 0")
    print("Real orders placed: 0")


if __name__ == "__main__":
    test()
