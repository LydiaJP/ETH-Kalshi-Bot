from decimal import Decimal


class MarketPriceValidator:
    @staticmethod
    def validate(price, market):
        price = Decimal(str(price))

        if not price.is_finite() or not 0 < price < 1:
            return False

        if market.get("exchange_index") != 2:
            return False

        if market.get("status") != "active":
            return False

        for item in market.get("price_ranges", []):
            start = Decimal(item["start"])
            end = Decimal(item["end"])
            step = Decimal(item["step"])

            if step <= 0:
                return False

            if start <= price <= end:
                if (price - start) % step == 0:
                    return True

        return False


def test():
    market = {
        "exchange_index": 2,
        "status": "active",
        "price_ranges": [
            {"start": "0", "end": "0.10", "step": "0.001"},
            {"start": "0.10", "end": "0.90", "step": "0.01"},
            {"start": "0.90", "end": "1", "step": "0.001"},
        ],
    }

    cases = [
        ("0.001", True),
        ("0.095", True),
        ("0.10", True),
        ("0.15", True),
        ("0.155", False),
        ("0.50", True),
        ("0.75", True),
        ("0.755", False),
        ("0.90", True),
        ("0.955", True),
        ("0.999", True),
        ("0", False),
        ("1", False),
        ("NaN", False),
    ]

    for price, expected in cases:
        result = MarketPriceValidator.validate(price, market)
        assert result == expected, price
        print(f"PASS: {price} -> {result}")

    assert not MarketPriceValidator.validate("0.40", {**market, "exchange_index": 0})

    assert not MarketPriceValidator.validate("0.40", {**market, "status": "closed"})

    print("\nMarket validation: 16/16 passed")
    print("Real orders placed: 0")


if __name__ == "__main__":
    test()
