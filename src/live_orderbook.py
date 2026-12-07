
from decimal import Decimal
from datetime import datetime, timezone


class LiveOrderBook:

    MAX_AGE_SECONDS = 2.0

    def __init__(self, ticker):
        self.ticker = ticker
        self.reset()

    def reset(self):
        self.yes = {}
        self.no = {}
        self.sequence = None
        self.sid = None
        self.updated_at = None
        self.ready = False

    @staticmethod
    def decimal(value):
        number = Decimal(str(value))

        if not number.is_finite():
            raise ValueError("Invalid numeric value.")

        return number

    @classmethod
    def price(cls, value):
        price = cls.decimal(value)

        if not 0 < price < 1:
            raise ValueError("Invalid price.")

        return price

    @classmethod
    def parse_levels(cls, levels):
        result = {}

        for price, quantity in levels:
            price = cls.price(price)
            quantity = cls.decimal(quantity)

            if quantity < 0:
                raise ValueError("Negative liquidity.")

            if price in result:
                raise ValueError("Duplicate price level.")

            if quantity > 0:
                result[price] = quantity

        return result

    def validate(self):
        if self.yes and self.no:
            if max(self.yes) + max(self.no) > 1:
                raise ValueError("Crossed order book.")

    def apply(self, message):
        try:
            kind = message.get("type")

            if kind not in (
                "orderbook_snapshot",
                "orderbook_delta",
            ):
                return False

            data = message["msg"]

            if data.get("market_ticker") != self.ticker:
                return False

            sequence = message["seq"]
            sid = message["sid"]

            if not isinstance(sequence, int):
                raise ValueError("Invalid sequence.")

            if kind == "orderbook_snapshot":

                self.ready = False

                self.yes = self.parse_levels(
                    data["yes_dollars_fp"]
                )

                self.no = self.parse_levels(
                    data["no_dollars_fp"]
                )

                self.sid = sid

            else:

                if not self.ready:
                    raise RuntimeError(
                        "Snapshot required."
                    )

                if sid != self.sid:
                    raise RuntimeError(
                        "Subscription mismatch."
                    )

                if sequence != self.sequence + 1:
                    raise RuntimeError(
                        "Order book sequence gap."
                    )

                side = data["side"]

                if side not in ("yes", "no"):
                    raise ValueError("Invalid side.")

                book = (
                    self.yes
                    if side == "yes"
                    else self.no
                )

                price = self.price(
                    data["price_dollars"]
                )

                delta = self.decimal(
                    data["delta_fp"]
                )

                quantity = (
                    book.get(price, Decimal("0"))
                    + delta
                )

                if quantity < 0:
                    raise ValueError(
                        "Negative resulting liquidity."
                    )

                if quantity == 0:
                    book.pop(price, None)
                else:
                    book[price] = quantity

            self.validate()

            self.sequence = sequence

            self.updated_at = datetime.now(
                timezone.utc
            )

            self.ready = True

            return True

        except Exception:
            self.reset()
            raise

    def summary(self):

        now = datetime.now(timezone.utc)

        age = (
            (now - self.updated_at).total_seconds()
            if self.updated_at else None
        )

        yes_bid = max(self.yes, default=None)
        no_bid = max(self.no, default=None)

        yes_ask = (
            Decimal("1") - no_bid
            if no_bid is not None else None
        )

        no_ask = (
            Decimal("1") - yes_bid
            if yes_bid is not None else None
        )

        spread = (
            yes_ask - yes_bid
            if yes_ask is not None
            and yes_bid is not None
            else None
        )

        yes_levels = sorted(
            self.yes.items(), reverse=True
        )

        no_levels = sorted(
            self.no.items(), reverse=True
        )

        yes_depth = sum(
            q for _, q in yes_levels[:10]
        )

        no_depth = sum(
            q for _, q in no_levels[:10]
        )

        total = yes_depth + no_depth

        imbalance = (
            (yes_depth - no_depth) / total
            if total else None
        )

        def number(value):
            return (
                float(value)
                if value is not None else None
            )

        return {
            "ticker": self.ticker,
            "ready": self.ready,
            "sequence": self.sequence,
            "updated_at": (
                self.updated_at.isoformat()
                if self.updated_at else None
            ),
            "age_seconds": age,
            "fresh": (
                self.ready
                and age is not None
                and 0 <= age <= self.MAX_AGE_SECONDS
            ),
            "yes_bid": number(yes_bid),
            "yes_ask": number(yes_ask),
            "no_bid": number(no_bid),
            "no_ask": number(no_ask),
            "spread": number(spread),
            "yes_depth_10": number(yes_depth),
            "no_depth_10": number(no_depth),
            "imbalance": number(imbalance),
            "yes_levels": [
                [str(p), str(q)]
                for p, q in yes_levels
            ],
            "no_levels": [
                [str(p), str(q)]
                for p, q in no_levels
            ],
            "live_trading_enabled": False,
        }


def self_test():

    book = LiveOrderBook("KXETH15M-TEST")

    snapshot = {
        "type": "orderbook_snapshot",
        "sid": 1,
        "seq": 1,
        "msg": {
            "market_ticker": book.ticker,
            "yes_dollars_fp": [
                ["0.4500", "100.25"],
                ["0.4600", "50.50"],
            ],
            "no_dollars_fp": [
                ["0.5200", "80.75"],
                ["0.5300", "20.25"],
            ],
        },
    }

    book.apply(snapshot)

    assert book.ready
    print("PASS: Snapshot reconstruction")

    summary = book.summary()

    assert summary["yes_bid"] == 0.46
    assert summary["yes_ask"] == 0.47
    assert summary["no_bid"] == 0.53
    assert summary["no_ask"] == 0.54

    print("PASS: Bid and ask calculation")

    assert summary["spread"] == 0.01
    print("PASS: Spread calculation")

    assert book.yes[Decimal("0.45")] == Decimal(
        "100.25"
    )
    print("PASS: Fractional liquidity preserved")

    delta = {
        "type": "orderbook_delta",
        "sid": 1,
        "seq": 2,
        "msg": {
            "market_ticker": book.ticker,
            "side": "yes",
            "price_dollars": "0.4600",
            "delta_fp": "-10.25",
        },
    }

    book.apply(delta)

    assert book.yes[Decimal("0.46")] == Decimal(
        "40.25"
    )

    print("PASS: Incremental quantity update")

    delta["seq"] = 3
    delta["msg"]["delta_fp"] = "-40.25"

    book.apply(delta)

    assert Decimal("0.46") not in book.yes

    print("PASS: Empty price level removed")

    delta["seq"] = 5

    try:
        book.apply(delta)
    except RuntimeError:
        assert not book.ready
        print("PASS: Sequence gap invalidates book")
    else:
        raise AssertionError("Sequence gap accepted.")

    book.apply(snapshot)

    delta["seq"] = 2
    delta["msg"]["delta_fp"] = "-1000"

    try:
        book.apply(delta)
    except ValueError:
        assert not book.ready
        print("PASS: Negative liquidity rejected")
    else:
        raise AssertionError("Negative liquidity accepted.")

    book.apply(snapshot)

    delta["msg"]["price_dollars"] = "0.60"
    delta["msg"]["delta_fp"] = "10"

    try:
        book.apply(delta)
    except ValueError:
        assert not book.ready
        print("PASS: Crossed order book rejected")
    else:
        raise AssertionError("Crossed book accepted.")

    print("\nORDER BOOK TESTS PASSED: 9/9")
    print("Live trading: DISABLED")


if __name__ == "__main__":
    self_test()
