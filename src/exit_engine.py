"""
Intelligent paper-trading exit evaluation.

Evaluates whether selling an existing position
has greater estimated value than holding it.

No real orders or database mutations.
"""

import argparse
import math

from decimal import Decimal, ROUND_CEILING

import pandas as pd

from src.stream_execution import read_book, StreamUnavailable


class ExitEngine:
    MINIMUM_EXIT_EDGE = 0.03
    STOP_LOSS_FRACTION = 0.50
    EXIT_SLIPPAGE = 0.01
    MAX_BOOK_AGE = 2
    MAX_PREDICTION_AGE = 30
    MINIMUM_HOLD_SECONDS = 30
    FEE_RATE = Decimal("0.07")

    @staticmethod
    def utc_now():

        return pd.Timestamp.now(tz="UTC")

    @staticmethod
    def hold(reason, **details):

        return {
            "approved": False,
            "action": "HOLD",
            "reason": reason,
            "mode": "paper",
            "live_trading_enabled": False,
            "order_placed": False,
            **details,
        }

    @classmethod
    def calculate_fee(cls, quantity, price):

        p = Decimal(str(price))
        q = Decimal(str(quantity))

        fee = cls.FEE_RATE * q * p * (1 - p)

        return float(fee.quantize(Decimal("0.01"), rounding=ROUND_CEILING))

    @staticmethod
    def valid_price(value):

        return math.isfinite(value) and 0 < value < 1

    def evaluate(self, trade, prediction, book, now=None):

        try:
            now = self.utc_now() if now is None else pd.Timestamp(now)

            if trade["status"] != "OPEN":
                return self.hold("POSITION_NOT_OPEN")

            if prediction.get("ready") is not True:
                return self.hold("PREDICTION_NOT_READY")

            if prediction.get("prediction_parity_passed") is not True:
                return self.hold("PREDICTION_PARITY_FAILED")

            if (
                prediction.get("mode") != "paper"
                or prediction.get("live_trading_enabled") is not False
            ):
                return self.hold("UNSAFE_PREDICTION_MODE")

            ticker = trade["ticker"]

            if prediction["ticker"] != ticker or book["ticker"] != ticker:
                return self.hold("TICKER_MISMATCH")

            end = pd.Timestamp(trade["contract_end"])

            if pd.Timestamp(prediction["contract_end"]) != end:
                return self.hold("CONTRACT_END_MISMATCH")

            opened = pd.Timestamp(trade["opened_at"])

            decision = pd.Timestamp(prediction["decision_time"])

            generated = pd.Timestamp(prediction["timestamp"])

            received = pd.Timestamp(book["received_at"])

            if now >= end:
                return self.hold("AWAIT_OFFICIAL_SETTLEMENT")

            if not decision <= generated <= now:
                return self.hold("INVALID_PREDICTION_TIMING")

            prediction_age = (now - decision).total_seconds()

            book_age = (now - received).total_seconds()

            holding_seconds = (now - opened).total_seconds()

            if not (0 <= prediction_age <= self.MAX_PREDICTION_AGE):
                return self.hold("STALE_PREDICTION")

            if not (0 <= book_age <= self.MAX_BOOK_AGE):
                return self.hold("STALE_ORDERBOOK")

            if holding_seconds < (self.MINIMUM_HOLD_SECONDS):
                return self.hold("MINIMUM_HOLD_PERIOD")

            side = trade["side"]

            if side not in ("YES", "NO"):
                return self.hold("INVALID_POSITION_SIDE")

            quantity_decimal = Decimal(str(trade["quantity"]))

            if (
                not quantity_decimal.is_finite()
                or quantity_decimal <= 0
                or quantity_decimal % Decimal("0.01") != 0
            ):
                return self.hold("INVALID_QUANTITY")

            quantity = float(quantity_decimal)

            if quantity <= 0:
                return self.hold("INVALID_QUANTITY")

            cost = trade["cost_units"] / 100_000_000

            if not math.isfinite(cost) or cost <= 0:
                return self.hold("INVALID_POSITION_COST")

            # -------------------------------------
            # REFRESHED MODEL PROBABILITY
            # -------------------------------------

            combined = float(prediction["probability_combined"])

            market = float(prediction["probability_raw_market"])

            if not (0 <= combined <= 1 and 0 <= market <= 1):
                return self.hold("INVALID_PROBABILITY")

            if side == "NO":
                combined = 1 - combined
                market = 1 - market

            # Conservative experimental blend.
            # Market receives greater weight because
            # it has performed better in forward tests.

            probability = 0.40 * combined + 0.60 * market

            # -------------------------------------
            # EXECUTABLE EXIT PRICE
            # -------------------------------------

            bid = float(book[side.lower() + "_bid"])

            if not self.valid_price(bid):
                return self.hold("INVALID_EXIT_BID")

            exit_price = float(Decimal(str(bid)) - Decimal(str(self.EXIT_SLIPPAGE)))

            if not self.valid_price(exit_price):
                return self.hold("EXIT_PRICE_TOO_LOW")

            # YES bids correspond to 1 - NO asks.
            # NO bids correspond to 1 - YES asks.

            opposite = "no" if side == "YES" else "yes"

            available_depth = Decimal("0")

            for ask_price, ask_quantity in book[opposite + "_asks"]:
                level = Decimal(str(ask_price))
                depth = Decimal(str(ask_quantity))

                if (
                    not level.is_finite()
                    or not depth.is_finite()
                    or not 0 < level < 1
                    or depth < 0
                ):
                    return self.hold("INVALID_DEPTH_LEVEL")

                bid_level = Decimal("1") - level

                if bid_level >= Decimal(str(exit_price)):
                    available_depth += depth

            if available_depth < quantity:
                return self.hold("INSUFFICIENT_EXIT_LIQUIDITY")

            # -------------------------------------
            # EXIT ECONOMICS
            # -------------------------------------

            fee = self.calculate_fee(quantity, exit_price)

            gross_proceeds = quantity * exit_price

            net_proceeds = gross_proceeds - fee

            if net_proceeds <= 0:
                return self.hold("NONPOSITIVE_EXIT_PROCEEDS")

            expected_hold_value = quantity * probability

            exit_advantage = net_proceeds - expected_hold_value

            exit_edge = exit_advantage / quantity

            realized_profit = net_proceeds - cost

            expected_hold_profit = expected_hold_value - cost

            details = {
                "timestamp": now.isoformat(),
                "trade_id": trade["trade_id"],
                "account_id": trade["account_id"],
                "ticker": ticker,
                "side": side,
                "quantity": quantity,
                "entry_price": trade["entry_price"],
                "entry_cost": cost,
                "current_bid": bid,
                "exit_price": exit_price,
                "exit_fee": fee,
                "gross_proceeds": gross_proceeds,
                "net_proceeds": net_proceeds,
                "combined_probability": combined,
                "market_probability": market,
                "estimated_probability": probability,
                "expected_hold_value": (expected_hold_value),
                "expected_hold_profit": (expected_hold_profit),
                "exit_advantage": exit_advantage,
                "exit_edge": exit_edge,
                "potential_realized_profit": (realized_profit),
                "potential_return": (realized_profit / cost),
                "available_depth": float(available_depth),
                "seconds_remaining": (end - now).total_seconds(),
                "holding_seconds": holding_seconds,
                "prediction_age_seconds": (prediction_age),
                "book_age_seconds": book_age,
                "book_received_at": (received.isoformat()),
                "book_sequence": book.get("sequence"),
            }

            stop_loss_triggered = (
                net_proceeds <= cost * (1 - self.STOP_LOSS_FRACTION)
            )

            details["stop_loss_triggered"] = stop_loss_triggered

            if stop_loss_triggered:
                return {
                    "approved": True,
                    "action": "PAPER_SELL_CANDIDATE",
                    "reason": "STOP_LOSS_TRIGGERED",
                    "mode": "paper",
                    "live_trading_enabled": False,
                    "order_placed": False,
                    **details,
                }

            if exit_edge < self.MINIMUM_EXIT_EDGE:
                return self.hold("HOLD_VALUE_PREFERRED", **details)

            reason = (
                "INTELLIGENT_PROFIT_TAKING"
                if realized_profit > 0
                else "INTELLIGENT_LOSS_MITIGATION"
            )

            return {
                "approved": True,
                "action": "PAPER_SELL_CANDIDATE",
                "reason": reason,
                "mode": "paper",
                "live_trading_enabled": False,
                "order_placed": False,
                **details,
            }

        except (KeyError, ValueError, TypeError, ArithmeticError):
            return self.hold("INVALID_EXIT_INPUT")

    def evaluate_live(self, trade, prediction):

        try:
            book = read_book(trade["ticker"], trade["contract_end"])

        except StreamUnavailable:
            return self.hold("ORDERBOOK_UNAVAILABLE")

        return self.evaluate(trade, prediction, book)


# =============================================
# OFFLINE TESTS
# =============================================


def test():

    engine = ExitEngine()

    now = pd.Timestamp("2026-12-07T12:05:15Z")

    trade = {
        "trade_id": 1,
        "account_id": "B5",
        "ticker": "KXETH15M-EXIT-TEST",
        "status": "OPEN",
        "side": "YES",
        "quantity": 2,
        "entry_price": 0.40,
        "cost_units": 84_000_000,
        "opened_at": ("2026-12-07T12:03:00Z"),
        "contract_end": ("2026-12-07T12:15:00Z"),
    }

    prediction = {
        "ready": True,
        "prediction_parity_passed": True,
        "mode": "paper",
        "live_trading_enabled": False,
        "ticker": trade["ticker"],
        "contract_end": trade["contract_end"],
        "timestamp": now.isoformat(),
        "decision_time": ("2026-12-07T12:05:00Z"),
        "probability_combined": 0.45,
        "probability_raw_market": 0.75,
    }

    book = {
        "ticker": trade["ticker"],
        "received_at": now.isoformat(),
        "sequence": 100,
        "yes_bid": 0.75,
        "no_bid": 0.24,
        "yes_asks": [["0.76", "100"]],
        "no_asks": [["0.25", "100"]],
    }

    # 1. Profitable early exit

    result = engine.evaluate(trade, prediction, book, now)

    assert result["approved"], result

    assert result["reason"] == ("INTELLIGENT_PROFIT_TAKING")

    assert result["potential_realized_profit"] > 0

    print("PASS: Intelligent profit taking")

    # 2. Hold when probability remains strong

    result = engine.evaluate(
        trade, dict(prediction, probability_combined=0.95), book, now
    )

    assert not result["approved"]

    assert result["reason"] == ("HOLD_VALUE_PREFERRED")

    print("PASS: High-value position retained")

    # 3. Loss mitigation

    losing_trade = dict(trade, entry_price=0.60, cost_units=124_000_000)

    lower_prediction = dict(
        prediction, probability_combined=0.05, probability_raw_market=0.35
    )

    lower_book = dict(
        book,
        yes_bid=0.35,
        no_bid=0.64,
        yes_asks=[["0.36", "100"]],
        no_asks=[["0.65", "100"]],
    )

    result = engine.evaluate(losing_trade, lower_prediction, lower_book, now)

    assert result["approved"], result

    assert result["reason"] == ("INTELLIGENT_LOSS_MITIGATION")

    print("PASS: Intelligent loss mitigation")

    # 4. Stale prediction

    result = engine.evaluate(
        trade, dict(prediction, decision_time=("2026-12-07T12:04:00Z")), book, now
    )

    assert result["reason"] == ("STALE_PREDICTION")

    print("PASS: Stale prediction rejected")

    # 5. Stale order book

    result = engine.evaluate(
        trade,
        prediction,
        dict(book, received_at=(now - pd.Timedelta(seconds=3)).isoformat()),
        now,
    )

    assert result["reason"] == ("STALE_ORDERBOOK")

    print("PASS: Stale order book rejected")

    # 6. Insufficient liquidity

    result = engine.evaluate(
        trade, prediction, dict(book, no_asks=[["0.25", "1"]]), now
    )

    assert result["reason"] == ("INSUFFICIENT_EXIT_LIQUIDITY")

    print("PASS: Insufficient liquidity rejected")

    # 7. Contract mismatch

    result = engine.evaluate(trade, prediction, dict(book, ticker="WRONG-TICKER"), now)

    assert result["reason"] == ("TICKER_MISMATCH")

    print("PASS: Contract mismatch rejected")

    # 8. Expired contract

    result = engine.evaluate(
        trade, prediction, book, pd.Timestamp("2026-12-07T12:15:01Z")
    )

    assert result["reason"] == ("AWAIT_OFFICIAL_SETTLEMENT")

    print("PASS: Expired position protected")

    # 9. Minimum holding period

    result = engine.evaluate(
        dict(trade, opened_at=(now - pd.Timedelta(seconds=5)).isoformat()),
        prediction,
        book,
        now,
    )

    assert result["reason"] == ("MINIMUM_HOLD_PERIOD")

    print("PASS: Premature exit blocked")

    # 10. NO position support

    no_trade = dict(trade, side="NO")

    no_prediction = dict(
        prediction, probability_combined=0.55, probability_raw_market=0.25
    )

    no_book = dict(
        book,
        yes_bid=0.24,
        no_bid=0.75,
        yes_asks=[["0.25", "100"]],
        no_asks=[["0.76", "100"]],
    )

    result = engine.evaluate(no_trade, no_prediction, no_book, now)

    assert result["approved"], result

    print("PASS: NO position exit evaluation")

    # 11. Fee calculation

    assert engine.calculate_fee(2, 0.50) == 0.04

    print("PASS: Exit fee calculation")

    # 12. Paper-only protection

    assert result["order_placed"] is False

    assert result["live_trading_enabled"] is False

    print("PASS: Paper-only protection")

    print("\nExit engine tests: 12/12 passed")
    print("Database balances modified: False")
    print("Real orders placed: 0")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--test", action="store_true")

    args = parser.parse_args()

    if args.test:
        test()

    else:
        print("Exit engine ready for integration.")


if __name__ == "__main__":
    main()
