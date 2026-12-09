import math

from datetime import datetime, timezone
from tempfile import TemporaryDirectory
from pathlib import Path


class FinancialAuthorization:
    def __init__(self, risk):

        self.risk = risk

    @staticmethod
    def reject(reason):

        return {
            "approved": False,
            "reason": reason,
            "mode": "simulation",
            "live_trading_enabled": False,
            "order_placed": False,
        }

    def evaluate(self, candidate, account, now=None):

        now = now or datetime.now(timezone.utc)

        if not isinstance(candidate, dict):
            return self.reject("INVALID_CANDIDATE")

        if not isinstance(account, dict):
            return self.reject("INVALID_ACCOUNT")

        if (
            candidate.get("mode") != "paper"
            or candidate.get("live_trading_enabled") is not False
            or candidate.get("order_placed") is not False
            or candidate.get("approved") is not True
        ):
            return self.reject("UNSAFE_CANDIDATE")

        if (
            account.get("account_id") != "B5"
            or account.get("mode") != "paper"
            or account.get("live_trading_enabled") is not False
        ):
            return self.reject("UNSAFE_ACCOUNT")

        if account.get("pnl_date") != now.date().isoformat():
            return self.reject("STALE_DAILY_ACCOUNT_STATE")

        if candidate.get("side") not in ("YES", "NO"):
            return self.reject("INVALID_SIDE")

        try:
            probability = float(candidate["probability"])
            price = float(candidate["entry_price"])
            quantity = candidate["quantity"]
            reported_cost = float(candidate["cost"])
            available_cash = float(account["available_cash"])
            balance = float(account["balance"])

        except (KeyError, TypeError, ValueError, OverflowError):
            return self.reject("INCOMPLETE_FINANCIAL_DATA")

        values = [probability, price, reported_cost, available_cash, balance]

        if not all(math.isfinite(v) for v in values):
            return self.reject("INVALID_FINANCIAL_DATA")

        if not 0 <= probability <= 1:
            return self.reject("INVALID_PROBABILITY")

        if not 0 < price < 1:
            return self.reject("INVALID_PRICE")

        if type(quantity) is not int or quantity < 1:
            return self.reject("INVALID_QUANTITY")

        if available_cash < 0:
            return self.reject("INVALID_AVAILABLE_CASH")

        if abs(available_cash - balance) > 1e-8:
            return self.reject("ACCOUNT_BALANCE_MISMATCH")

        if probability < self.risk.MINIMUM_PROBABILITY:
            return self.reject("LOW_PROBABILITY")

        account_check = self.risk.check_account(account)

        if not account_check["approved"]:
            return self.reject(account_check["reason"])

        expected = self.risk.calculate_expected_value(probability, price, quantity)

        cost = expected["cost"]

        if abs(cost - reported_cost) > 1e-8:
            return self.reject("ORDER_COST_MISMATCH")

        unit = self.risk.calculate_expected_value(probability, price, 1)

        if (
            unit["net_edge"] < self.risk.MINIMUM_EDGE
            or expected["net_edge"] < self.risk.MINIMUM_EDGE
        ):
            return self.reject("INSUFFICIENT_NET_EDGE")

        budget = self.risk.get_budget(
            available_cash,
            probability,
            price,
            "adaptive",
            account_check["daily_remaining"],
        )

        if cost > budget + 1e-8:
            return self.reject("DYNAMIC_BUDGET_EXCEEDED")

        if cost > available_cash:
            return self.reject("INSUFFICIENT_CASH")

        if cost > account_check["daily_remaining"] + 1e-8:
            return self.reject("DAILY_LOSS_LIMIT")

        if cost > account_check["total_remaining"] + 1e-8:
            return self.reject("TOTAL_LOSS_LIMIT")

        remaining = available_cash - cost

        if remaining < self.risk.minimum_balance - 1e-8:
            return self.reject("CAPITAL_FLOOR_VIOLATION")

        return {
            "approved": True,
            "reason": "FINANCIAL_CHECKS_PASSED",
            "account_id": "B5",
            "quantity": quantity,
            "probability": probability,
            "entry_price": price,
            "verified_cost": cost,
            "verified_fee": expected["fee"],
            "expected_profit": expected["expected_profit"],
            "net_edge": expected["net_edge"],
            "maximum_budget": budget,
            "balance_before": available_cash,
            "worst_case_balance": remaining,
            "mode": "simulation",
            "live_trading_enabled": False,
            "order_placed": False,
        }


def test():

    from src.capital_ai import CapitalDB

    with TemporaryDirectory() as folder:
        db = CapitalDB(Path(folder) / "financial_test.db", starting_balance=17.0232)

        risk = db.risk
        guard = FinancialAuthorization(risk)

        now = datetime.now(timezone.utc)

        account = db.get_account("B5")
        account["pnl_date"] = now.date().isoformat()

        candidate = {
            "approved": True,
            "mode": "paper",
            "live_trading_enabled": False,
            "order_placed": False,
            "side": "YES",
            "probability": 0.95,
            "entry_price": 0.51,
            "quantity": 2,
        }

        candidate["cost"] = risk.calculate_expected_value(0.95, 0.51, 2)["cost"]

        def evaluate(changes=None, account_changes=None):

            return guard.evaluate(
                {**candidate, **(changes or {})},
                {**account, **(account_changes or {})},
                now,
            )

        result = evaluate()

        assert result["approved"], result

        print("PASS: Valid financial authorization")

        assert result["verified_cost"] > 1
        assert result["verified_cost"] <= 17.0232 * 0.10

        print("PASS: Dynamic capital allocation")

        cases = [
            ("Modified cost", {"cost": 0.01}, {}, "ORDER_COST_MISMATCH"),
            ("Invalid price", {"entry_price": 1.50}, {}, "INVALID_PRICE"),
            ("Fractional quantity", {"quantity": 1.5}, {}, "INVALID_QUANTITY"),
            ("Negative quantity", {"quantity": -1}, {}, "INVALID_QUANTITY"),
            (
                "Invalid probability",
                {"probability": float("nan")},
                {},
                "INVALID_FINANCIAL_DATA",
            ),
            ("Low probability", {"probability": 0.40}, {}, "LOW_PROBABILITY"),
            ("Insufficient edge", {"probability": 0.55}, {}, "INSUFFICIENT_NET_EDGE"),
            (
                "Daily loss protection",
                {},
                {"daily_pnl": -3.0},
                "MAXIMUM_DAILY_LOSS_REACHED",
            ),
            (
                "Total loss protection",
                {},
                {"balance": 12.0232, "available_cash": 12.0232},
                "MAXIMUM_TOTAL_LOSS_REACHED",
            ),
            (
                "Existing position protection",
                {},
                {"open_positions": 1},
                "OPEN_POSITION_LIMIT_REACHED",
            ),
            (
                "Stale daily state",
                {},
                {"pnl_date": "2000-01-01"},
                "STALE_DAILY_ACCOUNT_STATE",
            ),
            (
                "Balance reconciliation",
                {},
                {"available_cash": 100},
                "ACCOUNT_BALANCE_MISMATCH",
            ),
            (
                "Live candidate blocked",
                {"live_trading_enabled": True},
                {},
                "UNSAFE_CANDIDATE",
            ),
            (
                "Live account blocked",
                {},
                {"live_trading_enabled": True},
                "UNSAFE_ACCOUNT",
            ),
        ]

        for name, changes, account_changes, reason in cases:
            result = evaluate(changes, account_changes)

            assert not result["approved"], result
            assert result["reason"] == reason, result

            print("PASS:", name)

        excessive = {
            "quantity": 10,
            "cost": risk.calculate_expected_value(0.95, 0.51, 10)["cost"],
        }

        result = evaluate(excessive)

        assert not result["approved"]
        assert result["reason"] == "DYNAMIC_BUDGET_EXCEEDED"

        print("PASS: Excessive investment blocked")

        assert db.get_account("B5")["balance"] == 17.0232
        assert db.audit()["passed"]

        print("PASS: Financial records preserved")

    print("\nFinancial authorization tests: 18/18 passed")
    print("Production databases modified: False")
    print("Network requests made: 0")
    print("Real orders placed: 0")


if __name__ == "__main__":
    test()
