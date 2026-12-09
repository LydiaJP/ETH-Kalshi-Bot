"""Capital-aware B5 paper trading portfolio."""

import argparse
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from src.adaptive_ai import AdaptiveRisk, AdaptiveDB
from src.capital_manager import CapitalManager
from src.trading_database import TradingDatabase


class CapitalRisk(AdaptiveRisk):
    STRATEGIES = {"B5": {"name": "Capital-Aware AI", "sizing": "adaptive"}}

    def __init__(self, starting_balance):

        super().__init__()

        manager = CapitalManager()
        limits = manager.calculate_limits(starting_balance)

        self.starting_balance = float(starting_balance)

        self.target_balance = 100.0
        self.stop_at_target = False

        self.max_daily_loss = limits["maximum_daily_loss"]

        self.max_total_loss = limits["maximum_total_loss"]

        self.minimum_balance = limits["minimum_balance"]

        self.allocation_fraction = limits["maximum_allocation_fraction"]

        self.kelly_fraction = float(manager.settings["kelly_fraction"])

        if not 0 < self.kelly_fraction <= 0.25:
            raise ValueError("Invalid Kelly fraction.")

        # Absolute safety ceiling. The dynamic
        # percentage limit is checked separately.
        self.max_trade = self.max_daily_loss

    def get_budget(self, balance, probability, price, sizing, daily_remaining):

        values = [balance, probability, price, daily_remaining]

        if not all(math.isfinite(v) for v in values):
            return 0.0

        if not 0 <= probability <= 1:
            return 0.0

        if not self.valid_price(price):
            return 0.0

        unit_cost = price + self.calculate_fee(1, price)

        if unit_cost >= 1:
            return 0.0

        kelly = max(0.0, (probability - unit_cost) / (1 - unit_cost))

        return max(
            0.0,
            min(
                balance,
                self.max_trade,
                daily_remaining,
                balance - self.minimum_balance,
                balance * self.allocation_fraction,
                balance * self.kelly_fraction * kelly,
            ),
        )

    IMMEDIATE_PAPER_EXECUTION = True


class CapitalDB(AdaptiveDB):
    def __init__(self, database_path="data/capital_ai.db", starting_balance=None):

        self.initial_capital = starting_balance

        super().__init__(database_path)

    def initialize_accounts(self):

        with self.reader() as connection:
            existing = connection.execute(
                """
                SELECT starting_units
                FROM accounts
                WHERE account_id = 'B5'
                """
            ).fetchone()

        if existing is not None:
            capital = self.to_dollars(existing["starting_units"])

        elif self.initial_capital is not None:
            capital = float(self.initial_capital)

        else:
            manager = CapitalManager()

            if manager.settings.get("cross_exchange_access_user_confirmed") is not True:
                raise RuntimeError("Total available cash not confirmed.")

            snapshot = manager.read_balance()
            capital = snapshot["total_cash"]

        self.risk = CapitalRisk(capital)

        TradingDatabase.initialize_accounts(self)

    # ATOMIC_B5_CONTROL
    def execute_signal(self, signal_id, quote, account_id, now=None):
        from src.trading_control import TradingControl

        if account_id != "B5":
            return self.risk.reject("INVALID_CAPITAL_ACCOUNT")

        control = getattr(self, "trading_control", None)

        if control is None:
            return self.risk.reject("CONTROL_UNAVAILABLE")

        if not isinstance(control, TradingControl):
            return self.risk.reject("INVALID_TRADING_CONTROL")

        try:
            with control.entry_guard():
                self._entry_authorized = True

                try:
                    return super().execute_signal(signal_id, quote, account_id, now)
                finally:
                    self._entry_authorized = False

        except RuntimeError as exc:
            if str(exc) in {
                "TRADING_PAUSED",
                "EMERGENCY_STOP",
                "CONTROL_UNAVAILABLE",
                "LIVE_EXECUTION_DISABLED",
            }:
                return self.risk.reject(str(exc))

            raise

    def insert_trade(self, connection, candidate, account, now):

        # FINAL_FINANCIAL_AUTHORIZATION

        # B5_USER_TRADING_CONTROL

        control = getattr(self, "trading_control", None)

        if control is None:
            raise RuntimeError("Trading control unavailable.")

        if not getattr(self, "_entry_authorized", False):
            raise RuntimeError("Atomic entry authorization required.")

        from src.financial_authorization import FinancialAuthorization

        authorization = FinancialAuthorization(self.risk).evaluate(
            candidate, account, now
        )

        if not authorization["approved"]:
            raise RuntimeError(
                "Financial authorization blocked: " + authorization["reason"]
            )

        # Prevent paper purchases from consuming
        # capital reserved by another execution path.
        reservation_table = connection.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type = 'table' "
            "AND name = 'capital_reservations'"
        ).fetchone()

        if reservation_table is not None:
            active = connection.execute(
                "SELECT COUNT(*) FROM capital_reservations "
                "WHERE state IN "
                "('RESERVED', 'SUBMITTING', 'UNCERTAIN', 'FILLED')"
            ).fetchone()[0]

            if active:
                raise RuntimeError("Purchase blocked: unresolved capital reservation.")

        maximum_budget = self.risk.get_budget(
            account["available_cash"],
            candidate["probability"],
            candidate["entry_price"],
            "adaptive",
            min(
                self.risk.max_daily_loss,
                max(0, self.risk.max_daily_loss + account["daily_pnl"]),
            ),
        )

        if candidate["cost"] > (maximum_budget + self.risk.EPSILON):
            raise RuntimeError("Dynamic capital limit exceeded.")

        return super().insert_trade(connection, candidate, account, now)


def test():

    with TemporaryDirectory() as folder:
        path = Path(folder) / "capital_test.db"

        db = CapitalDB(path, starting_balance=17.0232)

        risk = db.risk

        account = db.get_account("B5")

        assert abs(account["balance"] - 17.0232) < 1e-8

        print("PASS: Actual-capital initialization")

        assert risk.stop_at_target is False

        print("PASS: Continuous growth")

        weak = risk.get_budget(17.0232, 0.60, 0.50, "adaptive", 3)

        strong = risk.get_budget(17.0232, 0.95, 0.50, "adaptive", 3)

        assert strong > weak
        assert strong > 1
        assert strong <= 17.0232 * 0.10

        print("PASS: Variable investment amounts")

        larger = risk.get_budget(30, 0.95, 0.50, "adaptive", 3)

        assert larger > strong

        print("PASS: Compounding position sizes")

        assert risk.get_budget(17.0232, 0.40, 0.50, "adaptive", 3) == 0

        print("PASS: Negative-edge protection")

        assert risk.get_budget(risk.minimum_balance, 0.95, 0.50, "adaptive", 3) == 0

        print("PASS: Total loss protection")

        assert risk.get_budget(17.0232, 0.95, 0.50, "adaptive", 0) == 0

        print("PASS: Daily loss protection")

        restarted = CapitalDB(path, starting_balance=25)

        assert abs(restarted.get_account("B5")["balance"] - 17.0232) < 1e-8

        print("PASS: Restart preserves capital")

        assert restarted.audit()["passed"]

        print("PASS: Financial reconciliation")

    print("\nCapital AI tests: 9/9 passed")
    print("Production databases modified: False")
    print("Real orders placed: 0")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--test", action="store_true")

    args = parser.parse_args()

    if args.test:
        test()
        return

    db = CapitalDB()
    db.display()


if __name__ == "__main__":
    main()
