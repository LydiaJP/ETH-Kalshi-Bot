import sqlite3
from uuid import uuid4
from contextlib import contextmanager, closing
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_EVEN
from tempfile import TemporaryDirectory
from pathlib import Path

from src.fractional_accounting import FractionalAccounting


class FractionalTransactions(FractionalAccounting):
    PRECISION = Decimal("0.00000001")

    @staticmethod
    def now():
        return datetime.now(timezone.utc).isoformat()

    @staticmethod
    def number(value):
        value = Decimal(str(value))

        if not value.is_finite():
            raise ValueError("Non-finite numeric value")

        return value

    @classmethod
    def money(cls, value):
        return cls.number(value).quantize(
            cls.PRECISION,
            rounding=ROUND_HALF_EVEN,
        )

    @classmethod
    def quantity(cls, value):
        value = cls.number(value)

        if value <= 0 or value != value.quantize(Decimal("0.01")):
            raise ValueError("Invalid fractional quantity")

        return value

    @contextmanager
    def transaction(self):
        with closing(sqlite3.connect(self.path, timeout=15)) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("BEGIN IMMEDIATE")

            try:
                yield db
                db.commit()
            except Exception:
                db.rollback()
                raise

    @staticmethod
    def account(db, account_id):
        row = db.execute(
            "SELECT * FROM fractional_accounts WHERE account_id=?",
            (account_id,),
        ).fetchone()

        if row is None:
            raise ValueError("Account not found")

        return dict(row)

    @staticmethod
    def position(db, position_id):
        row = db.execute(
            "SELECT * FROM fractional_positions WHERE position_id=?",
            (position_id,),
        ).fetchone()

        if row is None:
            raise ValueError("Position not found")

        return dict(row)

    @staticmethod
    def duplicate(db, event_id):
        return (
            db.execute(
                "SELECT 1 FROM fractional_ledger WHERE event_id=?",
                (event_id,),
            ).fetchone()
            is not None
        )

    def ledger(
        self,
        db,
        event_id,
        account_id,
        position_id,
        event_type,
        quantity,
        cash_change,
        fee,
        balance,
        profit,
    ):
        db.execute(
            """
            INSERT INTO fractional_ledger VALUES (
                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
            )
            """,
            (
                event_id,
                account_id,
                position_id,
                event_type,
                str(quantity),
                str(cash_change),
                str(fee),
                str(balance),
                str(profit),
                self.now(),
            ),
        )

    def initialize_account(self, account_id, starting_cash):
        cash = self.money(starting_cash)

        if cash <= 0:
            raise ValueError("Invalid starting cash")

        with self.transaction() as db:
            existing = db.execute(
                """
                SELECT starting_cash
                FROM fractional_accounts
                WHERE account_id=?
                """,
                (account_id,),
            ).fetchone()

            if existing:
                if self.number(existing[0]) != cash:
                    raise ValueError("Starting capital mismatch")

                return False

            timestamp = self.now()

            db.execute(
                """
                INSERT INTO fractional_accounts
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    account_id,
                    str(cash),
                    str(cash),
                    "0",
                    timestamp,
                    timestamp,
                ),
            )

            self.ledger(
                db,
                f"initial:{account_id}",
                account_id,
                None,
                "INITIAL_BALANCE",
                Decimal(0),
                cash,
                Decimal(0),
                cash,
                Decimal(0),
            )

            return True

    def adjust_simulated_cash(self, account_id, target):
        target = self.number(target)
        if target < 0 or target != target.quantize(Decimal("0.01")):
            raise ValueError("Enter a nonnegative Paper balance with up to two decimal places.")
        with self.transaction() as db:
            account = self.account(db, account_id)
            if db.execute(
                "SELECT 1 FROM fractional_positions WHERE account_id=? AND status='OPEN'", (account_id,)
            ).fetchone():
                raise RuntimeError("Close or settle the Paper position before adjusting cash.")
            change = target - self.number(account["available_cash"])
            if change:
                db.execute("UPDATE fractional_accounts SET available_cash=?, updated_at=? WHERE account_id=?",
                           (str(target), self.now(), account_id))
                # The existing journal stores funding as balance events. The event ID distinguishes
                # adjustments from the original seed without migrating old ledgers.
                self.ledger(db, f"funding:{uuid4().hex}", account_id, None, "INITIAL_BALANCE",
                            Decimal(0), change, Decimal(0), target, Decimal(0))
            return change

    def purchase(
        self,
        event_id,
        account_id,
        position_id,
        ticker,
        side,
        quantity,
        price,
        fee,
    ):
        quantity = self.quantity(quantity)
        price = self.number(price)
        fee = self.money(fee)

        if side not in ("YES", "NO"):
            raise ValueError("Invalid side")

        if not 0 < price < 1 or fee < 0:
            raise ValueError("Invalid price or fee")

        cost = self.money(quantity * price + fee)

        with self.transaction() as db:
            if self.duplicate(db, event_id):
                raise ValueError("Duplicate transaction")

            account = self.account(db, account_id)
            cash = self.number(account["available_cash"])

            if cost > cash:
                raise ValueError("Insufficient cash")

            existing = db.execute(
                """
                SELECT 1 FROM fractional_positions
                WHERE account_id=? AND status='OPEN'
                """,
                (account_id,),
            ).fetchone()

            if existing:
                raise ValueError("Existing open position")

            balance = self.money(cash - cost)
            timestamp = self.now()

            db.execute(
                """
                INSERT INTO fractional_positions
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    position_id,
                    account_id,
                    ticker,
                    side,
                    str(quantity),
                    str(cost),
                    "0",
                    "OPEN",
                    timestamp,
                    timestamp,
                ),
            )

            db.execute(
                """
                UPDATE fractional_accounts
                SET available_cash=?, updated_at=?
                WHERE account_id=?
                """,
                (str(balance), timestamp, account_id),
            )

            self.ledger(
                db,
                event_id,
                account_id,
                position_id,
                "PURCHASE",
                quantity,
                -cost,
                fee,
                balance,
                Decimal(0),
            )

            return {
                "quantity": str(quantity),
                "cost": str(cost),
                "balance": str(balance),
                "mode": "simulation",
            }

    def close_quantity(
        self,
        event_id,
        position_id,
        quantity,
        price,
        fee,
        event_type,
    ):
        quantity = self.quantity(quantity)
        price = self.number(price)
        fee = self.money(fee)

        if event_type not in ("SALE", "SETTLEMENT"):
            raise ValueError("Invalid event type")

        if fee < 0:
            raise ValueError("Invalid fee")

        if event_type == "SALE" and not 0 < price < 1:
            raise ValueError("Invalid sale price")

        if event_type == "SETTLEMENT":
            if price not in (Decimal(0), Decimal(1)) or fee != 0:
                raise ValueError("Invalid settlement")

        with self.transaction() as db:
            if self.duplicate(db, event_id):
                raise ValueError("Duplicate transaction")

            position = self.position(db, position_id)

            if position["status"] != "OPEN":
                raise ValueError("Position already closed")

            held = self.number(position["quantity"])
            basis = self.number(position["remaining_cost_basis"])

            if quantity > held:
                raise ValueError("Insufficient position quantity")

            if event_type == "SETTLEMENT" and quantity != held:
                raise ValueError("Settlement must close full position")

            account_id = position["account_id"]
            account = self.account(db, account_id)

            remaining = held - quantity

            allocated_basis = (
                basis if remaining == 0 else self.money(basis * quantity / held)
            )

            proceeds = self.money(quantity * price - fee)

            if proceeds < 0:
                raise ValueError("Negative net proceeds")

            profit = self.money(proceeds - allocated_basis)

            balance = self.money(self.number(account["available_cash"]) + proceeds)

            account_profit = self.money(
                self.number(account["realized_profit"]) + profit
            )

            position_profit = self.money(
                self.number(position["realized_profit"]) + profit
            )

            timestamp = self.now()
            status = "CLOSED" if remaining == 0 else "OPEN"

            db.execute(
                """
                UPDATE fractional_positions
                SET quantity=?,
                    remaining_cost_basis=?,
                    realized_profit=?,
                    status=?,
                    updated_at=?
                WHERE position_id=?
                """,
                (
                    str(remaining),
                    str(self.money(basis - allocated_basis)),
                    str(position_profit),
                    status,
                    timestamp,
                    position_id,
                ),
            )

            db.execute(
                """
                UPDATE fractional_accounts
                SET available_cash=?,
                    realized_profit=?,
                    updated_at=?
                WHERE account_id=?
                """,
                (
                    str(balance),
                    str(account_profit),
                    timestamp,
                    account_id,
                ),
            )

            self.ledger(
                db,
                event_id,
                account_id,
                position_id,
                event_type,
                quantity,
                proceeds,
                fee,
                balance,
                profit,
            )

            return {
                "remaining_quantity": str(remaining),
                "proceeds": str(proceeds),
                "realized_profit": str(profit),
                "balance": str(balance),
                "status": status,
                "mode": "simulation",
            }

    def sell(self, event_id, position_id, quantity, price, fee):
        return self.close_quantity(
            event_id,
            position_id,
            quantity,
            price,
            fee,
            "SALE",
        )

    def settle(self, event_id, position_id, outcome):
        if outcome not in ("YES", "NO"):
            raise ValueError("Invalid outcome")

        with closing(sqlite3.connect(self.path)) as db:
            db.row_factory = sqlite3.Row
            position = self.position(db, position_id)

        payout = Decimal(1) if position["side"] == outcome else Decimal(0)

        return self.close_quantity(
            event_id,
            position_id,
            position["quantity"],
            payout,
            Decimal(0),
            "SETTLEMENT",
        )

    def get_account(self, account_id):
        with closing(sqlite3.connect(self.path)) as db:
            db.row_factory = sqlite3.Row
            return self.account(db, account_id)

    def get_position(self, position_id):
        with closing(sqlite3.connect(self.path)) as db:
            db.row_factory = sqlite3.Row
            return self.position(db, position_id)

    def reconcile(self, account_id):
        with self.transaction() as db:
            account = self.account(db, account_id)

            ledger = db.execute(
                """
                SELECT * FROM fractional_ledger
                WHERE account_id=?
                ORDER BY rowid
                """,
                (account_id,),
            ).fetchall()

            cash = Decimal(0)
            profit = Decimal(0)
            funding = Decimal(0)
            errors = []

            for row in ledger:
                cash += self.number(row["cash_change"])
                profit += self.number(row["realized_profit"])
                if row["event_type"] == "INITIAL_BALANCE" and row["event_id"].startswith("funding:"):
                    funding += self.number(row["cash_change"])

                if cash != self.number(row["balance_after"]):
                    errors.append("Ledger balance mismatch")

            if cash != self.number(account["available_cash"]):
                errors.append("Account cash mismatch")

            if profit != self.number(account["realized_profit"]):
                errors.append("Realized profit mismatch")

            positions = db.execute(
                """
                SELECT * FROM fractional_positions
                WHERE account_id=?
                """,
                (account_id,),
            ).fetchall()

            basis = sum(
                (self.number(row["remaining_cost_basis"]) for row in positions),
                Decimal(0),
            )

            for row in positions:
                qty = self.number(row["quantity"])
                remaining_basis = self.number(row["remaining_cost_basis"])

                if qty < 0 or remaining_basis < 0:
                    errors.append("Negative position value")

                if row["status"] == "CLOSED":
                    if qty != 0 or remaining_basis != 0:
                        errors.append("Invalid closed position")

                if row["status"] == "OPEN" and qty <= 0:
                    errors.append("Invalid open position")

            starting = self.number(account["starting_cash"])

            if cash + basis != starting + funding + profit:
                errors.append("Accounting identity mismatch")

            if cash < 0:
                errors.append("Negative cash")

            return {
                "account_id": account_id,
                "starting_cash": str(starting),
                "available_cash": str(cash),
                "remaining_cost_basis": str(basis),
                "realized_profit": str(profit),
                "ledger_events": len(ledger),
                "errors": errors,
                "reconciled": not errors,
                "mode": "simulation",
                "live_trading_enabled": False,
            }


def test():
    with TemporaryDirectory() as directory:
        path = Path(directory) / "fractional_test.db"
        engine = FractionalTransactions(path)

        def check(condition, label):
            assert condition, label
            print(f"PASS: {label}")

        def rejects(function, label):
            try:
                function()
            except ValueError:
                print(f"PASS: {label}")
            else:
                raise AssertionError(label)

        check(
            engine.initialize_account("TEST", "2.533"),
            "Account initialization",
        )

        check(
            not engine.initialize_account("TEST", "2.533"),
            "Duplicate initialization prevented",
        )

        purchase = engine.purchase(
            "buy-1",
            "TEST",
            "position-1",
            "KXETH15M-TEST",
            "YES",
            "0.48",
            "0.40",
            "0.01",
        )

        check(
            Decimal(purchase["cost"]) == Decimal("0.202"),
            "Fractional purchase cost",
        )

        check(
            Decimal(purchase["balance"]) == Decimal("2.331"),
            "Purchase cash deduction",
        )

        rejects(
            lambda: engine.purchase(
                "buy-1",
                "TEST",
                "position-1",
                "KXETH15M-TEST",
                "YES",
                "0.48",
                "0.40",
                "0.01",
            ),
            "Duplicate purchase prevented",
        )

        rejects(
            lambda: engine.purchase(
                "buy-extra",
                "TEST",
                "position-extra",
                "KXETH15M-TEST",
                "YES",
                "0.10",
                "0.40",
                "0.01",
            ),
            "Second open position prevented",
        )

        sale = engine.sell(
            "sale-1",
            "position-1",
            "0.20",
            "0.70",
            "0.01",
        )

        check(
            Decimal(sale["remaining_quantity"]) == Decimal("0.28"),
            "Partial sale quantity",
        )

        check(
            Decimal(sale["proceeds"]) == Decimal("0.13"),
            "Partial sale proceeds",
        )

        check(
            engine.reconcile("TEST")["reconciled"],
            "Partial sale reconciliation",
        )

        rejects(
            lambda: engine.sell(
                "sale-invalid",
                "position-1",
                "0.29",
                "0.70",
                "0.01",
            ),
            "Overselling prevented",
        )

        rejects(
            lambda: engine.sell(
                "sale-1",
                "position-1",
                "0.20",
                "0.70",
                "0.01",
            ),
            "Duplicate sale prevented",
        )

        settlement = engine.settle(
            "settlement-1",
            "position-1",
            "YES",
        )

        check(
            settlement["status"] == "CLOSED",
            "Winning settlement closes position",
        )

        check(
            Decimal(settlement["proceeds"]) == Decimal("0.28"),
            "Fractional winning payout",
        )

        check(
            Decimal(settlement["balance"]) == Decimal("2.741"),
            "Winning settlement balance",
        )

        rejects(
            lambda: engine.settle("settlement-1", "position-1", "YES"),
            "Duplicate settlement prevented",
        )

        engine.purchase(
            "buy-2",
            "TEST",
            "position-2",
            "KXETH15M-TEST2",
            "NO",
            "0.25",
            "0.40",
            "0.01",
        )

        loss = engine.settle(
            "settlement-2",
            "position-2",
            "YES",
        )

        check(
            Decimal(loss["proceeds"]) == 0,
            "Losing settlement payout",
        )

        check(
            Decimal(loss["realized_profit"]) == Decimal("-0.11"),
            "Losing settlement accounting",
        )

        engine.purchase(
            "buy-3",
            "TEST",
            "position-3",
            "KXETH15M-TEST3",
            "YES",
            "0.25",
            "0.40",
            "0.01",
        )

        exit_result = engine.sell(
            "sale-3",
            "position-3",
            "0.25",
            "0.80",
            "0.01",
        )

        check(
            exit_result["status"] == "CLOSED",
            "Full early exit",
        )

        check(
            Decimal(exit_result["realized_profit"]) == Decimal("0.08"),
            "Full exit profit",
        )

        rejects(
            lambda: engine.purchase(
                "buy-invalid",
                "TEST",
                "position-invalid",
                "KXETH15M-TEST4",
                "YES",
                "100",
                "0.40",
                "0.01",
            ),
            "Insufficient cash protection",
        )

        result = engine.reconcile("TEST")

        check(
            result["reconciled"],
            "Final financial reconciliation",
        )

        check(
            Decimal(result["available_cash"]) == Decimal("2.711"),
            "Final cash balance",
        )

        check(
            Decimal(result["realized_profit"]) == Decimal("0.178"),
            "Final realized profit",
        )

        restarted = FractionalTransactions(path)

        check(
            restarted.reconcile("TEST") == result,
            "Restart persistence",
        )

        check(
            restarted.audit()["audit_passed"],
            "Database integrity",
        )

        print("\nFinal accounting:", result)

    print("\nFractional transaction accounting: 25/25 passed")
    print("Network requests made: 0")
    print("Real orders placed: 0")


if __name__ == "__main__":
    test()
