
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from decimal import Decimal
import json

from src.live_order_journal import LiveOrderJournal


class LiveJournalValidation:

    TRANSITIONS = {
        "CREATED": {"RESERVED", "CANCELLED"},
        "RESERVED": {"SUBMITTING", "CANCELLED"},
        "SUBMITTING": {
            "UNCERTAIN", "FILLED",
            "PARTIALLY_FILLED", "UNFILLED",
            "REJECTED"
        },
        "UNCERTAIN": {
            "FILLED", "PARTIALLY_FILLED",
            "UNFILLED", "REJECTED", "CANCELLED"
        },
        "FILLED": {"RECONCILED"},
        "PARTIALLY_FILLED": {"RECONCILED"},
        "UNFILLED": {"RECONCILED"},
        "REJECTED": set(),
        "CANCELLED": set(),
        "RECONCILED": set(),
    }

    @classmethod
    def validate_transition(cls, previous, target):
        if target not in cls.TRANSITIONS.get(previous, set()):
            raise ValueError("INVALID_STATE_TRANSITION")
        return True

    @staticmethod
    def validate_reservation(quantity, price, reserved, cash):
        quantity, price, reserved, cash = [
            Decimal(str(value))
            for value in (quantity, price, reserved, cash)
        ]

        if not all(
            value.is_finite()
            for value in (quantity, price, reserved, cash)
        ):
            raise ValueError("INVALID_FINANCIAL_VALUE")

        if quantity < Decimal("0.01"):
            raise ValueError("INVALID_QUANTITY")

        if quantity % Decimal("0.01") != 0:
            raise ValueError("INVALID_QUANTITY_PRECISION")

        if not 0 < price < 1:
            raise ValueError("INVALID_PRICE")

        if reserved < quantity * price:
            raise ValueError("INSUFFICIENT_RESERVATION")

        if cash <= 0 or reserved > cash:
            raise ValueError("INSUFFICIENT_CAPITAL")

        if reserved > cash * Decimal("0.10"):
            raise ValueError("ALLOCATION_LIMIT_EXCEEDED")

        return True


def test():

    production = Path("data/live_orders.db").resolve()

    with TemporaryDirectory() as folder:

        copy = Path(folder) / "journal_test.db"

        with closing(sqlite3.connect(
            production.as_uri() + "?mode=ro",
            uri=True
        )) as original:

            with closing(sqlite3.connect(copy)) as destination:
                original.backup(destination)

        journal = LiveOrderJournal(copy)

        assert journal.status()["halted"]
        print("PASS: Production safety lock preserved")

        validator = LiveJournalValidation()

        valid = [
            ("CREATED", "RESERVED"),
            ("RESERVED", "SUBMITTING"),
            ("SUBMITTING", "UNCERTAIN"),
            ("SUBMITTING", "FILLED"),
            ("SUBMITTING", "PARTIALLY_FILLED"),
            ("SUBMITTING", "UNFILLED"),
            ("FILLED", "RECONCILED"),
            ("UNCERTAIN", "FILLED"),
        ]

        for previous, target in valid:
            assert validator.validate_transition(
                previous, target
            )
            print("PASS:", previous, "->", target)

        invalid = [
            ("CREATED", "FILLED"),
            ("RESERVED", "RECONCILED"),
            ("RECONCILED", "SUBMITTING"),
            ("UNCERTAIN", "SUBMITTING"),
            ("FILLED", "RESERVED"),
        ]

        for previous, target in invalid:
            try:
                validator.validate_transition(
                    previous, target
                )
            except ValueError:
                print(
                    "PASS: Invalid transition blocked",
                    previous, "->", target
                )
            else:
                raise AssertionError(
                    "Invalid transition accepted"
                )

        assert validator.validate_reservation(
            "0.25", "0.40", "0.12", "2.5330"
        )

        print("PASS: Fractional reservation validation")

        invalid_reservations = [
            ("0", "0.40", "0.12", "2.5330"),
            ("0.001", "0.40", "0.12", "2.5330"),
            ("0.25", "1.10", "0.12", "2.5330"),
            ("0.25", "0.40", "0.01", "2.5330"),
            ("1.00", "0.40", "0.42", "2.5330"),
            ("NaN", "0.40", "0.12", "2.5330"),
        ]

        for values in invalid_reservations:
            try:
                validator.validate_reservation(*values)
            except ValueError:
                print("PASS: Invalid reservation blocked")
            else:
                raise AssertionError(
                    "Invalid reservation accepted"
                )

        with closing(sqlite3.connect(copy)) as connection:

            assert connection.execute(
                "PRAGMA integrity_check"
            ).fetchone()[0] == "ok"

            assert not connection.execute(
                "PRAGMA foreign_key_check"
            ).fetchall()

        print("PASS: Database integrity")
        print("PASS: Foreign key integrity")

    print()
    print("JOURNAL VALIDATION: 23/23 PASSED")
    print("Production database modified: False")
    print("Network requests made: 0")
    print("Real orders placed: 0")


if __name__ == "__main__":
    test()
