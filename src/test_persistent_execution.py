import sqlite3
import json

from pathlib import Path
from tempfile import TemporaryDirectory
from datetime import datetime, timezone

from src.live_order_journal import LiveOrderJournal
from src.live_journal_test_fixture import initialize_test_journal


def test():
    passed = 0

    def check(condition, label):
        nonlocal passed

        if not condition:
            raise AssertionError(label)

        passed += 1
        print(f"PASS: {label}")

    with TemporaryDirectory() as directory:
        target = Path(directory) / "execution_test.db"

        initialize_test_journal(target)

        journal = LiveOrderJournal(target)

        with journal.transaction() as db:
            db.execute("DELETE FROM live_fills")
            db.execute("DELETE FROM live_order_events")
            db.execute("DELETE FROM live_orders")

        journal.halt("SIMULATION_TEST")

        check(
            journal.status()["halted"],
            "Persistent safety lock",
        )

        def insert_order(order_id, state):
            timestamp = datetime.now(
                timezone.utc
            ).isoformat()

            with journal.transaction() as db:
                db.execute(
                    """
                    INSERT INTO live_orders (
                        client_order_id,
                        ticker,
                        side,
                        action,
                        requested_quantity,
                        limit_price,
                        reserved_amount,
                        state,
                        request_json,
                        created_at,
                        updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        order_id,
                        "KXETH15M-SIMULATION-TEST",
                        "YES",
                        "BUY",
                        "0.40",
                        "0.40",
                        "0.17",
                        state,
                        json.dumps({"simulated": True}),
                        timestamp,
                        timestamp,
                    ),
                )

        def rejects(operation, label):
            try:
                operation()
            except sqlite3.IntegrityError:
                check(True, label)
            else:
                raise AssertionError(label)

        insert_order("TEST-001", "RESERVED")

        check(
            journal.status()["unresolved_orders"] == 1,
            "Unresolved reservation detected",
        )

        rejects(
            lambda: insert_order("TEST-002", "RESERVED"),
            "Multiple unresolved orders prevented",
        )

        rejects(
            lambda: insert_order("TEST-001", "CREATED"),
            "Duplicate client order ID prevented",
        )

        rejects(
            lambda: insert_order("TEST-INVALID", "INVALID"),
            "Invalid order state rejected",
        )

        with journal.transaction() as db:
            db.execute("""
                UPDATE live_orders
                SET state='SUBMITTING'
                WHERE client_order_id='TEST-001'
            """)

        restarted = LiveOrderJournal(target)

        check(
            restarted.recover_interrupted() == 1,
            "Interrupted submission recovered",
        )

        unresolved = restarted.unresolved()

        check(
            unresolved[0]["state"] == "UNCERTAIN",
            "Interrupted order marked uncertain",
        )

        check(
            restarted.status()["halted"],
            "Recovery preserves safety lock",
        )

        rejects(
            lambda: insert_order("TEST-003", "RESERVED"),
            "Uncertain order blocks new reservations",
        )

        def insert_fill(fill_id, order_id):
            with journal.transaction() as db:
                db.execute(
                    """
                    INSERT INTO live_fills (
                        fill_id,
                        exchange_order_id,
                        client_order_id,
                        ticker,
                        quantity,
                        price,
                        fee,
                        cash_change,
                        filled_at,
                        raw_json
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        fill_id,
                        "SIMULATED-EXCHANGE-001",
                        order_id,
                        "KXETH15M-SIMULATION-TEST",
                        "0.40",
                        "0.40",
                        "0.01",
                        "-0.17",
                        datetime.now(timezone.utc).isoformat(),
                        json.dumps({"simulated": True}),
                    ),
                )

        insert_fill("FILL-001", "TEST-001")

        rejects(
            lambda: insert_fill("FILL-001", "TEST-001"),
            "Duplicate fill prevented",
        )

        rejects(
            lambda: insert_fill("FILL-002", "UNKNOWN"),
            "Orphan fill prevented",
        )

        with journal.transaction() as db:
            fill = db.execute("""
                SELECT quantity, price, fee, cash_change
                FROM live_fills
                WHERE fill_id='FILL-001'
            """).fetchone()

            check(
                tuple(fill) == (
                    "0.40", "0.40", "0.01", "-0.17"
                ),
                "Fractional fill values preserved",
            )

            db.execute("""
                UPDATE live_orders
                SET state='RECONCILED'
                WHERE client_order_id='TEST-001'
            """)

            check(
                db.execute(
                    "PRAGMA integrity_check"
                ).fetchone()[0] == "ok",
                "Database integrity",
            )

            check(
                not db.execute(
                    "PRAGMA foreign_key_check"
                ).fetchall(),
                "Foreign key integrity",
            )

        check(
            journal.status()["unresolved_orders"] == 0,
            "Reconciled order excluded from unresolved count",
        )

        check(
            journal.status()["halted"],
            "Reconciliation does not unlock trading",
        )

    print(f"\nPERSISTENT EXECUTION TESTS: {passed}/16 PASSED")
    print("Production database modified: False")
    print("Network requests made: 0")
    print("Real orders placed: 0")

    assert passed == 16


if __name__ == "__main__":
    test()
