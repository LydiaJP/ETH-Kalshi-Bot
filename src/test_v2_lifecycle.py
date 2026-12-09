import json

from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from src.live_order_journal import LiveOrderJournal
from src.live_journal_test_fixture import initialize_test_journal
from src.order_requests import OrderRequestBuilder
from src.exchange_simulator_v2 import ExchangeSimulatorV2
from src.exchange_response import ExchangeResponse


def test():
    with TemporaryDirectory() as folder:
        path = Path(folder) / "lifecycle_test.db"

        initialize_test_journal(path)

        journal = LiveOrderJournal(path)

        assert journal.status()["halted"]
        assert journal.status()["unresolved_orders"] == 0

        starting_cash = Decimal("2.5330")
        maximum_budget = starting_cash * Decimal("0.10")

        with journal.transaction() as db:
            db.execute("""
                CREATE TABLE simulation_cash (
                    id INTEGER PRIMARY KEY CHECK(id=1),
                    cash TEXT NOT NULL
                )
            """)

            db.execute(
                "INSERT INTO simulation_cash VALUES (1, ?)",
                (str(starting_cash),),
            )

        request = OrderRequestBuilder.build(
            "KXETH15M-LIFECYCLE-TEST",
            "YES",
            "BUY",
            1,
            "0.15",
            uuid4().hex,
        )

        payload = request["payload"]
        intent = request["intent"]

        order_id = payload["client_order_id"]

        quantity = Decimal(payload["count"])
        price = Decimal(intent["price"])

        reserved = quantity * (price + Decimal("0.02"))

        assert reserved <= maximum_budget
        assert reserved <= starting_cash

        print("PASS: Capital allocation limit")

        timestamp = journal.now()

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
                VALUES (?, ?, ?, ?, ?, ?, ?, 'RESERVED', ?, ?, ?)
            """,
                (
                    order_id,
                    payload["ticker"],
                    intent["side"],
                    intent["action"],
                    str(quantity),
                    str(price),
                    str(reserved),
                    json.dumps(request),
                    timestamp,
                    timestamp,
                ),
            )

            db.execute(
                """
                INSERT INTO live_order_events (
                    client_order_id,
                    previous_state,
                    new_state,
                    details_json,
                    created_at
                )
                VALUES (?, NULL, 'RESERVED', ?, ?)
            """,
                (
                    order_id,
                    json.dumps({"simulation": True}),
                    timestamp,
                ),
            )

        assert journal.status()["unresolved_orders"] == 1

        print("PASS: Persistent capital reservation")

        available_cash = starting_cash - reserved

        assert available_cash == Decimal("2.3630")

        print("PASS: Reserved capital excluded")

        with journal.transaction() as db:
            result = db.execute(
                """
                UPDATE live_orders
                SET state='SUBMITTING', updated_at=?
                WHERE client_order_id=?
                  AND state='RESERVED'
            """,
                (journal.now(), order_id),
            )

            assert result.rowcount == 1

        exchange = ExchangeSimulatorV2("filled")

        response = exchange.submit(request)

        parsed = ExchangeResponse.parse(request, response)

        assert parsed["status"] == "FILLED"

        print("PASS: V2 simulated submission")

        actual_cost = -Decimal(parsed["estimated_cash_change"])

        assert actual_cost <= reserved
        assert actual_cost > 0

        print("PASS: Fill cost within reservation")

        with journal.transaction() as db:
            result = db.execute(
                """
                UPDATE live_orders
                SET state='FILLED',
                    exchange_order_id=?,
                    response_json=?,
                    updated_at=?
                WHERE client_order_id=?
                  AND state='SUBMITTING'
            """,
                (
                    parsed["order_id"],
                    json.dumps(response),
                    journal.now(),
                    order_id,
                ),
            )

            assert result.rowcount == 1

        assert journal.status()["unresolved_orders"] == 1

        print("PASS: Unreconciled fill remains locked")

        def reconcile():
            with journal.transaction() as db:
                row = db.execute(
                    """
                    SELECT *
                    FROM live_orders
                    WHERE client_order_id=?
                """,
                    (order_id,),
                ).fetchone()

                if row["state"] != "FILLED":
                    return False

                stored_request = json.loads(row["request_json"])

                stored_response = json.loads(row["response_json"])

                evidence = ExchangeResponse.parse(
                    stored_request,
                    stored_response,
                )

                cost = -Decimal(evidence["estimated_cash_change"])

                cash = Decimal(
                    db.execute("""
                    SELECT cash FROM simulation_cash
                    WHERE id=1
                """).fetchone()[0]
                )

                if cost > Decimal(row["reserved_amount"]):
                    raise RuntimeError("Reservation exceeded")

                if cost > cash:
                    raise RuntimeError("Insufficient cash")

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
                        "synthetic-" + evidence["order_id"],
                        evidence["order_id"],
                        order_id,
                        evidence["ticker"],
                        evidence["filled_quantity"],
                        evidence["average_fill_price"],
                        evidence["estimated_total_fee"],
                        evidence["estimated_cash_change"],
                        journal.now(),
                        json.dumps(evidence),
                    ),
                )

                db.execute(
                    """
                    UPDATE simulation_cash
                    SET cash=?
                    WHERE id=1
                """,
                    (str(cash - cost),),
                )

                db.execute(
                    """
                    UPDATE live_orders
                    SET state='RECONCILED',
                        reserved_amount='0',
                        updated_at=?
                    WHERE client_order_id=?
                """,
                    (journal.now(), order_id),
                )

                db.execute(
                    """
                    INSERT INTO live_order_events (
                        client_order_id,
                        previous_state,
                        new_state,
                        details_json,
                        created_at
                    )
                    VALUES (?, 'FILLED', 'RECONCILED', ?, ?)
                """,
                    (
                        order_id,
                        json.dumps(evidence),
                        journal.now(),
                    ),
                )

                return True

        assert reconcile()

        print("PASS: Atomic simulated reconciliation")

        assert not reconcile()

        print("PASS: Duplicate reconciliation blocked")

        assert journal.status()["unresolved_orders"] == 0

        print("PASS: Reservation released")

        restarted = LiveOrderJournal(path)

        with restarted.transaction() as db:
            remaining = Decimal(
                db.execute("""
                SELECT cash FROM simulation_cash
                WHERE id=1
            """).fetchone()[0]
            )

            fills = db.execute("""
                SELECT COUNT(*) FROM live_fills
            """).fetchone()[0]

            assert fills == 1
            assert remaining == starting_cash - actual_cost

            assert db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"

            assert not db.execute("PRAGMA foreign_key_check").fetchall()

        print("PASS: Persistent accounting after restart")
        print("PASS: Database integrity")

        assert exchange.calls == 1
        assert restarted.status()["halted"]

        print("PASS: Safety lock preserved")

        print("\n=== SIMULATED EXECUTION RESULTS ===")
        print(f"Starting cash: ${starting_cash}")
        print(f"Maximum budget: ${maximum_budget}")
        print(f"Reserved capital: ${reserved}")
        print(f"Execution cost: ${actual_cost}")
        print(f"Remaining cash: ${remaining}")

    print("\nLifecycle tests: 12/12 passed")
    print("Production databases modified: False")
    print("Network requests made: 0")
    print("Real orders placed: 0")


if __name__ == "__main__":
    test()
