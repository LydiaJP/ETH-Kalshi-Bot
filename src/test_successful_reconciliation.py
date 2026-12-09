import pandas as pd

from pathlib import Path
from tempfile import TemporaryDirectory

from src.capital_ai import CapitalDB
from src.order_journal import OrderJournal
from src.order_executor import SimulatedExchange
from src.execution_pipeline import ExecutionPipeline
from src.fill_reconciliation import FillReconciliation


def test():

    with TemporaryDirectory() as folder:
        root = Path(folder)

        db = CapitalDB(root / "capital_test.db", starting_balance=17.0232)

        journal = OrderJournal(root / "journal_test.db")

        journal.safety.reset_simulation("RESET SIMULATION")

        exchange = SimulatedExchange("filled")

        pipeline = ExecutionPipeline(journal, db.risk, exchange)

        reconciler = FillReconciliation(journal, db)

        now = pd.Timestamp.now(tz="UTC")

        from datetime import timedelta

        end = now + timedelta(minutes=10)

        account = db.get_account("B5")

        candidate = {
            "approved": True,
            "mode": "paper",
            "live_trading_enabled": False,
            "order_placed": False,
            "ticker": "KXETH15M-FINAL-TEST",
            "signal_id": "final-test-001",
            "side": "YES",
            "probability": 0.95,
            "entry_price": 0.51,
            "quantity": 2,
            "contract_end": end.isoformat(),
        }

        candidate.update(db.risk.calculate_expected_value(0.95, 0.51, 2))

        execution = pipeline.execute(candidate, account, now)

        assert execution["approved"], execution

        order_id = execution["client_order_id"]

        print("PASS: Simulated order filled")

        assert journal.get(order_id)["state"] == "FILLED"

        assert not journal.submission_allowed()

        print("PASS: Unreconciled order blocks submission")

        # Insert a synthetic signal and paper purchase.
        # This fixture is restricted to temporary databases.

        from src.control_test_support import authorized_test_transaction

        with authorized_test_transaction(db) as connection:
            connection.execute(
                """
                INSERT INTO signals (
                    signal_id,
                    ticker,
                    side,
                    probability,
                    signal_time,
                    execution_time,
                    contract_end,
                    status,
                    payload,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?,
                        'PROCESSED', ?, ?)
            """,
                (
                    candidate["signal_id"],
                    candidate["ticker"],
                    candidate["side"],
                    candidate["probability"],
                    now.isoformat(),
                    now.isoformat(),
                    end.isoformat(),
                    db.encode(candidate),
                    now.isoformat(),
                ),
            )

            current_account = db.account_state(connection, "B5", now)

            recorded = db.insert_trade(connection, candidate, current_account, now)

        assert recorded["paper_trade_recorded"]

        print("PASS: Paper purchase recorded")

        expected_balance = 17.0232 - candidate["cost"]

        actual_balance = db.get_account("B5")["balance"]

        assert abs(actual_balance - expected_balance) < 1e-8

        print("PASS: Exact capital deduction")

        assert db.audit()["passed"]

        print("PASS: Portfolio accounting verified")

        result = reconciler.reconcile(order_id)

        assert result["approved"], result

        assert result["reason"] == "FILL_RECONCILED"

        print("PASS: Successful fill reconciliation")

        assert journal.get(order_id)["state"] == ("RECONCILED")

        print("PASS: Journal state reconciled")

        assert journal.submission_allowed()

        print("PASS: Reconciliation lock released")

        duplicate = reconciler.reconcile(order_id)

        assert not duplicate["approved"]

        print("PASS: Duplicate reconciliation blocked")

        assert abs(db.get_account("B5")["balance"] - expected_balance) < 1e-8

        print("PASS: No duplicate capital deduction")

        restarted = OrderJournal(journal.path)

        assert restarted.get(order_id)["state"] == ("RECONCILED")

        print("PASS: Reconciliation survives restart")

        assert exchange.calls == 1

        print("PASS: Exactly one simulated submission")

        assert db.audit()["passed"]

        print("PASS: Final database integrity")

        print("\n=== SIMULATED LIFECYCLE ===")
        print("Starting balance: $17.0232")
        print(f"Purchase cost: ${candidate['cost']:.2f}")
        print(f"Remaining cash: ${actual_balance:.4f}")
        print("Order state: RECONCILED")

    print("\nSuccessful reconciliation tests: 13/13 passed")
    print("Production databases modified: False")
    print("Real orders placed: 0")


if __name__ == "__main__":
    test()
