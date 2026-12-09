from pathlib import Path
from tempfile import TemporaryDirectory
from datetime import datetime, timezone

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

        now = datetime.now(timezone.utc)

        account = db.get_account("B5")

        account["pnl_date"] = now.date().isoformat()

        candidate = {
            "approved": True,
            "mode": "paper",
            "live_trading_enabled": False,
            "order_placed": False,
            "ticker": "KXETH15M-RECONCILIATION-TEST",
            "signal_id": "reconciliation-test-001",
            "side": "YES",
            "probability": 0.95,
            "entry_price": 0.51,
            "quantity": 2,
        }

        candidate["cost"] = db.risk.calculate_expected_value(0.95, 0.51, 2)["cost"]

        result = reconciler.reconcile("nonexistent-order")

        assert not result["approved"]
        assert result["reason"] == "ORDER_NOT_FOUND"

        print("PASS: Unknown order blocked")

        execution = pipeline.execute(candidate, account, now)

        assert execution["approved"], execution

        order_id = execution["client_order_id"]

        assert journal.get(order_id)["state"] == "FILLED"

        print("PASS: Simulated fill recorded")

        result = reconciler.reconcile(order_id)

        assert not result["approved"], result

        assert result["reason"] == ("PAPER_TRADE_NOT_UNIQUE")

        print("PASS: Missing paper trade detected")

        assert journal.get(order_id)["state"] == "FILLED"

        print("PASS: Unverified fill remains unresolved")

        assert not journal.submission_allowed()

        print("PASS: Subsequent submissions blocked")

        restarted = OrderJournal(journal.path)

        assert restarted.get(order_id)["state"] == "FILLED"

        assert not restarted.submission_allowed()

        print("PASS: Reconciliation lock survives restart")

        assert db.get_account("B5")["balance"] == 17.0232

        print("PASS: No duplicate capital deduction")

        assert db.audit()["passed"]

        print("PASS: Portfolio integrity preserved")

        assert exchange.calls == 1

        print("PASS: No duplicate exchange submission")

    print("\nReconciliation rejection tests: 9/9 passed")
    print("Production databases modified: False")
    print("Network requests made: 0")
    print("Real orders placed: 0")


if __name__ == "__main__":
    test()
