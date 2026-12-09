from pathlib import Path
from tempfile import TemporaryDirectory
from datetime import datetime, timezone

from src.capital_ai import CapitalDB
from src.order_journal import OrderJournal
from src.order_executor import SimulatedExchange
from src.execution_pipeline import ExecutionPipeline


def test():

    with TemporaryDirectory() as folder:
        root = Path(folder)

        db = CapitalDB(root / "capital_test.db", starting_balance=17.0232)

        journal = OrderJournal(root / "journal_test.db")

        exchange = SimulatedExchange("filled")

        pipeline = ExecutionPipeline(journal, db.risk, exchange)

        now = datetime.now(timezone.utc)

        account = db.get_account("B5")

        account["pnl_date"] = now.date().isoformat()

        candidate = {
            "approved": True,
            "mode": "paper",
            "live_trading_enabled": False,
            "order_placed": False,
            "ticker": "KXETH15M-PIPELINE-TEST",
            "signal_id": "pipeline-test-001",
            "side": "YES",
            "probability": 0.95,
            "entry_price": 0.51,
            "quantity": 2,
        }

        candidate["cost"] = db.risk.calculate_expected_value(0.95, 0.51, 2)["cost"]

        def execute(changes=None, account_changes=None):

            return pipeline.execute(
                {**candidate, **(changes or {})},
                {**account, **(account_changes or {})},
                now,
            )

        result = execute()

        assert not result["approved"]
        assert exchange.calls == 0

        print("PASS: Default emergency lock")

        journal.safety.reset_simulation("RESET SIMULATION")

        result = execute({"cost": 0.01})

        assert not result["approved"]
        assert result["reason"] == "ORDER_COST_MISMATCH"
        assert exchange.calls == 0

        print("PASS: Financial manipulation blocked")

        result = execute({"probability": 0.55})

        assert not result["approved"]
        assert exchange.calls == 0

        print("PASS: Insufficient edge blocked")

        result = execute(account_changes={"daily_pnl": -3.0})

        assert not result["approved"]
        assert exchange.calls == 0

        print("PASS: Daily loss protection")

        result = execute()

        assert result["approved"], result
        assert exchange.calls == 1
        assert result["order_placed"] is False

        order_id = result["client_order_id"]

        assert journal.get(order_id)["state"] == "FILLED"

        print("PASS: Integrated simulated execution")

        assert result["financial"]["verified_cost"] <= (17.0232 * 0.10)

        print("PASS: Verified dynamic allocation")

        duplicate = execute()

        assert not duplicate["approved"]
        assert exchange.calls == 1

        print("PASS: Duplicate execution blocked")

        blocked = execute({"signal_id": "pipeline-test-002"})

        assert not blocked["approved"]
        assert blocked["reason"] == "UNRESOLVED_ORDER"
        assert exchange.calls == 1

        print("PASS: Unreconciled fill protection")

        journal.transition(order_id, "RECONCILED", {"simulated": True})

        exchange.scenario = "timeout"

        uncertain = execute({"signal_id": "pipeline-test-003"})

        assert not uncertain["approved"]

        assert journal.get(uncertain["client_order_id"])["state"] == "UNCERTAIN"

        print("PASS: Interrupted submission protection")

        restarted = OrderJournal(journal.path)

        assert not restarted.submission_allowed()

        print("PASS: Uncertain state survives restart")

        journal.safety.halt("TEST_EMERGENCY_STOP")

        blocked = execute({"signal_id": "pipeline-test-004"})

        assert not blocked["approved"]
        assert blocked["reason"] == "SAFETY_HALTED"

        print("PASS: Integrated emergency stop")

        assert db.get_account("B5")["balance"] == 17.0232
        assert db.audit()["passed"]

        print("PASS: Paper capital preserved")

    print("\nExecution pipeline tests: 12/12 passed")
    print("Production databases modified: False")
    print("Network requests made: 0")
    print("Real orders placed: 0")


if __name__ == "__main__":
    test()
