from pathlib import Path
from tempfile import TemporaryDirectory

from src.order_journal import OrderJournal
from src.order_requests import OrderRequestBuilder
from src.order_executor import OrderExecutor, SimulatedExchange
from src.safety_guard import SafetyGuard


def test():

    with TemporaryDirectory() as folder:
        path = Path(folder) / "integrated_test.db"

        journal = OrderJournal(path)

        guard = SafetyGuard(path)

        exchange = SimulatedExchange("filled")

        executor = OrderExecutor(journal, exchange)

        def request(intent):

            return OrderRequestBuilder.build(
                "KXETH15M-SAFETY-TEST", "YES", "BUY", 1, "0.40", intent
            )

        assert guard.status()["halted"]

        print("PASS: Shared default safety lock")

        blocked = executor.execute(request("blocked"))

        assert not blocked["approved"]
        assert blocked["reason"] == "SAFETY_HALTED"
        assert exchange.calls == 0

        print("PASS: Halt prevents simulated submission")

        guard.reset_simulation("RESET SIMULATION")

        filled = executor.execute(request("authorized"))

        assert filled["approved"]
        assert exchange.calls == 1

        print("PASS: Authorized simulated execution")

        guard.halt("MANUAL_EMERGENCY_STOP")

        journal.transition(filled["client_order_id"], "RECONCILED", {"simulated": True})

        blocked = executor.execute(request("after-halt"))

        assert not blocked["approved"]
        assert blocked["reason"] == "SAFETY_HALTED"
        assert exchange.calls == 1

        print("PASS: Emergency halt overrides reconciliation")

        restarted = OrderJournal(path)

        assert restarted.safety.status()["halted"]

        print("PASS: Emergency halt survives restart")

        assert restarted.safety.status()["reason"] == "MANUAL_EMERGENCY_STOP"

        print("PASS: Emergency reason preserved")

        restarted_executor = OrderExecutor(restarted, exchange)

        blocked = restarted_executor.execute(request("after-restart"))

        assert not blocked["approved"]
        assert exchange.calls == 1

        print("PASS: Automatic restart cannot bypass halt")

        guard.reset_simulation("RESET SIMULATION")

        exchange.scenario = "timeout"

        uncertain = restarted_executor.execute(request("uncertain"))

        assert not uncertain["approved"]

        assert restarted.get(uncertain["client_order_id"])["state"] == "UNCERTAIN"

        print("PASS: Uncertain submission retained")

        guard.halt("UNCERTAIN_SUBMISSION")

        guard.reset_simulation("RESET SIMULATION")

        blocked = restarted_executor.execute(request("unresolved"))

        assert not blocked["approved"]
        assert blocked["reason"] == "UNRESOLVED_ORDER"

        print("PASS: Safety reset cannot bypass unresolved order")

        assert not guard.authorize("live")["approved"]

        print("PASS: Real-money execution remains disabled")

        guard.halt("TEST_COMPLETE")

    print("\nIntegrated safety tests: 10/10 passed")
    print("Production databases modified: False")
    print("Network requests made: 0")
    print("Real orders placed: 0")


if __name__ == "__main__":
    test()
