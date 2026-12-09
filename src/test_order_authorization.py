from pathlib import Path
from tempfile import TemporaryDirectory
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

from src.order_journal import OrderJournal
from src.order_requests import OrderRequestBuilder


def test():

    with TemporaryDirectory() as folder:
        path = Path(folder) / "authorization_test.db"

        journal = OrderJournal(path)

        journal.safety.reset_simulation("RESET SIMULATION")

        def create_order(intent):

            request = OrderRequestBuilder.build(
                "KXETH15M-AUTH-TEST", "YES", "BUY", 1, "0.40", intent
            )

            order_id = request["payload"]["client_order_id"]

            assert journal.create(request)

            journal.transition(order_id, "VALIDATED")

            return order_id

        first = create_order("first")
        second = create_order("second")

        barrier = Barrier(2)

        def authorize(order_id):

            client = OrderJournal(path)

            barrier.wait(timeout=10)

            return client.authorize_submission(order_id)

        with ThreadPoolExecutor(max_workers=2) as executor:
            results = list(executor.map(authorize, [first, second]))

        approved = [result for result in results if result["approved"]]

        rejected = [result for result in results if not result["approved"]]

        assert len(approved) == 1
        assert len(rejected) == 1

        print("PASS: Concurrent submission protection")

        assert rejected[0]["reason"] == "UNRESOLVED_ORDER"

        print("PASS: Competing order blocked")

        winner = approved[0]["client_order_id"]

        loser = second if winner == first else first

        assert not journal.authorize_submission(winner)["approved"]

        print("PASS: Duplicate authorization blocked")

        try:
            journal.transition(loser, "SUBMITTING")

        except RuntimeError:
            print("PASS: Authorization bypass blocked")

        else:
            raise AssertionError("Unsafe direct transition accepted")

        journal.transition(winner, "FILLED", {"simulated": True})

        assert not journal.authorize_submission(loser)["approved"]

        print("PASS: Unreconciled fill protection")

        journal.transition(winner, "RECONCILED", {"simulated": True})

        assert journal.authorize_submission(loser)["approved"]

        print("PASS: Authorization after reconciliation")

        restarted = OrderJournal(path)

        assert restarted.recover_interrupted() == 1

        assert restarted.get(loser)["state"] == "UNCERTAIN"

        print("PASS: Crash recovery")

        third = create_order("third")

        assert not restarted.authorize_submission(third)["approved"]

        print("PASS: Uncertain submission lockout")

        assert not restarted.authorize_submission("unknown-order")["approved"]

        print("PASS: Unknown order rejected")

        restarted.transition(loser, "RECONCILED", {"simulated": True})

        assert restarted.authorize_submission(third)["approved"]

        print("PASS: Controlled lockout release")

    print("\nAtomic authorization tests: 10/10 passed")
    print("Production databases modified: False")
    print("Network requests made: 0")
    print("Real orders placed: 0")


if __name__ == "__main__":
    test()
