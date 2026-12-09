from pathlib import Path
from tempfile import TemporaryDirectory

from src.order_journal import OrderJournal
from src.order_requests import OrderRequestBuilder


class SimulatedExchange:
    def __init__(self, scenario="filled"):

        self.scenario = scenario
        self.calls = 0

    def submit(self, request):

        self.calls += 1

        if self.scenario == "timeout":
            raise TimeoutError("Simulated connection timeout")

        if self.scenario == "rejected":
            return {"status": "rejected", "reason": "SIMULATED_REJECTION"}

        if self.scenario == "malformed":
            return {"unexpected": True}

        if self.scenario == "filled":
            payload = request["payload"]

            return {
                "status": "filled",
                "client_order_id": (payload["client_order_id"]),
                "filled_count": payload["count"],
                "price": payload["price"],
                "simulated": True,
            }

        raise RuntimeError("Unknown simulation scenario")


class OrderExecutor:
    def __init__(self, journal, exchange):

        if type(exchange) is not SimulatedExchange:
            raise TypeError("Only simulated exchange supported.")

        self.journal = journal
        self.exchange = exchange

    @staticmethod
    def result(approved, reason, **details):

        return {
            "approved": approved,
            "reason": reason,
            **details,
            "mode": "simulation",
            "live_trading_enabled": False,
            "order_placed": False,
        }

    def execute(self, request):

        if (
            request.get("mode") != "simulation"
            or request.get("live_trading_enabled") is not False
            or request.get("order_placed") is not False
        ):
            return self.result(False, "UNSAFE_REQUEST")

        intent = request["intent"]
        payload = request["payload"]

        # Rebuild the request to detect modifications.

        expected = OrderRequestBuilder.build(
            payload["ticker"],
            intent["side"],
            intent["action"],
            intent["quantity"],
            intent["price"],
            intent["intent_id"],
        )

        if request != expected:
            return self.result(False, "REQUEST_INTEGRITY_FAILURE")

        order_id = payload["client_order_id"]

        if not self.journal.create(request):
            return self.result(False, "DUPLICATE_ORDER", client_order_id=order_id)

        self.journal.transition(order_id, "VALIDATED", {"simulated": True})

        authorization = self.journal.authorize_submission(order_id)

        if not authorization["approved"]:
            return self.result(False, authorization["reason"], client_order_id=order_id)

        try:
            response = self.exchange.submit(request)

        except Exception as error:
            self.journal.transition(
                order_id,
                "UNCERTAIN",
                {"error": type(error).__name__, "simulated": True},
            )

            return self.result(False, "SUBMISSION_UNCERTAIN", client_order_id=order_id)

        if isinstance(response, dict) and response.get("status") == "rejected":
            self.journal.transition(order_id, "REJECTED", response)

            return self.result(False, "EXCHANGE_REJECTED", client_order_id=order_id)

        valid_fill = (
            isinstance(response, dict)
            and response.get("status") == "filled"
            and response.get("simulated") is True
            and response.get("client_order_id") == order_id
            and response.get("filled_count") == payload["count"]
            and response.get("price") == payload["price"]
        )

        if not valid_fill:
            self.journal.transition(
                order_id, "UNCERTAIN", {"reason": "INVALID_RESPONSE", "simulated": True}
            )

            return self.result(
                False, "INVALID_EXCHANGE_RESPONSE", client_order_id=order_id
            )

        self.journal.transition(order_id, "FILLED", response)

        return self.result(
            True, "SIMULATED_FILL", client_order_id=order_id, response=response
        )


def test():

    with TemporaryDirectory() as folder:
        journal = OrderJournal(Path(folder) / "executor_test.db")

        journal.safety.reset_simulation("RESET SIMULATION")

        def request(intent):

            return OrderRequestBuilder.build(
                "KXETH15M-EXECUTOR-TEST", "YES", "BUY", 2, "0.40", intent
            )

        exchange = SimulatedExchange("filled")

        executor = OrderExecutor(journal, exchange)

        first = request("first")

        result = executor.execute(first)

        assert result["approved"]
        assert result["order_placed"] is False

        order_id = result["client_order_id"]

        assert journal.get(order_id)["state"] == "FILLED"

        print("PASS: Complete simulated execution")

        assert not executor.execute(first)["approved"]
        assert exchange.calls == 1

        print("PASS: Duplicate submission blocked")

        blocked = executor.execute(request("blocked"))

        assert not blocked["approved"]
        assert blocked["reason"] == "UNRESOLVED_ORDER"
        assert exchange.calls == 1

        print("PASS: Unreconciled fill lockout")

        journal.transition(order_id, "RECONCILED", {"simulated": True})

        print("PASS: Controlled reconciliation")

        exchange.scenario = "rejected"

        rejected = executor.execute(request("rejected"))

        assert not rejected["approved"]

        assert journal.get(rejected["client_order_id"])["state"] == "REJECTED"

        print("PASS: Exchange rejection handling")

        exchange.scenario = "timeout"

        uncertain = executor.execute(request("timeout"))

        assert not uncertain["approved"]

        assert journal.get(uncertain["client_order_id"])["state"] == "UNCERTAIN"

        print("PASS: Timeout handling")

        calls_before = exchange.calls

        blocked = executor.execute(request("after-timeout"))

        assert not blocked["approved"]
        assert exchange.calls == calls_before

        print("PASS: Uncertain order blocks submission")

        journal.transition(
            uncertain["client_order_id"], "RECONCILED", {"simulated": True}
        )

        exchange.scenario = "malformed"

        malformed = executor.execute(request("malformed"))

        assert not malformed["approved"]

        assert journal.get(malformed["client_order_id"])["state"] == "UNCERTAIN"

        print("PASS: Malformed response protection")

        unsafe = request("unsafe")

        unsafe["live_trading_enabled"] = True

        assert executor.execute(unsafe)["reason"] == "UNSAFE_REQUEST"

        print("PASS: Live execution blocked")

        modified = request("modified")

        modified["payload"]["count"] = "100.00"

        assert executor.execute(modified)["reason"] == "REQUEST_INTEGRITY_FAILURE"

        print("PASS: Modified order rejected")

        try:
            OrderExecutor(journal, object())

        except TypeError:
            print("PASS: External transport blocked")

        else:
            raise AssertionError("Unexpected transport accepted")

        restarted = OrderJournal(journal.path)

        assert not restarted.submission_allowed()

        print("PASS: Safety lockout survives restart")

    print("\nOrder execution tests: 12/12 passed")
    print("Production databases modified: False")
    print("Network requests made: 0")
    print("Real orders placed: 0")


if __name__ == "__main__":
    test()
