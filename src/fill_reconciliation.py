import json

from decimal import Decimal, InvalidOperation

from src.order_requests import OrderRequestBuilder


class FillReconciliation:
    def __init__(self, journal, database):

        self.journal = journal
        self.database = database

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

    def reconcile(self, order_id):

        try:
            return self.verify(order_id)

        except Exception as error:
            return self.result(
                False,
                "RECONCILIATION_ERROR",
                error=type(error).__name__,
                message=str(error),
            )

    def verify(self, order_id):

        order = self.journal.get(order_id)

        if order is None:
            return self.result(False, "ORDER_NOT_FOUND")

        if order["state"] != "FILLED":
            return self.result(False, "ORDER_NOT_FILLED", state=order["state"])

        request = json.loads(order["request_json"])
        response = json.loads(order["response_json"])

        if (
            request.get("mode") != "simulation"
            or request.get("live_trading_enabled") is not False
            or request.get("order_placed") is not False
        ):
            return self.result(False, "UNSAFE_REQUEST")

        intent = request["intent"]
        payload = request["payload"]

        expected_request = OrderRequestBuilder.build(
            payload["ticker"],
            intent["side"],
            intent["action"],
            intent["quantity"],
            intent["price"],
            intent["intent_id"],
        )

        if request != expected_request:
            return self.result(False, "REQUEST_INTEGRITY_FAILURE")

        if intent["action"] != "BUY":
            return self.result(False, "UNSUPPORTED_ORDER_ACTION")

        if (
            response.get("status") != "filled"
            or response.get("simulated") is not True
            or response.get("client_order_id") != order_id
            or payload["client_order_id"] != order_id
            or response.get("filled_count") != payload["count"]
            or response.get("price") != payload["price"]
        ):
            return self.result(False, "FILL_INTEGRITY_FAILURE")

        with self.database.reader() as connection:
            trades = connection.execute(
                """
                SELECT *
                FROM trades
                WHERE account_id = 'B5'
                  AND signal_id = ?
            """,
                (intent["intent_id"],),
            ).fetchall()

            if len(trades) != 1:
                return self.result(
                    False, "PAPER_TRADE_NOT_UNIQUE", matching_trades=len(trades)
                )

            trade = dict(trades[0])

            if (
                trade["ticker"] != payload["ticker"]
                or trade["side"] != intent["side"]
                or trade["quantity"] != intent["quantity"]
            ):
                return self.result(False, "TRADE_IDENTITY_MISMATCH")

            try:
                price = Decimal(str(intent["price"]))
                recorded_price = Decimal(str(trade["entry_price"]))

            except InvalidOperation:
                return self.result(False, "INVALID_TRADE_PRICE")

            if price != recorded_price:
                return self.result(False, "TRADE_PRICE_MISMATCH")

            expected = self.database.risk.calculate_expected_value(
                trade["probability"], float(price), trade["quantity"]
            )

            expected_cost = self.database.to_units(expected["cost"])

            expected_fee = self.database.to_units(expected["fee"])

            if (
                trade["cost_units"] != expected_cost
                or trade["fee_units"] != expected_fee
            ):
                return self.result(False, "TRADE_COST_MISMATCH")

            purchases = connection.execute(
                """
                SELECT *
                FROM ledger
                WHERE account_id = 'B5'
                  AND trade_id = ?
                  AND event_type = 'PAPER_PURCHASE'
            """,
                (trade["trade_id"],),
            ).fetchall()

            if len(purchases) != 1:
                return self.result(False, "PURCHASE_LEDGER_NOT_UNIQUE")

            purchase = dict(purchases[0])

            if purchase["amount_units"] != -expected_cost:
                return self.result(False, "LEDGER_COST_MISMATCH")

        audit = self.database.audit()

        if audit.get("passed") is not True:
            return self.result(False, "DATABASE_AUDIT_FAILED")

        evidence = {
            "simulated": True,
            "verified": True,
            "account_id": "B5",
            "client_order_id": order_id,
            "trade_id": trade["trade_id"],
            "ticker": trade["ticker"],
            "side": trade["side"],
            "quantity": trade["quantity"],
            "entry_price": str(price),
            "cost_units": expected_cost,
            "fee_units": expected_fee,
            "ledger_id": purchase["ledger_id"],
            "database_audit_passed": True,
        }

        self.journal.transition(order_id, "RECONCILED", evidence)

        return self.result(True, "FILL_RECONCILED", evidence=evidence)
