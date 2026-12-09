
import json
from decimal import Decimal
from src.persistent_order_manager import PersistentOrderManager


class PersistentFillReconciliation(PersistentOrderManager):

    @staticmethod
    def number(value):
        value = Decimal(str(value))

        if not value.is_finite() or value < 0:
            raise ValueError("INVALID_FINANCIAL_VALUE")

        return value

    def reconcile_simulated(self, client_id, order, fills):

        exchange_id = order["order_id"]

        if not exchange_id.startswith("sim-"):
            raise PermissionError("SIMULATION_ONLY")

        with self.transaction() as connection:

            local = connection.execute(
                """
                SELECT * FROM live_orders
                WHERE client_order_id=?
                """,
                (client_id,),
            ).fetchone()

            if local is None:
                raise RuntimeError("ORDER_NOT_FOUND")

            if local["state"] not in (
                "SUBMITTING", "UNCERTAIN"
            ):
                raise RuntimeError("INVALID_ORDER_STATE")

            if (
                order["client_order_id"] != client_id
                or order["ticker"] != local["ticker"]
                or order["outcome_side"].upper() != local["side"]
                or order["action"].upper() != local["action"]
                or order["exchange_index"] != 2
            ):
                raise ValueError("ORDER_IDENTITY_MISMATCH")

            if order["status"] not in (
                "executed", "canceled", "cancelled"
            ):
                raise ValueError("ORDER_NOT_TERMINAL")

            requested = self.number(
                local["requested_quantity"]
            )

            expected = self.number(
                order["fill_count_fp"]
            )

            if self.number(order["initial_count_fp"]) != requested:
                raise ValueError("REQUESTED_QUANTITY_MISMATCH")

            if self.number(order["remaining_count_fp"]) != 0:
                raise ValueError("ORDER_STILL_OPEN")

            if expected not in (Decimal(0), requested):
                raise ValueError("FOK_QUANTITY_MISMATCH")

            quantity = Decimal(0)
            gross = Decimal(0)
            fees = Decimal(0)
            seen = set()
            timestamp = self.now()

            for fill in fills:

                fill_id = fill["fill_id"]

                if not fill_id.startswith("sim-"):
                    raise PermissionError("SIMULATION_ONLY")

                if fill_id in seen:
                    raise ValueError("DUPLICATE_FILL")

                seen.add(fill_id)

                if (
                    fill["order_id"] != exchange_id
                    or fill["ticker"] != local["ticker"]
                    or fill["outcome_side"].upper() != local["side"]
                    or fill["action"].upper() != local["action"]
                    or fill["exchange_index"] != 2
                    or fill["book_side"] != order["book_side"]
                ):
                    raise ValueError("FILL_IDENTITY_MISMATCH")

                qty = self.number(fill["count_fp"])

                price = self.number(
                    fill[
                        local["side"].lower()
                        + "_price_dollars"
                    ]
                )

                fee = self.number(fill["fee_cost"])

                if qty <= 0 or qty % Decimal("0.01"):
                    raise ValueError("INVALID_QUANTITY")

                if price > 1:
                    raise ValueError("INVALID_PRICE")

                if price > self.number(local["limit_price"]):
                    raise ValueError("LIMIT_PRICE_EXCEEDED")

                amount = qty * price
                cash_change = -amount - fee

                quantity += qty
                gross += amount
                fees += fee

                connection.execute(
                    """
                    INSERT INTO live_fills (
                        fill_id, exchange_order_id,
                        client_order_id, ticker,
                        quantity, price, fee,
                        cash_change, filled_at, raw_json
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        fill_id, exchange_id,
                        client_id, local["ticker"],
                        str(qty), str(price), str(fee),
                        str(cash_change), timestamp,
                        json.dumps(fill),
                    ),
                )

            expected_fees = (
                self.number(order["maker_fees_dollars"])
                + self.number(order["taker_fees_dollars"])
            )

            if quantity != expected:
                raise ValueError("FILL_QUANTITY_MISMATCH")

            if fees != expected_fees:
                raise ValueError("FEE_MISMATCH")

            if gross + fees > self.number(
                local["reserved_amount"]
            ):
                raise ValueError("RESERVATION_EXCEEDED")

            terminal = (
                "FILLED" if quantity else "UNFILLED"
            )

            previous = local["state"]

            for state in (terminal, "RECONCILED"):

                connection.execute(
                    """
                    INSERT INTO live_order_events (
                        client_order_id,
                        previous_state,
                        new_state,
                        details_json,
                        created_at
                    )
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        client_id, previous, state,
                        json.dumps({
                            "simulation": True,
                            "quantity": str(quantity),
                            "fees": str(fees),
                        }),
                        timestamp,
                    ),
                )

                previous = state

            connection.execute(
                """
                UPDATE live_orders
                SET exchange_order_id=?,
                    response_json=?,
                    state='RECONCILED',
                    updated_at=?
                WHERE client_order_id=?
                """,
                (
                    exchange_id,
                    json.dumps(order),
                    timestamp,
                    client_id,
                ),
            )

        return {
            "state": "RECONCILED",
            "quantity": str(quantity),
            "gross": str(gross),
            "fees": str(fees),
            "cash_change": str(-gross-fees),
            "mode": "isolated_simulation",
            "live_submission_authorized": False,
            "order_placed": False,
        }
