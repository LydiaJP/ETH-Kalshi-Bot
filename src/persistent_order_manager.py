
import json
from decimal import Decimal

from src.live_order_journal import LiveOrderJournal
from src.live_journal_validation import LiveJournalValidation
from src.live_fractional_authorization import (
    LiveFractionalAuthorization,
)


class PersistentOrderManager(LiveOrderJournal):

    def __init__(self, path):
        super().__init__(path)

        # Restrict this implementation to isolated testing.
        if self.path.resolve() == (
            self.ROOT / "data/live_orders.db"
        ).resolve():
            raise PermissionError(
                "Production journal writes disabled"
            )

    def reserve(
        self,
        request,
        market,
        cash,
        probability,
        daily_remaining,
        total_remaining,
    ):
        authorization = LiveFractionalAuthorization.evaluate(
            request,
            market,
            cash,
            probability,
            daily_remaining,
            total_remaining,
        )

        if not authorization["approved"]:
            return authorization

        order_id = authorization["client_order_id"]
        timestamp = self.now()

        with self.transaction() as connection:

            safety = connection.execute(
                "SELECT halted FROM live_safety WHERE id=1"
            ).fetchone()

            if safety is None or safety["halted"]:
                raise PermissionError("SAFETY_HALTED")

            existing = connection.execute(
                """
                SELECT client_order_id
                FROM live_orders
                WHERE client_order_id=?
                """,
                (order_id,),
            ).fetchone()

            if existing:
                raise RuntimeError("DUPLICATE_ORDER")

            unresolved = connection.execute(
                """
                SELECT COUNT(*)
                FROM live_orders
                WHERE state IN (
                    'RESERVED', 'SUBMITTING',
                    'UNCERTAIN', 'FILLED',
                    'PARTIALLY_FILLED', 'UNFILLED'
                )
                """
            ).fetchone()[0]

            if unresolved:
                raise RuntimeError("UNRESOLVED_ORDER")

            connection.execute(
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
                VALUES (
                    ?, ?, ?, 'BUY', ?, ?, ?,
                    'RESERVED', ?, ?, ?
                )
                """,
                (
                    order_id,
                    authorization["ticker"],
                    authorization["side"],
                    authorization["quantity"],
                    authorization["limit_price"],
                    authorization["reserved_amount"],
                    json.dumps(request, allow_nan=False),
                    timestamp,
                    timestamp,
                ),
            )

            connection.execute(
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
                    json.dumps(authorization),
                    timestamp,
                ),
            )

        return {
            **authorization,
            "state": "RESERVED",
            "mode": "isolated_simulation",
        }

    def get(self, order_id):
        with self.transaction() as connection:
            row = connection.execute(
                """
                SELECT *
                FROM live_orders
                WHERE client_order_id=?
                """,
                (order_id,),
            ).fetchone()

            return dict(row) if row else None

    def reserved_cash(self):
        with self.transaction() as connection:
            rows = connection.execute(
                """
                SELECT reserved_amount
                FROM live_orders
                WHERE state IN (
                    'RESERVED', 'SUBMITTING',
                    'UNCERTAIN', 'FILLED',
                    'PARTIALLY_FILLED', 'UNFILLED'
                )
                """
            ).fetchall()

            return sum(
                (
                    Decimal(row["reserved_amount"])
                    for row in rows
                ),
                Decimal(0),
            )

    def transition(
        self,
        order_id,
        target,
        evidence=None,
    ):
        evidence = evidence or {}

        with self.transaction() as connection:

            row = connection.execute(
                """
                SELECT *
                FROM live_orders
                WHERE client_order_id=?
                """,
                (order_id,),
            ).fetchone()

            if row is None:
                raise RuntimeError("ORDER_NOT_FOUND")

            previous = row["state"]

            LiveJournalValidation.validate_transition(
                previous,
                target,
            )

            if target == "SUBMITTING":
                safety = connection.execute(
                    "SELECT halted FROM live_safety WHERE id=1"
                ).fetchone()

                if safety is None or safety["halted"]:
                    raise PermissionError("SAFETY_HALTED")

            if target not in (
                "SUBMITTING",
                "UNCERTAIN",
            ):
                raise PermissionError(
                    "Terminal transitions require reconciliation"
                )

            timestamp = self.now()

            connection.execute(
                """
                UPDATE live_orders
                SET state=?, updated_at=?
                WHERE client_order_id=?
                """,
                (target, timestamp, order_id),
            )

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
                    order_id,
                    previous,
                    target,
                    json.dumps(evidence),
                    timestamp,
                ),
            )

            if target == "UNCERTAIN":
                connection.execute(
                    """
                    UPDATE live_safety
                    SET halted=1,
                        reason='UNRESOLVED_SUBMISSION'
                    WHERE id=1
                    """
                )

        return self.get(order_id)
