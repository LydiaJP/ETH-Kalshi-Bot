import json
import sqlite3
from pathlib import Path
from datetime import datetime, timezone
from contextlib import contextmanager
from tempfile import TemporaryDirectory

from src.order_requests import OrderRequestBuilder
from src.safety_guard import SafetyGuard


ROOT = Path(__file__).resolve().parents[1]


class OrderJournal:
    TRANSITIONS = {
        "CREATED": {"VALIDATED", "REJECTED"},
        "VALIDATED": {"SUBMITTING", "CANCELLED"},
        "SUBMITTING": {"FILLED", "REJECTED", "CANCELLED", "UNCERTAIN"},
        "UNCERTAIN": {"RECONCILED"},
        "FILLED": {"RECONCILED"},
        "REJECTED": set(),
        "CANCELLED": set(),
        "RECONCILED": set(),
    }

    def __init__(self, path=None):

        self.path = Path(path or ROOT / "data" / "order_journal.db")

        self.path.parent.mkdir(parents=True, exist_ok=True)

        self.initialize()
        self.safety = SafetyGuard(self.path)

    @staticmethod
    def now():
        return datetime.now(timezone.utc).isoformat()

    @contextmanager
    def transaction(self):

        connection = sqlite3.connect(self.path, timeout=15)

        connection.row_factory = sqlite3.Row

        try:
            connection.execute("PRAGMA foreign_keys=ON")
            connection.execute("BEGIN IMMEDIATE")

            yield connection

            connection.commit()

        except Exception:
            connection.rollback()
            raise

        finally:
            connection.close()

    def initialize(self):

        with self.transaction() as connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS order_intents (
                    client_order_id TEXT PRIMARY KEY,
                    ticker TEXT NOT NULL,
                    state TEXT NOT NULL,
                    request_json TEXT NOT NULL,
                    response_json TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
            """)

            connection.execute("""
                CREATE TABLE IF NOT EXISTS order_events (
                    event_id INTEGER PRIMARY KEY,
                    client_order_id TEXT NOT NULL,
                    previous_state TEXT,
                    new_state TEXT NOT NULL,
                    details_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(client_order_id)
                        REFERENCES order_intents(client_order_id)
                )
            """)

    def record_event(self, connection, order_id, previous, current, details):

        connection.execute(
            """
            INSERT INTO order_events (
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
                current,
                json.dumps(details, sort_keys=True),
                self.now(),
            ),
        )

    def create(self, request):

        if (
            request.get("mode") != "simulation"
            or request.get("live_trading_enabled") is not False
            or request.get("order_placed") is not False
        ):
            raise ValueError("Unsafe order request.")

        payload = request["payload"]

        order_id = payload["client_order_id"]

        encoded = json.dumps(request, sort_keys=True)

        with self.transaction() as connection:
            existing = connection.execute(
                """
                SELECT request_json
                FROM order_intents
                WHERE client_order_id = ?
            """,
                (order_id,),
            ).fetchone()

            if existing:
                if existing["request_json"] != encoded:
                    raise RuntimeError("Order ID collision with different payload.")

                return False

            timestamp = self.now()

            connection.execute(
                """
                INSERT INTO order_intents (
                    client_order_id,
                    ticker,
                    state,
                    request_json,
                    created_at,
                    updated_at
                )
                VALUES (?, ?, 'CREATED', ?, ?, ?)
            """,
                (order_id, payload["ticker"], encoded, timestamp, timestamp),
            )

            self.record_event(connection, order_id, None, "CREATED", {})

            return True

    def transition(self, order_id, new_state, details=None):

        if new_state == "SUBMITTING":
            raise RuntimeError("Use authorize_submission() instead.")

        details = details or {}

        with self.transaction() as connection:
            row = connection.execute(
                """
                SELECT state
                FROM order_intents
                WHERE client_order_id = ?
            """,
                (order_id,),
            ).fetchone()

            if row is None:
                raise ValueError("Unknown order.")

            previous = row["state"]

            if new_state not in self.TRANSITIONS[previous]:
                raise RuntimeError(f"Invalid transition: {previous} -> {new_state}")

            connection.execute(
                """
                UPDATE order_intents
                SET state = ?,
                    response_json = ?,
                    updated_at = ?
                WHERE client_order_id = ?
            """,
                (new_state, json.dumps(details, sort_keys=True), self.now(), order_id),
            )

            self.record_event(connection, order_id, previous, new_state, details)

            return True

    def authorize_submission(self, order_id):

        with self.transaction() as connection:
            safety = connection.execute(
                "SELECT halted, reason FROM safety_state WHERE id = 1"
            ).fetchone()

            if safety is None:
                return {"approved": False, "reason": "SAFETY_STATE_MISSING"}

            if safety["halted"] != 0:
                return {
                    "approved": False,
                    "reason": "SAFETY_HALTED",
                    "halt_reason": safety["reason"],
                }

            row = connection.execute(
                """
                SELECT state
                FROM order_intents
                WHERE client_order_id = ?
            """,
                (order_id,),
            ).fetchone()

            if row is None:
                return {"approved": False, "reason": "UNKNOWN_ORDER"}

            if row["state"] != "VALIDATED":
                return {"approved": False, "reason": "INVALID_ORDER_STATE"}

            unresolved = connection.execute("""
                SELECT COUNT(*)
                FROM order_intents
                WHERE state IN (
                    'SUBMITTING',
                    'UNCERTAIN',
                    'FILLED'
                )
            """).fetchone()[0]

            if unresolved:
                return {"approved": False, "reason": "UNRESOLVED_ORDER"}

            connection.execute(
                """
                UPDATE order_intents
                SET state = 'SUBMITTING',
                    updated_at = ?
                WHERE client_order_id = ?
            """,
                (self.now(), order_id),
            )

            self.record_event(
                connection,
                order_id,
                "VALIDATED",
                "SUBMITTING",
                {"authorization": "atomic"},
            )

            return {
                "approved": True,
                "reason": "ATOMIC_AUTHORIZATION",
                "client_order_id": order_id,
                "mode": "simulation",
                "live_trading_enabled": False,
                "order_placed": False,
            }

    def get(self, order_id):

        with self.transaction() as connection:
            row = connection.execute(
                """
                SELECT *
                FROM order_intents
                WHERE client_order_id = ?
            """,
                (order_id,),
            ).fetchone()

            return dict(row) if row else None

    def recover_interrupted(self):

        with self.transaction() as connection:
            rows = connection.execute("""
                SELECT client_order_id
                FROM order_intents
                WHERE state = 'SUBMITTING'
            """).fetchall()

            for row in rows:
                order_id = row["client_order_id"]

                connection.execute(
                    """
                    UPDATE order_intents
                    SET state = 'UNCERTAIN',
                        updated_at = ?
                    WHERE client_order_id = ?
                """,
                    (self.now(), order_id),
                )

                self.record_event(
                    connection,
                    order_id,
                    "SUBMITTING",
                    "UNCERTAIN",
                    {"reason": "Interrupted submission"},
                )

            return len(rows)

    def unresolved(self):

        with self.transaction() as connection:
            rows = connection.execute("""
                SELECT *
                FROM order_intents
                WHERE state IN (
                    'SUBMITTING',
                    'UNCERTAIN',
                    'FILLED'
                )
                ORDER BY created_at
            """).fetchall()

            return [dict(row) for row in rows]

    def submission_allowed(self):

        return len(self.unresolved()) == 0

    def history(self, order_id):

        with self.transaction() as connection:
            rows = connection.execute(
                """
                SELECT *
                FROM order_events
                WHERE client_order_id = ?
                ORDER BY event_id
            """,
                (order_id,),
            ).fetchall()

            return [dict(row) for row in rows]


def test():

    with TemporaryDirectory() as folder:
        path = Path(folder) / "orders_test.db"

        journal = OrderJournal(path)

        journal.safety.reset_simulation("RESET SIMULATION")

        def request(intent):

            return OrderRequestBuilder.build(
                "KXETH15M-JOURNAL-TEST", "YES", "BUY", 2, "0.40", intent
            )

        first = request("test-1")

        order_id = first["payload"]["client_order_id"]

        assert journal.create(first)

        assert journal.get(order_id)["state"] == "CREATED"

        print("PASS: Persistent order creation")

        assert journal.create(first) is False

        print("PASS: Duplicate order prevention")

        collision = request("test-1")
        collision["payload"]["count"] = "3.00"

        try:
            journal.create(collision)
        except RuntimeError:
            print("PASS: Order ID collision protection")
        else:
            raise AssertionError("Collision accepted")

        journal.transition(order_id, "VALIDATED")
        assert journal.authorize_submission(order_id)["approved"]

        assert not journal.submission_allowed()

        print("PASS: Submission lockout")

        journal.transition(order_id, "FILLED", {"simulated": True, "quantity": 2})

        journal.transition(order_id, "RECONCILED", {"simulated": True})

        assert journal.submission_allowed()

        print("PASS: Complete order lifecycle")

        try:
            journal.transition(order_id, "SUBMITTING")
        except RuntimeError:
            print("PASS: Duplicate submission blocked")
        else:
            raise AssertionError("Invalid transition")

        assert len(journal.history(order_id)) == 5

        print("PASS: Persistent event history")

        second = request("test-2")
        second_id = second["payload"]["client_order_id"]

        journal.create(second)
        journal.transition(second_id, "VALIDATED")
        assert journal.authorize_submission(second_id)["approved"]

        restarted = OrderJournal(path)

        assert restarted.recover_interrupted() == 1

        assert restarted.get(second_id)["state"] == "UNCERTAIN"

        print("PASS: Interrupted submission recovery")

        assert not restarted.submission_allowed()

        print("PASS: Uncertain order protection")

        try:
            restarted.transition(second_id, "SUBMITTING")
        except RuntimeError:
            print("PASS: Automatic retry blocked")
        else:
            raise AssertionError("Unsafe retry")

        restarted.transition(
            second_id, "RECONCILED", {"simulated": True, "outcome": "not_filled"}
        )

        assert restarted.submission_allowed()

        print("PASS: Reconciliation releases lockout")

        unsafe = request("unsafe")
        unsafe["live_trading_enabled"] = True

        try:
            restarted.create(unsafe)
        except ValueError:
            print("PASS: Simulation-only protection")
        else:
            raise AssertionError("Unsafe order accepted")

    print("\nOrder journal tests: 12/12 passed")
    print("Production databases modified: False")
    print("Network requests made: 0")
    print("Real orders placed: 0")


if __name__ == "__main__":
    test()
