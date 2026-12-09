import sqlite3
from pathlib import Path
from contextlib import contextmanager
from datetime import datetime, timezone
import json


class LiveOrderJournal:
    ROOT = Path(__file__).resolve().parents[1]

    ACTIVE_STATES = (
        "RESERVED",
        "SUBMITTING",
        "UNCERTAIN",
        "FILLED",
        "PARTIALLY_FILLED",
        "UNFILLED",
    )

    def __init__(self, path=None):
        self.path = Path(path or self.ROOT / "data/live_orders.db")

        if not self.path.is_file():
            raise FileNotFoundError("Live order database not initialized")

    @staticmethod
    def now():
        return datetime.now(timezone.utc).isoformat()

    @contextmanager
    def transaction(self):
        connection = sqlite3.connect(self.path, timeout=15)

        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys=ON")

        try:
            connection.execute("BEGIN IMMEDIATE")
            yield connection
            connection.commit()

        except Exception:
            connection.rollback()
            raise

        finally:
            connection.close()

    def status(self):
        with self.transaction() as connection:
            safety = connection.execute(
                "SELECT * FROM live_safety WHERE id=1"
            ).fetchone()

            if safety is None:
                raise RuntimeError("SAFETY_STATE_MISSING")

            orders = connection.execute("""
                SELECT state, COUNT(*) AS count
                FROM live_orders
                GROUP BY state
            """).fetchall()

            counts = {row["state"]: row["count"] for row in orders}

            unresolved = sum(counts.get(state, 0) for state in self.ACTIVE_STATES)

            return {
                "halted": bool(safety["halted"]),
                "halt_reason": safety["reason"],
                "order_counts": counts,
                "unresolved_orders": unresolved,
                "live_submission_authorized": False,
                "order_placed": False,
            }

    def halt(self, reason):
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("Halt reason required")

        with self.transaction() as connection:
            connection.execute(
                """
                UPDATE live_safety
                SET halted=1, reason=?
                WHERE id=1
            """,
                (reason,),
            )

        return self.status()

    def recover_interrupted(self):
        with self.transaction() as connection:
            rows = connection.execute("""
                SELECT client_order_id
                FROM live_orders
                WHERE state='SUBMITTING'
            """).fetchall()

            timestamp = self.now()

            for row in rows:
                order_id = row["client_order_id"]

                connection.execute(
                    """
                    UPDATE live_orders
                    SET state='UNCERTAIN',
                        updated_at=?
                    WHERE client_order_id=?
                """,
                    (timestamp, order_id),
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
                    VALUES (?, 'SUBMITTING',
                            'UNCERTAIN', ?, ?)
                """,
                    (
                        order_id,
                        json.dumps({"reason": "INTERRUPTED_SUBMISSION"}),
                        timestamp,
                    ),
                )

            if rows:
                connection.execute("""
                    UPDATE live_safety
                    SET halted=1,
                        reason='UNRESOLVED_SUBMISSION'
                    WHERE id=1
                """)

            return len(rows)

    def unresolved(self):
        with self.transaction() as connection:
            rows = connection.execute("""
                SELECT *
                FROM live_orders
                WHERE state IN (
                    'RESERVED',
                    'SUBMITTING',
                    'UNCERTAIN',
                    'FILLED',
                    'PARTIALLY_FILLED',
                    'UNFILLED'
                )
                ORDER BY created_at
            """).fetchall()

            return [dict(row) for row in rows]


def main():
    journal = LiveOrderJournal()

    print(json.dumps(journal.status(), indent=4))

    print("\nPASS: Live journal accessible")
    print("PASS: Persistent safety state accessible")
    print("PASS: Unresolved order monitoring available")
    print("Real orders placed: 0")


if __name__ == "__main__":
    main()
