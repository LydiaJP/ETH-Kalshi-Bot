import argparse
import sqlite3
from pathlib import Path
from datetime import datetime, timezone
from contextlib import contextmanager
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]


class SafetyGuard:
    def __init__(self, path=None):

        self.path = Path(path or ROOT / "data" / "order_journal.db")

        self.path.parent.mkdir(parents=True, exist_ok=True)

        self.initialize()

    @staticmethod
    def now():

        return datetime.now(timezone.utc).isoformat()

    @contextmanager
    def transaction(self):

        connection = sqlite3.connect(self.path, timeout=15)

        connection.row_factory = sqlite3.Row

        try:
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
                CREATE TABLE IF NOT EXISTS safety_state (
                    id INTEGER PRIMARY KEY CHECK(id = 1),
                    halted INTEGER NOT NULL,
                    reason TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
            """)

            connection.execute("""
                CREATE TABLE IF NOT EXISTS safety_events (
                    event_id INTEGER PRIMARY KEY,
                    action TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
            """)

            connection.execute(
                """
                INSERT OR IGNORE INTO safety_state
                VALUES (1, 1, ?, ?)
            """,
                ("INITIAL_SAFETY_LOCK", self.now()),
            )

    def status(self):

        with self.transaction() as connection:
            row = connection.execute("""
                SELECT *
                FROM safety_state
                WHERE id = 1
            """).fetchone()

            return {
                "halted": bool(row["halted"]),
                "reason": row["reason"],
                "updated_at": row["updated_at"],
                "mode": "simulation",
                "live_trading_enabled": False,
            }

    def halt(self, reason):

        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("Halt reason required.")

        with self.transaction() as connection:
            connection.execute(
                """
                UPDATE safety_state
                SET halted = 1,
                    reason = ?,
                    updated_at = ?
                WHERE id = 1
            """,
                (reason, self.now()),
            )

            connection.execute(
                """
                INSERT INTO safety_events (
                    action, reason, created_at
                )
                VALUES ('HALT', ?, ?)
            """,
                (reason, self.now()),
            )

        return self.status()

    def reset_simulation(self, confirmation):

        if confirmation != "RESET SIMULATION":
            raise PermissionError("Explicit confirmation required.")

        with self.transaction() as connection:
            connection.execute(
                """
                UPDATE safety_state
                SET halted = 0,
                    reason = 'MANUAL_SIMULATION_RESET',
                    updated_at = ?
                WHERE id = 1
            """,
                (self.now(),),
            )

            connection.execute(
                """
                INSERT INTO safety_events (
                    action, reason, created_at
                )
                VALUES (
                    'RESET',
                    'MANUAL_SIMULATION_RESET',
                    ?
                )
            """,
                (self.now(),),
            )

        return self.status()

    def authorize(self, mode="simulation"):

        if mode != "simulation":
            return {"approved": False, "reason": "LIVE_TRADING_DISABLED"}

        try:
            state = self.status()

        except Exception:
            return {"approved": False, "reason": "SAFETY_STATE_UNAVAILABLE"}

        if state["halted"]:
            return {"approved": False, "reason": state["reason"]}

        return {
            "approved": True,
            "reason": "SIMULATION_AUTHORIZED",
            "live_trading_enabled": False,
        }

    def history(self):

        with self.transaction() as connection:
            rows = connection.execute("""
                SELECT *
                FROM safety_events
                ORDER BY event_id DESC
            """).fetchall()

            return [dict(row) for row in rows]


def test():

    with TemporaryDirectory() as folder:
        path = Path(folder) / "safety_test.db"

        guard = SafetyGuard(path)

        assert guard.status()["halted"]

        print("PASS: Default safety lock")

        assert not guard.authorize()["approved"]

        print("PASS: Halted execution blocked")

        try:
            guard.reset_simulation("yes")

        except PermissionError:
            print("PASS: Explicit reset required")

        else:
            raise AssertionError("Unauthorized reset accepted")

        guard.reset_simulation("RESET SIMULATION")

        assert guard.authorize()["approved"]

        print("PASS: Manual simulation authorization")

        assert not guard.authorize("live")["approved"]

        print("PASS: Real-money execution blocked")

        guard.halt("STALE_MARKET_DATA")

        assert not guard.authorize()["approved"]

        print("PASS: Emergency halt")

        restarted = SafetyGuard(path)

        assert restarted.status()["halted"]

        print("PASS: Halt survives restart")

        assert restarted.status()["reason"] == "STALE_MARKET_DATA"

        print("PASS: Halt reason preserved")

        assert len(restarted.history()) == 2

        print("PASS: Persistent safety history")

        restarted.reset_simulation("RESET SIMULATION")

        assert restarted.authorize()["approved"]

        print("PASS: Controlled recovery")

        restarted.path = Path(folder) / "missing" / "unavailable.db"

        assert not restarted.authorize()["approved"]

        print("PASS: Database failure blocks execution")

    print("\nSafety guard tests: 11/11 passed")
    print("Production databases modified: False")
    print("Real orders placed: 0")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--test", action="store_true")

    parser.add_argument("--status", action="store_true")

    parser.add_argument("--halt", type=str)

    parser.add_argument("--reset-simulation", type=str)

    args = parser.parse_args()

    if args.test:
        test()
        return

    guard = SafetyGuard()

    if args.halt:
        print(guard.halt(args.halt))

    elif args.reset_simulation:
        print(guard.reset_simulation(args.reset_simulation))

    else:
        print(guard.status())


if __name__ == "__main__":
    main()
