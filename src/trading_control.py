import json
import sqlite3
from decimal import Decimal

from src.demo_policy import MAX_ALLOCATION, MIN_EDGE
from pathlib import Path
from contextlib import contextmanager
from datetime import datetime, timezone


ROOT = Path(__file__).resolve().parents[1]


class TradingControl:
    def __init__(self, path=None):
        self.path = Path(path or ROOT / "data" / "trading_control.db")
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
                CREATE TABLE IF NOT EXISTS trading_control (
                    id INTEGER PRIMARY KEY CHECK(id = 1),
                    mode TEXT NOT NULL
                        CHECK(mode IN ('paper', 'live')),
                    enabled INTEGER NOT NULL DEFAULT 0,
                    emergency_stop INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL
                )
            """)

            connection.execute("""
                CREATE TABLE IF NOT EXISTS control_history (
                    event_id INTEGER PRIMARY KEY,
                    action TEXT NOT NULL,
                    timestamp TEXT NOT NULL
                )
            """)

            connection.execute("""
                CREATE TABLE IF NOT EXISTS application_mode (
                    id INTEGER PRIMARY KEY CHECK(id = 1),
                    mode TEXT NOT NULL CHECK(mode IN ('paper', 'demo'))
                )
            """)
            connection.execute("INSERT OR IGNORE INTO application_mode VALUES (1, 'paper')")
            connection.execute("""
                CREATE TABLE IF NOT EXISTS paper_overrides (
                    id INTEGER PRIMARY KEY CHECK(id = 1),
                    settings TEXT NOT NULL
                )
            """)
            connection.execute("INSERT OR IGNORE INTO paper_overrides VALUES (1, '{}')")
            connection.execute("""
                CREATE TABLE IF NOT EXISTS demo_risk_settings (
                    id INTEGER PRIMARY KEY CHECK(id = 1),
                    allocation TEXT NOT NULL,
                    minimum_edge TEXT NOT NULL
                )
            """)
            connection.execute(
                "INSERT OR IGNORE INTO demo_risk_settings VALUES (1, ?, ?)",
                (str(MAX_ALLOCATION), str(MIN_EDGE)),
            )

            connection.execute(
                """
                INSERT OR IGNORE INTO trading_control
                VALUES (1, 'paper', 0, 0, ?)
            """,
                (self.now(),),
            )

    def status(self):
        with self.transaction() as connection:
            row = connection.execute("""
                SELECT * FROM trading_control
                WHERE id = 1
            """).fetchone()

            if row is None:
                raise RuntimeError("Trading control unavailable.")

            last_action = connection.execute(
                "SELECT action FROM control_history ORDER BY event_id DESC LIMIT 1"
            ).fetchone()

            return {
                "last_action": last_action["action"] if last_action else None,
                "mode": row["mode"],
                "selected_mode": connection.execute(
                    "SELECT mode FROM application_mode WHERE id = 1"
                ).fetchone()["mode"],
                "paper_overrides": json.loads(connection.execute(
                    "SELECT settings FROM paper_overrides WHERE id = 1"
                ).fetchone()["settings"]),
                "demo_risk": dict(connection.execute(
                    "SELECT allocation, minimum_edge FROM demo_risk_settings WHERE id = 1"
                ).fetchone()),
                "enabled": bool(row["enabled"]),
                "emergency_stop": bool(row["emergency_stop"]),
                "updated_at": row["updated_at"],
                "live_execution_ready": False,
                "live_trading_enabled": False,
            }

    def update(self, action, confirmation=""):

        with self.transaction() as connection:
            row = connection.execute("""
                SELECT * FROM trading_control
                WHERE id = 1
            """).fetchone()

            mode = row["mode"]
            enabled = row["enabled"]
            emergency = row["emergency_stop"]

            if action in ("SELECT_PAPER", "SELECT_DEMO"):
                mode_choice = "paper" if action == "SELECT_PAPER" else "demo"
                connection.execute("UPDATE application_mode SET mode = ? WHERE id = 1", (mode_choice,))
                enabled = 0

            elif action in ("START", "DEMO_START", "PAPER_START"):
                selected_mode = connection.execute(
                    "SELECT mode FROM application_mode WHERE id = 1"
                ).fetchone()["mode"]
                if action == "DEMO_START" and selected_mode != "demo":
                    raise RuntimeError("SELECT_DEMO_MODE_FIRST")
                if action == "PAPER_START" and selected_mode != "paper":
                    raise RuntimeError("SELECT_PAPER_MODE_FIRST")
                if emergency:
                    raise RuntimeError("Emergency stop is active.")

                if mode != "paper":
                    raise RuntimeError("Live execution is not ready.")

                enabled = 1

            elif action == "PAUSE":
                enabled = 0

            elif action == "EMERGENCY_STOP":
                enabled = 0
                emergency = 1

            elif action == "RESET_EMERGENCY":
                if confirmation != "RESET EMERGENCY":
                    raise PermissionError("Explicit confirmation required.")

                emergency = 0
                enabled = 0

            elif action == "PAPER_MODE":
                mode = "paper"
                enabled = 0

            elif action == "LIVE_MODE":
                raise RuntimeError("Live execution has not been validated.")

            else:
                raise ValueError("Unknown control action.")

            timestamp = self.now()

            connection.execute(
                """
                UPDATE trading_control
                SET mode = ?,
                    enabled = ?,
                    emergency_stop = ?,
                    updated_at = ?
                WHERE id = 1
            """,
                (mode, enabled, emergency, timestamp),
            )

            connection.execute(
                """
                INSERT INTO control_history (
                    action, timestamp
                )
                VALUES (?, ?)
            """,
                (action, timestamp),
            )

        return self.status()

    def configure_paper(self, values, *, expected_updated_at):
        from src.paper_trader import PAPER_EDITABLE, paper_settings

        if not values or not values.keys() <= PAPER_EDITABLE:
            raise ValueError("Unsupported Paper setting")
        valid = paper_settings({"paper_trading": values})
        with self.transaction() as db:
            self.require_paper(db, expected_updated_at)
            previous = json.loads(db.execute("SELECT settings FROM paper_overrides").fetchone()[0])
            previous.update({key: str(valid[key]) for key in values})
            db.execute("UPDATE paper_overrides SET settings=?", (json.dumps(previous),))
            now = self.now()
            db.execute("UPDATE trading_control SET enabled=0, updated_at=? WHERE id=1", (now,))
            db.execute("INSERT INTO control_history(action, timestamp) VALUES ('PAPER_SETTINGS', ?)", (now,))

    @staticmethod
    def require_paper(db, revision, *, paused=False):
        mode = db.execute("SELECT mode FROM application_mode WHERE id=1").fetchone()[0]
        state = db.execute("SELECT enabled, updated_at FROM trading_control WHERE id=1").fetchone()
        if mode != "paper" or state["updated_at"] != revision:
            raise RuntimeError("Paper controls changed. Refresh and try again.")
        if paused and state["enabled"]:
            raise RuntimeError("Pause Paper before updating the balance.")

    def configure_demo_risk(self, allocation, minimum_edge):
        allocation, minimum_edge = Decimal(str(allocation)), Decimal(str(minimum_edge))
        if (
            not allocation.is_finite() or not minimum_edge.is_finite()
            or not 0 < allocation <= MAX_ALLOCATION or not MIN_EDGE <= minimum_edge <= 1
        ):
            raise ValueError("DEMO_RISK_SETTINGS_OUT_OF_RANGE")
        now = self.now()
        with self.transaction() as connection:
            connection.execute(
                "UPDATE demo_risk_settings SET allocation = ?, minimum_edge = ? WHERE id = 1",
                (str(allocation), str(minimum_edge)),
            )
            connection.execute("UPDATE trading_control SET enabled = 0, updated_at = ? WHERE id = 1", (now,))
            connection.execute("INSERT INTO control_history (action, timestamp) VALUES (?, ?)", ("DEMO_RISK", now))

    def authorize_entry(self):

        try:
            state = self.status()

            if state["emergency_stop"]:
                return False, "EMERGENCY_STOP"

            if not state["enabled"]:
                return False, "TRADING_PAUSED"

            if state["mode"] != "paper":
                return False, "LIVE_EXECUTION_DISABLED"

            return True, "PAPER_TRADING_AUTHORIZED"

        except Exception:
            return False, "CONTROL_UNAVAILABLE"

    @contextmanager
    def entry_guard(self, *, protective_exit=False, selected_mode=None, expected_updated_at=None):
        with self.transaction() as connection:
            row = connection.execute(
                "SELECT * FROM trading_control WHERE id = 1"
            ).fetchone()

            if row is None:
                raise RuntimeError("CONTROL_UNAVAILABLE")

            if row["emergency_stop"]:
                raise RuntimeError("EMERGENCY_STOP")

            if not protective_exit and not row["enabled"]:
                raise RuntimeError("TRADING_PAUSED")

            if expected_updated_at and row["updated_at"] != expected_updated_at:
                raise RuntimeError("TRADING_CONTROL_CHANGED")
            if selected_mode and not protective_exit:
                mode = connection.execute(
                    "SELECT mode FROM application_mode WHERE id = 1"
                ).fetchone()["mode"]
                last_action = connection.execute(
                    "SELECT action FROM control_history ORDER BY event_id DESC LIMIT 1"
                ).fetchone()
                if mode != selected_mode or not last_action or last_action["action"] != selected_mode.upper() + "_START":
                    raise RuntimeError("SELECTED_MODE_NOT_AUTHORIZED")

            if row["mode"] != "paper":
                raise RuntimeError("LIVE_EXECUTION_DISABLED")

            yield

    def history(self):

        with self.transaction() as connection:
            rows = connection.execute("""
                SELECT * FROM control_history
                ORDER BY event_id DESC
                LIMIT 100
            """).fetchall()

            return [dict(row) for row in rows]


def test():

    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as folder:
        path = Path(folder) / "control_test.db"
        control = TradingControl(path)

        assert not control.status()["enabled"]
        print("PASS: Default paused state")

        assert not control.authorize_entry()[0]
        print("PASS: Unauthorized entry blocked")

        control.update("START")
        assert control.authorize_entry()[0]
        print("PASS: Paper trading enabled")

        control.update("PAUSE")
        assert not control.authorize_entry()[0]
        print("PASS: Trading paused")

        control.update("START")
        control.update("EMERGENCY_STOP")

        assert not control.authorize_entry()[0]
        print("PASS: Emergency stop")

        restarted = TradingControl(path)

        assert restarted.status()["emergency_stop"]
        print("PASS: Emergency stop survives restart")

        try:
            restarted.update("START")
        except RuntimeError:
            print("PASS: Emergency bypass blocked")
        else:
            raise AssertionError("Unsafe restart")

        try:
            restarted.update("RESET_EMERGENCY")
        except PermissionError:
            print("PASS: Explicit reset required")
        else:
            raise AssertionError("Unauthorized reset")

        restarted.update("RESET_EMERGENCY", "RESET EMERGENCY")

        assert not restarted.status()["enabled"]
        print("PASS: Reset does not automatically start trading")

        try:
            restarted.update("LIVE_MODE")
        except RuntimeError:
            print("PASS: Unvalidated live execution blocked")
        else:
            raise AssertionError("Unsafe live activation")

        assert len(restarted.history()) >= 5
        print("PASS: Persistent control history")

    print("\nTrading control tests: 11/11 passed")
    print("Production databases modified: False")
    print("Real orders placed: 0")


if __name__ == "__main__":
    test()
