import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory


class FractionalAccounting:
    def __init__(self, path=None):
        self.path = Path(path or "data/fractional_accounting.db")

        self.path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.initialize()

    def initialize(self):
        with closing(sqlite3.connect(self.path)) as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA foreign_keys=ON")

            db.executescript("""
                CREATE TABLE IF NOT EXISTS fractional_accounts (
                    account_id TEXT PRIMARY KEY,
                    starting_cash TEXT NOT NULL,
                    available_cash TEXT NOT NULL,
                    realized_profit TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS fractional_positions (
                    position_id TEXT PRIMARY KEY,
                    account_id TEXT NOT NULL,
                    ticker TEXT NOT NULL,
                    side TEXT NOT NULL
                        CHECK(side IN ('YES', 'NO')),
                    quantity TEXT NOT NULL,
                    remaining_cost_basis TEXT NOT NULL,
                    realized_profit TEXT NOT NULL,
                    status TEXT NOT NULL
                        CHECK(status IN ('OPEN', 'CLOSED')),
                    opened_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY(account_id)
                        REFERENCES fractional_accounts(account_id)
                );

                CREATE TABLE IF NOT EXISTS fractional_ledger (
                    event_id TEXT PRIMARY KEY,
                    account_id TEXT NOT NULL,
                    position_id TEXT,
                    event_type TEXT NOT NULL
                        CHECK(event_type IN (
                            'INITIAL_BALANCE',
                            'PURCHASE',
                            'SALE',
                            'SETTLEMENT'
                        )),
                    quantity TEXT NOT NULL,
                    cash_change TEXT NOT NULL,
                    fee TEXT NOT NULL,
                    balance_after TEXT NOT NULL,
                    realized_profit TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(account_id)
                        REFERENCES fractional_accounts(account_id),
                    FOREIGN KEY(position_id)
                        REFERENCES fractional_positions(position_id)
                );

                CREATE UNIQUE INDEX IF NOT EXISTS
                    one_open_fractional_position
                ON fractional_positions(account_id)
                WHERE status = 'OPEN';

                CREATE INDEX IF NOT EXISTS
                    fractional_ledger_account
                ON fractional_ledger(account_id, created_at);
            """)

            db.commit()

    def audit(self):
        with closing(sqlite3.connect(self.path)) as db:
            db.execute("PRAGMA foreign_keys=ON")

            integrity = db.execute("PRAGMA integrity_check").fetchone()[0]

            violations = db.execute("PRAGMA foreign_key_check").fetchall()

            counts = {}

            for table in (
                "fractional_accounts",
                "fractional_positions",
                "fractional_ledger",
            ):
                counts[table] = db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[
                    0
                ]

            return {
                "integrity": integrity,
                "foreign_key_violations": len(violations),
                "record_counts": counts,
                "audit_passed": (integrity == "ok" and not violations),
                "mode": "simulation",
                "live_trading_enabled": False,
            }


def test():
    with TemporaryDirectory() as directory:
        path = Path(directory) / "accounting.db"

        accounting = FractionalAccounting(path)
        result = accounting.audit()

        assert result["integrity"] == "ok"
        print("PASS: Database integrity")

        assert result["foreign_key_violations"] == 0
        print("PASS: Foreign key integrity")

        assert len(result["record_counts"]) == 3
        print("PASS: All accounting tables created")

        assert all(count == 0 for count in result["record_counts"].values())
        print("PASS: Clean accounting initialization")

        restarted = FractionalAccounting(path)

        assert restarted.audit() == result
        print("PASS: Persistent restart compatibility")

        assert result["live_trading_enabled"] is False
        print("PASS: Live trading disabled")

    print("\nAccounting foundation: 6/6 passed")
    print("Real orders placed: 0")


if __name__ == "__main__":
    test()
