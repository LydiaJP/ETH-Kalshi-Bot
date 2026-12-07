import argparse
import json
import math
import sqlite3
import tempfile

from contextlib import contextmanager
from pathlib import Path
from decimal import Decimal, ROUND_HALF_UP

import pandas as pd
import yaml

from src.risk_engine import RiskEngine


class TradingDatabase:

    SCHEMA_VERSION = 1
    MONEY_SCALE = 100_000_000

    def __init__(self, database_path=None):

        with open(
            "config.yaml",
            "r",
            encoding="utf-8"
        ) as file:
            self.config = yaml.safe_load(file)

        self.risk = RiskEngine()

        self.path = Path(
            database_path
            or self.config["database"]["path"]
        )

        self.path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        self.initialize()

    # =========================================
    # UTILITIES
    # =========================================

    @staticmethod
    def utc_now():
        return pd.Timestamp.now(tz="UTC")

    @classmethod
    def timestamp(cls):
        return cls.utc_now().isoformat()

    @classmethod
    def to_units(cls, value):

        value = Decimal(str(value))

        if not value.is_finite():
            raise ValueError("Invalid monetary value.")

        return int(
            (value * cls.MONEY_SCALE)
            .to_integral_value(
                rounding=ROUND_HALF_UP
            )
        )

    @classmethod
    def to_dollars(cls, units):
        return units / cls.MONEY_SCALE

    @staticmethod
    def encode(payload):
        return json.dumps(
            payload,
            default=str,
            allow_nan=False
        )

    def connect(self):

        connection = sqlite3.connect(
            self.path,
            timeout=30,
            isolation_level=None
        )

        connection.row_factory = sqlite3.Row

        connection.execute(
            "PRAGMA foreign_keys = ON"
        )

        connection.execute(
            "PRAGMA busy_timeout = 30000"
        )

        connection.execute(
            "PRAGMA synchronous = FULL"
        )

        return connection

    @contextmanager
    def transaction(self):

        connection = self.connect()

        try:

            connection.execute(
                "BEGIN IMMEDIATE"
            )

            yield connection

            connection.commit()

        except Exception:

            connection.rollback()
            raise

        finally:

            connection.close()

    @contextmanager
    def reader(self):

        connection = self.connect()

        try:
            yield connection

        finally:
            connection.close()

    # =========================================
    # DATABASE INITIALIZATION
    # =========================================

    def initialize(self):

        with self.reader() as connection:

            connection.execute(
                "PRAGMA journal_mode = WAL"
            )

            version = connection.execute(
                "PRAGMA user_version"
            ).fetchone()[0]

            if version not in (
                0, self.SCHEMA_VERSION
            ):

                raise RuntimeError(
                    "Unsupported database version."
                )

            connection.executescript("""
                CREATE TABLE IF NOT EXISTS accounts (
                    account_id TEXT PRIMARY KEY,
                    strategy_name TEXT NOT NULL,
                    sizing TEXT NOT NULL,
                    starting_units INTEGER NOT NULL,
                    cash_units INTEGER NOT NULL
                        CHECK(cash_units >= 0),
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS signals (
                    signal_id TEXT PRIMARY KEY,
                    ticker TEXT NOT NULL UNIQUE,
                    side TEXT NOT NULL
                        CHECK(side IN ('YES', 'NO')),
                    probability REAL NOT NULL
                        CHECK(probability BETWEEN 0 AND 1),
                    signal_time TEXT NOT NULL,
                    execution_time TEXT NOT NULL,
                    contract_end TEXT NOT NULL,
                    status TEXT NOT NULL
                        CHECK(status IN (
                            'PENDING',
                            'PROCESSED',
                            'EXPIRED'
                        )),
                    payload TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS trades (
                    trade_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    account_id TEXT NOT NULL,
                    signal_id TEXT NOT NULL,
                    ticker TEXT NOT NULL,
                    side TEXT NOT NULL
                        CHECK(side IN ('YES', 'NO')),
                    quantity INTEGER NOT NULL
                        CHECK(quantity > 0),
                    probability REAL NOT NULL,
                    entry_price REAL NOT NULL,
                    fee_units INTEGER NOT NULL,
                    cost_units INTEGER NOT NULL,
                    expected_edge REAL NOT NULL,
                    opened_at TEXT NOT NULL,
                    contract_end TEXT NOT NULL,
                    status TEXT NOT NULL
                        CHECK(status IN ('OPEN', 'SETTLED')),
                    outcome TEXT,
                    payout_units INTEGER,
                    profit_units INTEGER,
                    settled_at TEXT,
                    payload TEXT NOT NULL,

                    FOREIGN KEY(account_id)
                        REFERENCES accounts(account_id),

                    FOREIGN KEY(signal_id)
                        REFERENCES signals(signal_id),

                    UNIQUE(account_id, ticker)
                );

                CREATE UNIQUE INDEX IF NOT EXISTS
                    one_open_trade_per_account
                ON trades(account_id)
                WHERE status = 'OPEN';

                CREATE TABLE IF NOT EXISTS ledger (
                    ledger_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    account_id TEXT NOT NULL,
                    trade_id INTEGER,
                    event_type TEXT NOT NULL,
                    amount_units INTEGER NOT NULL,
                    balance_after_units INTEGER NOT NULL,
                    created_at TEXT NOT NULL,

                    FOREIGN KEY(account_id)
                        REFERENCES accounts(account_id),

                    FOREIGN KEY(trade_id)
                        REFERENCES trades(trade_id)
                );

                CREATE TABLE IF NOT EXISTS execution_attempts (
                    signal_id TEXT NOT NULL,
                    account_id TEXT NOT NULL,
                    approved INTEGER NOT NULL,
                    reason TEXT NOT NULL,
                    attempted_at TEXT NOT NULL,
                    payload TEXT NOT NULL,

                    PRIMARY KEY(signal_id, account_id),

                    FOREIGN KEY(signal_id)
                        REFERENCES signals(signal_id),

                    FOREIGN KEY(account_id)
                        REFERENCES accounts(account_id)
                );

                CREATE TABLE IF NOT EXISTS events (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    level TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    message TEXT NOT NULL,
                    payload TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS
                    trades_settlement_index
                ON trades(account_id, settled_at);

                CREATE INDEX IF NOT EXISTS
                    signals_status_index
                ON signals(status, execution_time);
            """)

            connection.execute(
                f"PRAGMA user_version = "
                f"{self.SCHEMA_VERSION}"
            )

        self.initialize_accounts()

    def initialize_accounts(self):

        starting = self.to_units(
            self.risk.starting_balance
        )

        now = self.timestamp()

        with self.transaction() as connection:

            for account_id, strategy in (
                self.risk.STRATEGIES.items()
            ):

                cursor = connection.execute("""
                    INSERT OR IGNORE INTO accounts (
                        account_id,
                        strategy_name,
                        sizing,
                        starting_units,
                        cash_units,
                        created_at,
                        updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                """, (
                    account_id,
                    strategy["name"],
                    strategy["sizing"],
                    starting,
                    starting,
                    now,
                    now
                ))

                if cursor.rowcount == 1:

                    self.add_ledger(
                        connection,
                        account_id,
                        None,
                        "INITIAL_BALANCE",
                        starting,
                        starting,
                        now
                    )

                existing = connection.execute("""
                    SELECT starting_units, sizing
                    FROM accounts
                    WHERE account_id = ?
                """, (account_id,)).fetchone()

                if (
                    existing["starting_units"] != starting
                    or existing["sizing"] != strategy["sizing"]
                ):

                    raise RuntimeError(
                        "Existing account configuration "
                        "does not match current settings."
                    )

    # =========================================
    # ACCOUNT STATE
    # =========================================

    def account_state(
        self,
        connection,
        account_id,
        now
    ):

        account = connection.execute("""
            SELECT *
            FROM accounts
            WHERE account_id = ?
        """, (account_id,)).fetchone()

        if account is None:
            raise ValueError("Unknown account.")

        positions = connection.execute("""
            SELECT
                COUNT(*) AS count,
                COALESCE(SUM(cost_units), 0) AS reserved
            FROM trades
            WHERE account_id = ?
              AND status = 'OPEN'
        """, (account_id,)).fetchone()

        day_start = now.floor("D")
        day_end = day_start + pd.Timedelta(days=1)

        daily = connection.execute("""
            SELECT COALESCE(
                SUM(profit_units), 0
            ) AS pnl
            FROM trades
            WHERE account_id = ?
              AND status = 'SETTLED'
              AND settled_at >= ?
              AND settled_at < ?
        """, (
            account_id,
            day_start.isoformat(),
            day_end.isoformat()
        )).fetchone()

        cash = self.to_dollars(
            account["cash_units"]
        )

        reserved = self.to_dollars(
            positions["reserved"]
        )

        return {
            "account_id": account_id,
            "strategy": account["strategy_name"],
            "sizing": account["sizing"],
            "balance": cash,
            "available_cash": cash,
            "reserved_capital": reserved,
            "equity_at_cost": cash + reserved,
            "starting_balance": self.to_dollars(
                account["starting_units"]
            ),
            "daily_pnl": self.to_dollars(
                daily["pnl"]
            ),
            "pnl_date": now.date().isoformat(),
            "open_positions": positions["count"],
            "mode": "paper",
            "live_trading_enabled": False
        }

    def get_account(self, account_id, now=None):

        now = (
            self.utc_now()
            if now is None
            else self.risk.parse_time(now)
        )

        with self.reader() as connection:

            return self.account_state(
                connection,
                account_id,
                now
            )

    def get_accounts(self):

        return [
            self.get_account(account_id)
            for account_id in self.risk.STRATEGIES
        ]

    # =========================================
    # LEDGER AND EVENTS
    # =========================================

    def add_ledger(
        self,
        connection,
        account_id,
        trade_id,
        event_type,
        amount,
        balance_after,
        timestamp
    ):

        connection.execute("""
            INSERT INTO ledger (
                account_id,
                trade_id,
                event_type,
                amount_units,
                balance_after_units,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            account_id,
            trade_id,
            event_type,
            amount,
            balance_after,
            timestamp
        ))

    def log_event(
        self,
        event_type,
        message,
        payload=None,
        level="INFO"
    ):

        with self.transaction() as connection:

            connection.execute("""
                INSERT INTO events (
                    level,
                    event_type,
                    message,
                    payload,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?)
            """, (
                level,
                event_type,
                message,
                self.encode(payload),
                self.timestamp()
            ))

    # =========================================
    # SIGNAL STORAGE
    # =========================================

    def save_signal(self, signal, now=None):

        now = (
            self.utc_now()
            if now is None
            else self.risk.parse_time(now)
        )

        if (
            signal.get("approved") is not True
            or signal.get("action") != "QUEUE_SIGNAL"
            or signal.get("mode") != "paper"
            or signal.get("live_trading_enabled")
                is not False
            or signal.get("model") != self.risk.MODEL
        ):

            raise ValueError("Invalid paper signal.")

        signal_time = self.risk.parse_time(
            signal["signal_time"]
        )

        execution_time = self.risk.parse_time(
            signal["execution_time"]
        )

        end = self.risk.parse_time(
            signal["contract_end"]
        )

        if not (
            signal_time <= now < execution_time < end
        ):

            raise ValueError("Invalid signal timing.")

        if execution_time != (
            signal_time + pd.Timedelta(minutes=1)
        ):

            raise ValueError("Invalid execution delay.")

        if signal["side"] not in ("YES", "NO"):
            raise ValueError("Invalid signal side.")

        if not self.risk.valid_probability(
            signal["signal_probability"]
        ):

            raise ValueError("Invalid probability.")

        with self.transaction() as connection:

            cursor = connection.execute("""
                INSERT INTO signals (
                    signal_id,
                    ticker,
                    side,
                    probability,
                    signal_time,
                    execution_time,
                    contract_end,
                    status,
                    payload,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?,
                        'PENDING', ?, ?)
                ON CONFLICT(ticker) DO NOTHING
            """, (
                signal["signal_id"],
                signal["ticker"],
                signal["side"],
                signal["signal_probability"],
                signal_time.isoformat(),
                execution_time.isoformat(),
                end.isoformat(),
                self.encode(signal),
                now.isoformat()
            ))

            return cursor.rowcount == 1

    def get_pending_signals(self):

        with self.reader() as connection:

            rows = connection.execute("""
                SELECT payload
                FROM signals
                WHERE status = 'PENDING'
                ORDER BY execution_time
            """).fetchall()

            return [
                json.loads(row["payload"])
                for row in rows
            ]

    def expire_signals(self, now=None):

        now = (
            self.utc_now()
            if now is None
            else self.risk.parse_time(now)
        )

        cutoff = now - pd.Timedelta(
            seconds=self.risk.MAX_EXECUTION_AGE
        )

        with self.transaction() as connection:

            cursor = connection.execute("""
                UPDATE signals
                SET status = 'EXPIRED'
                WHERE status = 'PENDING'
                  AND (
                      execution_time < ?
                      OR contract_end <= ?
                  )
            """, (
                cutoff.isoformat(),
                now.isoformat()
            ))

            return cursor.rowcount

    # =========================================
    # ATOMIC PAPER TRADE CREATION
    # =========================================

    def execute_signal(
        self,
        signal_id,
        quote,
        account_id,
        now=None
    ):

        now = (
            self.utc_now()
            if now is None
            else self.risk.parse_time(now)
        )

        with self.transaction() as connection:

            row = connection.execute("""
                SELECT *
                FROM signals
                WHERE signal_id = ?
            """, (signal_id,)).fetchone()

            if row is None:
                return self.risk.reject(
                    "SIGNAL_NOT_FOUND"
                )

            attempted = connection.execute("""
                SELECT 1
                FROM execution_attempts
                WHERE signal_id = ?
                  AND account_id = ?
            """, (
                signal_id,
                account_id
            )).fetchone()

            if attempted:
                return self.risk.reject(
                    "DUPLICATE_EXECUTION_ATTEMPT"
                )

            if row["status"] != "PENDING":
                return self.risk.reject(
                    "SIGNAL_NOT_PENDING"
                )

            signal = json.loads(row["payload"])

            account = self.account_state(
                connection,
                account_id,
                now
            )

            result = self.risk.evaluate_execution(
                signal,
                quote,
                account,
                account_id,
                now
            )

            # Waiting is not a final execution attempt.

            if result["reason"] == (
                "WAITING_FOR_EXECUTION_TIME"
            ):

                return result

            if result["approved"]:

                result = self.insert_trade(
                    connection,
                    result,
                    account,
                    now
                )

            connection.execute("""
                INSERT INTO execution_attempts (
                    signal_id,
                    account_id,
                    approved,
                    reason,
                    attempted_at,
                    payload
                )
                VALUES (?, ?, ?, ?, ?, ?)
            """, (
                signal_id,
                account_id,
                int(result["approved"]),
                result["reason"],
                now.isoformat(),
                self.encode(result)
            ))

            attempts = connection.execute("""
                SELECT COUNT(*)
                FROM execution_attempts
                WHERE signal_id = ?
            """, (signal_id,)).fetchone()[0]

            if attempts == len(
                self.risk.STRATEGIES
            ):

                connection.execute("""
                    UPDATE signals
                    SET status = 'PROCESSED'
                    WHERE signal_id = ?
                """, (signal_id,))

            return result

    def insert_trade(
        self,
        connection,
        candidate,
        account,
        now
    ):

        if (
            candidate.get("mode") != "paper"
            or candidate.get("live_trading_enabled")
                is not False
            or candidate.get("order_placed")
                is not False
        ):

            raise RuntimeError(
                "Unsafe trade candidate."
            )

        account_id = account["account_id"]

        cash = self.to_units(
            account["available_cash"]
        )

        cost = self.to_units(
            candidate["cost"]
        )

        fee = self.to_units(
            candidate["fee"]
        )

        remaining = cash - cost

        if remaining < self.to_units(
            self.risk.minimum_balance
        ):

            raise RuntimeError(
                "Account floor violation."
            )

        if cost > self.to_units(
            self.risk.max_trade
        ):

            raise RuntimeError(
                "Maximum trade cost exceeded."
            )

        if cost <= 0:
            raise RuntimeError("Invalid trade cost.")

        cursor = connection.execute("""
            INSERT INTO trades (
                account_id,
                signal_id,
                ticker,
                side,
                quantity,
                probability,
                entry_price,
                fee_units,
                cost_units,
                expected_edge,
                opened_at,
                contract_end,
                status,
                payload
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, 'OPEN', ?)
        """, (
            account_id,
            candidate["signal_id"],
            candidate["ticker"],
            candidate["side"],
            candidate["quantity"],
            candidate["probability"],
            candidate["entry_price"],
            fee,
            cost,
            candidate["net_edge"],
            now.isoformat(),
            candidate["contract_end"],
            self.encode(candidate)
        ))

        trade_id = cursor.lastrowid

        connection.execute("""
            UPDATE accounts
            SET cash_units = ?,
                updated_at = ?
            WHERE account_id = ?
        """, (
            remaining,
            now.isoformat(),
            account_id
        ))

        self.add_ledger(
            connection,
            account_id,
            trade_id,
            "PAPER_PURCHASE",
            -cost,
            remaining,
            now.isoformat()
        )

        return {
            **candidate,
            "trade_id": trade_id,
            "reason": "PAPER_POSITION_RECORDED",
            "action": "PAPER_POSITION_OPENED",
            "paper_trade_recorded": True,
            "available_cash_after": (
                self.to_dollars(remaining)
            ),
            "order_placed": False
        }

    # =========================================
    # OPEN POSITIONS
    # =========================================

    def get_open_trades(self):

        with self.reader() as connection:

            rows = connection.execute("""
                SELECT *
                FROM trades
                WHERE status = 'OPEN'
                ORDER BY opened_at
            """).fetchall()

            return [dict(row) for row in rows]

    # =========================================
    # SETTLEMENT
    # =========================================

    def settle_trade(
        self,
        trade_id,
        outcome,
        now=None
    ):

        now = (
            self.utc_now()
            if now is None
            else self.risk.parse_time(now)
        )

        outcome = str(outcome).upper()

        if outcome not in ("YES", "NO"):

            raise ValueError(
                "Settlement must be YES or NO."
            )

        with self.transaction() as connection:

            trade = connection.execute("""
                SELECT *
                FROM trades
                WHERE trade_id = ?
            """, (trade_id,)).fetchone()

            if trade is None:
                raise ValueError("Unknown trade.")

            if trade["status"] == "SETTLED":

                if trade["outcome"] != outcome:

                    raise RuntimeError(
                        "Conflicting settlement outcome."
                    )

                return {
                    "settled": False,
                    "reason": "ALREADY_SETTLED"
                }

            end = self.risk.parse_time(
                trade["contract_end"]
            )

            if now < end:

                raise RuntimeError(
                    "Cannot settle before expiration."
                )

            account = connection.execute("""
                SELECT cash_units
                FROM accounts
                WHERE account_id = ?
            """, (
                trade["account_id"],
            )).fetchone()

            won = trade["side"] == outcome

            payout = (
                self.to_units(trade["quantity"])
                if won else 0
            )

            profit = payout - trade["cost_units"]

            balance = (
                account["cash_units"] + payout
            )

            connection.execute("""
                UPDATE trades
                SET status = 'SETTLED',
                    outcome = ?,
                    payout_units = ?,
                    profit_units = ?,
                    settled_at = ?
                WHERE trade_id = ?
            """, (
                outcome,
                payout,
                profit,
                now.isoformat(),
                trade_id
            ))

            connection.execute("""
                UPDATE accounts
                SET cash_units = ?,
                    updated_at = ?
                WHERE account_id = ?
            """, (
                balance,
                now.isoformat(),
                trade["account_id"]
            ))

            self.add_ledger(
                connection,
                trade["account_id"],
                trade_id,
                "PAPER_SETTLEMENT",
                payout,
                balance,
                now.isoformat()
            )

            return {
                "settled": True,
                "trade_id": trade_id,
                "account_id": trade["account_id"],
                "ticker": trade["ticker"],
                "outcome": outcome,
                "won": won,
                "payout": self.to_dollars(payout),
                "profit": self.to_dollars(profit),
                "balance_after": (
                    self.to_dollars(balance)
                ),
                "mode": "paper",
                "live_trading_enabled": False
            }

    # =========================================
    # ACCOUNT PERFORMANCE
    # =========================================

    def performance(self):

        results = []

        with self.reader() as connection:

            for account_id in self.risk.STRATEGIES:

                account = self.account_state(
                    connection,
                    account_id,
                    self.utc_now()
                )

                stats = connection.execute("""
                    SELECT
                        COUNT(*) AS trades,
                        COALESCE(SUM(
                            CASE WHEN profit_units > 0
                            THEN 1 ELSE 0 END
                        ), 0) AS wins,
                        COALESCE(SUM(profit_units), 0)
                            AS profit,
                        COALESCE(SUM(fee_units), 0)
                            AS fees
                    FROM trades
                    WHERE account_id = ?
                      AND status = 'SETTLED'
                """, (account_id,)).fetchone()

                trades = stats["trades"]

                results.append({
                    **account,
                    "settled_trades": trades,
                    "wins": stats["wins"],
                    "losses": trades - stats["wins"],
                    "win_rate": (
                        stats["wins"] / trades
                        if trades else 0.0
                    ),
                    "realized_profit": (
                        self.to_dollars(stats["profit"])
                    ),
                    "settled_trade_fees": (
                        self.to_dollars(stats["fees"])
                    )
                })

        return results

    # =========================================
    # FINANCIAL RECONCILIATION
    # =========================================

    def audit(self):

        results = []

        with self.reader() as connection:

            integrity = connection.execute(
                "PRAGMA integrity_check"
            ).fetchone()[0]

            foreign_keys = connection.execute(
                "PRAGMA foreign_key_check"
            ).fetchall()

            for account_id in self.risk.STRATEGIES:

                account = connection.execute("""
                    SELECT *
                    FROM accounts
                    WHERE account_id = ?
                """, (account_id,)).fetchone()

                ledger = connection.execute("""
                    SELECT COALESCE(
                        SUM(amount_units), 0
                    ) AS total
                    FROM ledger
                    WHERE account_id = ?
                """, (account_id,)).fetchone()

                trades = connection.execute("""
                    SELECT
                        COALESCE(SUM(
                            CASE WHEN status = 'SETTLED'
                            THEN profit_units ELSE 0 END
                        ), 0) AS profit,

                        COALESCE(SUM(
                            CASE WHEN status = 'OPEN'
                            THEN cost_units ELSE 0 END
                        ), 0) AS reserved

                    FROM trades
                    WHERE account_id = ?
                """, (account_id,)).fetchone()

                expected = (
                    account["starting_units"]
                    + trades["profit"]
                    - trades["reserved"]
                )

                passed = (
                    account["cash_units"]
                    == ledger["total"]
                    == expected
                )

                results.append({
                    "account_id": account_id,
                    "cash": self.to_dollars(
                        account["cash_units"]
                    ),
                    "ledger_balance": self.to_dollars(
                        ledger["total"]
                    ),
                    "expected_balance": self.to_dollars(
                        expected
                    ),
                    "passed": passed
                })

        return {
            "integrity": integrity,
            "foreign_key_errors": len(foreign_keys),
            "accounts": results,
            "passed": (
                integrity == "ok"
                and not foreign_keys
                and all(
                    row["passed"]
                    for row in results
                )
            )
        }

    # =========================================
    # DISPLAY
    # =========================================

    def display(self):

        print("=" * 65)
        print("ETH KALSHI BOT - TRADING DATABASE")
        print("=" * 65)

        print(f"Database: {self.path}")
        print("Mode: PAPER")
        print("Live trading enabled: False")

        for account in self.performance():

            print("\n" + "-" * 65)

            print(
                f"{account['account_id']} | "
                f"{account['strategy']}"
            )

            print(
                f"Available cash: "
                f"${account['available_cash']:.2f}"
            )

            print(
                f"Reserved capital: "
                f"${account['reserved_capital']:.2f}"
            )

            print(
                f"Equity at cost: "
                f"${account['equity_at_cost']:.2f}"
            )

            print(
                f"Realized profit: "
                f"${account['realized_profit']:+.2f}"
            )

            print(
                f"Open positions: "
                f"{account['open_positions']}"
            )

            print(
                f"Settled trades: "
                f"{account['settled_trades']}"
            )

            print(
                f"Win rate: "
                f"{account['win_rate']:.2%}"
            )

        report = self.audit()

        print("\nDATABASE AUDIT")
        print("=" * 65)

        print(
            f"SQLite integrity: "
            f"{report['integrity']}"
        )

        print(
            f"Foreign key errors: "
            f"{report['foreign_key_errors']}"
        )

        print(
            f"Financial reconciliation: "
            f"{report['passed']}"
        )

        if not report["passed"]:

            raise RuntimeError(
                "Database audit failed."
            )

    # =========================================
    # ISOLATED DATABASE TESTS
    # =========================================

    @classmethod
    def self_test(cls):

        print("=" * 65)
        print("TRADING DATABASE - OFFLINE TESTS")
        print("=" * 65)

        results = []

        def check(name, condition):

            passed = bool(condition)

            results.append({
                "test": name,
                "passed": passed
            })

            print(
                f"{'PASS' if passed else 'FAIL'}"
                f" | {name}"
            )

        # Tests use a temporary database.
        # Actual paper balances are not modified.

        with tempfile.TemporaryDirectory() as folder:

            path = Path(folder) / "test_trades.db"

            db = cls(path)

            check(
                "Three accounts initialized",
                len(db.get_accounts()) == 3
            )

            check(
                "Correct starting balances",
                all(
                    account["balance"]
                    == db.risk.starting_balance
                    for account in db.get_accounts()
                )
            )

            db = cls(path)

            check(
                "Restart does not duplicate accounts",
                len(db.get_accounts()) == 3
            )

            check(
                "Initial financial audit",
                db.audit()["passed"]
            )

            now = pd.Timestamp(
                "2026-12-03T20:48:15Z"
            )

            prediction = {
                "ready": True,
                "prediction_parity_passed": True,
                "mode": "paper",
                "live_trading_enabled": False,
                "research_model": "Market Correction",
                "ticker": "KXETH15M-DATABASE-TEST",
                "decision_time": (
                    "2026-12-03T20:48:00Z"
                ),
                "timestamp": (
                    "2026-12-03T20:48:13Z"
                ),
                "contract_start": (
                    "2026-12-03T20:45:00Z"
                ),
                "contract_end": (
                    "2026-12-03T21:00:00Z"
                ),
                "probability_market_correction": 0.75,
                "yes_ask": 0.50,
                "no_ask": 0.51
            }

            signal = db.risk.create_signal(
                prediction,
                now
            )

            check(
                "Valid risk signal generated",
                signal["approved"]
            )

            check(
                "Signal saved",
                db.save_signal(signal, now)
            )

            check(
                "Duplicate signal blocked",
                not db.save_signal(signal, now)
            )

            check(
                "Pending signal persisted",
                len(db.get_pending_signals()) == 1
            )

            quote = {
                "ticker": signal["ticker"],
                "timestamp": (
                    "2026-12-03T20:49:00Z"
                ),
                "received_at": (
                    "2026-12-03T20:49:12Z"
                ),
                "yes_ask": 0.49,
                "no_ask": 0.52,
                "valid_quote": True
            }

            execution_now = pd.Timestamp(
                "2026-12-03T20:49:15Z"
            )

            early = db.execute_signal(
                signal["signal_id"],
                quote,
                "B1",
                now
            )

            check(
                "Early execution blocked",
                early["reason"]
                == "WAITING_FOR_EXECUTION_TIME"
            )

            opened = {}

            for account_id in db.risk.STRATEGIES:

                result = db.execute_signal(
                    signal["signal_id"],
                    quote,
                    account_id,
                    execution_now
                )

                check(
                    f"{account_id} paper trade recorded",
                    result.get(
                        "paper_trade_recorded"
                    ) is True
                )

                opened[account_id] = result

            check(
                "Three independent open positions",
                len(db.get_open_trades()) == 3
            )

            check(
                "Signal processing completed",
                len(db.get_pending_signals()) == 0
            )

            duplicate = db.execute_signal(
                signal["signal_id"],
                quote,
                "B1",
                execution_now
            )

            check(
                "Duplicate execution blocked",
                duplicate["reason"]
                == "DUPLICATE_EXECUTION_ATTEMPT"
            )

            check(
                "Purchase costs reserved",
                all(
                    math.isclose(
                        account["available_cash"],
                        db.risk.starting_balance
                        - opened[
                            account["account_id"]
                        ]["cost"],
                        abs_tol=1e-8
                    )
                    for account in db.get_accounts()
                )
            )

            check(
                "Audit with open positions",
                db.audit()["passed"]
            )

            db = cls(path)

            check(
                "Open positions survive restart",
                len(db.get_open_trades()) == 3
            )

            try:

                db.settle_trade(
                    opened["B1"]["trade_id"],
                    "YES",
                    execution_now
                )

                blocked = False

            except RuntimeError:

                blocked = True

            check(
                "Premature settlement blocked",
                blocked
            )

            settlement_time = pd.Timestamp(
                "2026-12-03T21:01:00Z"
            )

            # Different synthetic outcomes test both
            # winning and losing settlement branches.
            # Production must use one official outcome
            # for all accounts holding the same ticker.

            for account_id in db.risk.STRATEGIES:

                outcome = (
                    "NO"
                    if account_id == "B3"
                    else "YES"
                )

                result = db.settle_trade(
                    opened[account_id]["trade_id"],
                    outcome,
                    settlement_time
                )

                check(
                    f"{account_id} settlement recorded",
                    result["settled"]
                )

                expected = (
                    db.risk.starting_balance
                    - opened[account_id]["cost"]
                    + (
                        opened[account_id]["quantity"]
                        if outcome == "YES"
                        else 0
                    )
                )

                check(
                    f"{account_id} settlement balance",
                    math.isclose(
                        result["balance_after"],
                        expected,
                        abs_tol=1e-8
                    )
                )

            repeated = db.settle_trade(
                opened["B1"]["trade_id"],
                "YES",
                settlement_time
            )

            check(
                "Duplicate settlement blocked",
                repeated["reason"]
                == "ALREADY_SETTLED"
            )

            check(
                "All positions closed",
                len(db.get_open_trades()) == 0
            )

            check(
                "Final financial reconciliation",
                db.audit()["passed"]
            )

            db = cls(path)

            check(
                "Settled balances survive restart",
                db.audit()["passed"]
                and len(db.get_open_trades()) == 0
            )

        passed = sum(
            result["passed"]
            for result in results
        )

        failed = len(results) - passed

        print("\nDATABASE TEST SUMMARY")
        print("=" * 65)

        print(f"Total tests: {len(results)}")
        print(f"Passed: {passed}")
        print(f"Failed: {failed}")
        print("Production database untouched: True")
        print("Live trading enabled: False")

        if failed:

            raise RuntimeError(
                "Database validation failed."
            )

        print("Database ready: True")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="ETH Kalshi paper trading database"
    )

    parser.add_argument(
        "--test",
        action="store_true",
        help="Run isolated database tests"
    )

    args = parser.parse_args()

    if args.test:

        TradingDatabase.self_test()

    else:

        database = TradingDatabase()
        database.display()
