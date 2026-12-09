import json
import math
from datetime import datetime, timezone


class CapitalReservations:
    ACTIVE_STATES = (
        "RESERVED",
        "SUBMITTING",
        "UNCERTAIN",
        "FILLED",
    )

    def __init__(self, database):
        self.db = database

        if set(database.risk.STRATEGIES) != {"B5"}:
            raise RuntimeError("B5 database required.")

        self.initialize()

    @staticmethod
    def timestamp():
        return datetime.now(timezone.utc).isoformat()

    def initialize(self):

        with self.db.transaction() as connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS
                capital_reservations (
                    reservation_id TEXT PRIMARY KEY,
                    account_id TEXT NOT NULL
                        CHECK(account_id = 'B5'),
                    signal_id TEXT NOT NULL UNIQUE,
                    ticker TEXT NOT NULL,
                    amount_units INTEGER NOT NULL
                        CHECK(amount_units > 0),
                    state TEXT NOT NULL CHECK(state IN (
                        'RESERVED',
                        'SUBMITTING',
                        'UNCERTAIN',
                        'FILLED',
                        'RELEASED',
                        'RECONCILED'
                    )),
                    payload TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY(account_id)
                        REFERENCES accounts(account_id),
                    FOREIGN KEY(signal_id)
                        REFERENCES signals(signal_id)
                )
            """)

            connection.execute("""
                CREATE UNIQUE INDEX IF NOT EXISTS
                one_active_capital_reservation
                ON capital_reservations(account_id)
                WHERE state IN (
                    'RESERVED',
                    'SUBMITTING',
                    'UNCERTAIN',
                    'FILLED'
                )
            """)

    def reserved_units(self, connection):

        return connection.execute("""
            SELECT COALESCE(SUM(amount_units), 0)
            FROM capital_reservations
            WHERE account_id = 'B5'
              AND state IN (
                  'RESERVED',
                  'SUBMITTING',
                  'UNCERTAIN',
                  'FILLED'
              )
        """).fetchone()[0]

    def balances(self):

        with self.db.transaction() as connection:
            cash = connection.execute("""
                SELECT cash_units
                FROM accounts
                WHERE account_id = 'B5'
            """).fetchone()[0]

            reserved = self.reserved_units(connection)

            return {
                "cash": self.db.to_dollars(cash),
                "pending_reservations": self.db.to_dollars(reserved),
                "available_cash": self.db.to_dollars(cash - reserved),
                "mode": "simulation",
                "live_trading_enabled": False,
            }

    def reserve(self, reservation_id, candidate):

        from src.financial_authorization import FinancialAuthorization

        def reject(reason):
            return {
                "approved": False,
                "reason": reason,
                "mode": "simulation",
                "live_trading_enabled": False,
                "order_placed": False,
            }

        if not isinstance(reservation_id, str):
            return reject("INVALID_RESERVATION_ID")

        if not reservation_id.strip():
            return reject("INVALID_RESERVATION_ID")

        with self.db.transaction() as connection:
            now = self.db.utc_now()

            existing = connection.execute(
                """
                SELECT reservation_id
                FROM capital_reservations
                WHERE reservation_id = ?
                   OR signal_id = ?
            """,
                (
                    reservation_id,
                    candidate.get("signal_id"),
                ),
            ).fetchone()

            if existing:
                return reject("DUPLICATE_RESERVATION")

            if self.reserved_units(connection) > 0:
                return reject("ACTIVE_RESERVATION_EXISTS")

            signal = connection.execute(
                """
                SELECT ticker, side, status, contract_end
                FROM signals
                WHERE signal_id = ?
            """,
                (candidate.get("signal_id"),),
            ).fetchone()

            if signal is None:
                return reject("SIGNAL_NOT_FOUND")

            if signal["status"] != "PENDING":
                return reject("SIGNAL_NOT_PENDING")

            if signal["ticker"] != candidate.get("ticker") or signal[
                "side"
            ] != candidate.get("side"):
                return reject("SIGNAL_MISMATCH")

            try:
                end = self.db.risk.parse_time(signal["contract_end"])

                candidate_end = self.db.risk.parse_time(candidate["contract_end"])

                if candidate_end != end or now >= end:
                    return reject("INVALID_CONTRACT_TIME")

            except Exception:
                return reject("INVALID_CONTRACT_TIME")

            account = self.db.account_state(
                connection,
                "B5",
                now,
            )

            authorization = FinancialAuthorization(self.db.risk).evaluate(
                candidate,
                account,
                now,
            )

            if not authorization["approved"]:
                return reject(authorization["reason"])

            cost = authorization["verified_cost"]

            if not math.isfinite(cost) or cost <= 0:
                return reject("INVALID_RESERVATION_COST")

            amount = self.db.to_units(cost)

            cash = self.db.to_units(account["available_cash"])

            floor = self.db.to_units(self.db.risk.minimum_balance)

            if amount <= 0 or cash - amount < floor:
                return reject("INSUFFICIENT_CAPITAL")

            connection.execute(
                """
                INSERT INTO capital_reservations (
                    reservation_id,
                    account_id,
                    signal_id,
                    ticker,
                    amount_units,
                    state,
                    payload,
                    created_at,
                    updated_at
                )
                VALUES (?, 'B5', ?, ?, ?, 'RESERVED',
                        ?, ?, ?)
            """,
                (
                    reservation_id,
                    candidate["signal_id"],
                    candidate["ticker"],
                    amount,
                    json.dumps(candidate, default=str),
                    now.isoformat(),
                    now.isoformat(),
                ),
            )

            return {
                "approved": True,
                "reason": "CAPITAL_RESERVED",
                "reservation_id": reservation_id,
                "reserved_amount": self.db.to_dollars(amount),
                "available_cash": self.db.to_dollars(cash - amount),
                "mode": "simulation",
                "live_trading_enabled": False,
                "order_placed": False,
            }

    def get(self, reservation_id):

        with self.db.reader() as connection:
            row = connection.execute(
                """
                SELECT *
                FROM capital_reservations
                WHERE reservation_id = ?
            """,
                (reservation_id,),
            ).fetchone()

            return dict(row) if row else None

    def active(self):

        with self.db.reader() as connection:
            rows = connection.execute("""
                SELECT *
                FROM capital_reservations
                WHERE state IN (
                    'RESERVED',
                    'SUBMITTING',
                    'UNCERTAIN',
                    'FILLED'
                )
                ORDER BY created_at
            """).fetchall()

            return [dict(row) for row in rows]
