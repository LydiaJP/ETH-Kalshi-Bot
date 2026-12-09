"""
Atomic early-exit accounting for B5.

Extends the existing capital-aware database.
All transactions are simulated.

No authenticated trading endpoints are used.
"""

import argparse

from pathlib import Path
from decimal import Decimal
from tempfile import TemporaryDirectory

import pandas as pd

from src.capital_ai import CapitalDB
from src.exit_engine import ExitEngine


class ExitDatabase(CapitalDB):
    def initialize(self):

        super().initialize()

        with self.transaction() as connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS early_exits (
                    exit_id INTEGER PRIMARY KEY AUTOINCREMENT,

                    trade_id INTEGER NOT NULL UNIQUE,

                    account_id TEXT NOT NULL,

                    ticker TEXT NOT NULL,

                    side TEXT NOT NULL
                        CHECK(side IN ('YES', 'NO')),

                    quantity INTEGER NOT NULL
                        CHECK(quantity > 0),

                    exit_price REAL NOT NULL,

                    gross_units INTEGER NOT NULL,

                    exit_fee_units INTEGER NOT NULL,

                    net_units INTEGER NOT NULL,

                    profit_units INTEGER NOT NULL,

                    expected_hold_value REAL NOT NULL,

                    exit_edge REAL NOT NULL,

                    reason TEXT NOT NULL,

                    exited_at TEXT NOT NULL,

                    payload TEXT NOT NULL,

                    FOREIGN KEY(trade_id)
                        REFERENCES trades(trade_id),

                    FOREIGN KEY(account_id)
                        REFERENCES accounts(account_id)
                )
            """)

            connection.execute("""
                CREATE INDEX IF NOT EXISTS
                    early_exits_account_index
                ON early_exits(account_id, exited_at)
            """)

    # =========================================
    # ATOMIC PAPER SALE
    # =========================================

    def sell_position(self, trade_id, prediction, book, now=None):

        engine = ExitEngine()

        with self.transaction() as connection:
            now = self.utc_now() if now is None else self.risk.parse_time(now)

            trade = connection.execute(
                """
                SELECT *
                FROM trades
                WHERE trade_id = ?
            """,
                (trade_id,),
            ).fetchone()

            if trade is None:
                return engine.hold("TRADE_NOT_FOUND")

            trade = dict(trade)

            if trade["account_id"] != "B5":
                return engine.hold("UNSUPPORTED_EXIT_ACCOUNT")

            if trade["status"] != "OPEN":
                return engine.hold("POSITION_ALREADY_CLOSED")

            existing = connection.execute(
                """
                SELECT exit_id
                FROM early_exits
                WHERE trade_id = ?
            """,
                (trade_id,),
            ).fetchone()

            if existing is not None:
                return engine.hold("DUPLICATE_EXIT")

            # Recalculate the exit decision inside
            # the database transaction.

            candidate = engine.evaluate(trade, prediction, book, now)

            if candidate["approved"] is not True:
                return candidate

            if (
                candidate.get("mode") != "paper"
                or candidate.get("live_trading_enabled") is not False
                or candidate.get("order_placed") is not False
            ):
                raise RuntimeError("Unsafe exit candidate.")

            if candidate["quantity"] != trade["quantity"]:
                raise RuntimeError("Partial exits are disabled.")

            # -------------------------------------
            # EXACT MONETARY ACCOUNTING
            # -------------------------------------

            quantity = trade["quantity"]

            price = Decimal(str(candidate["exit_price"]))

            gross = self.to_units(price * quantity)

            fee = self.to_units(engine.calculate_fee(quantity, price))

            net = gross - fee

            if net <= 0:
                return engine.hold("NONPOSITIVE_NET_PROCEEDS")

            if gross > self.to_units(quantity):
                raise RuntimeError("Invalid sale proceeds.")

            profit = net - trade["cost_units"]

            account = connection.execute(
                """
                SELECT cash_units
                FROM accounts
                WHERE account_id = ?
            """,
                (trade["account_id"],),
            ).fetchone()

            balance = account["cash_units"] + net

            timestamp = now.isoformat()

            # -------------------------------------
            # RECORD EARLY EXIT
            # -------------------------------------

            cursor = connection.execute(
                """
                INSERT INTO early_exits (
                    trade_id,
                    account_id,
                    ticker,
                    side,
                    quantity,
                    exit_price,
                    gross_units,
                    exit_fee_units,
                    net_units,
                    profit_units,
                    expected_hold_value,
                    exit_edge,
                    reason,
                    exited_at,
                    payload
                )
                VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?, ?
                )
            """,
                (
                    trade_id,
                    trade["account_id"],
                    trade["ticker"],
                    trade["side"],
                    quantity,
                    float(price),
                    gross,
                    fee,
                    net,
                    profit,
                    candidate["expected_hold_value"],
                    candidate["exit_edge"],
                    candidate["reason"],
                    timestamp,
                    self.encode(candidate),
                ),
            )

            exit_id = cursor.lastrowid

            # SETTLED is retained for compatibility
            # with existing financial calculations.
            #
            # EARLY_EXIT distinguishes a sale from
            # an official YES or NO settlement.

            updated = connection.execute(
                """
                UPDATE trades
                SET status = 'SETTLED',
                    outcome = 'EARLY_EXIT',
                    payout_units = ?,
                    profit_units = ?,
                    settled_at = ?
                WHERE trade_id = ?
                  AND status = 'OPEN'
            """,
                (net, profit, timestamp, trade_id),
            )

            if updated.rowcount != 1:
                raise RuntimeError("Position closure failed.")

            connection.execute(
                """
                UPDATE accounts
                SET cash_units = ?,
                    updated_at = ?
                WHERE account_id = ?
            """,
                (balance, timestamp, trade["account_id"]),
            )

            self.add_ledger(
                connection,
                trade["account_id"],
                trade_id,
                "PAPER_EARLY_SALE",
                net,
                balance,
                timestamp,
            )

            return {
                **candidate,
                "exit_id": exit_id,
                "approved": True,
                "action": "PAPER_POSITION_SOLD",
                "position_closed": True,
                "closure_type": "EARLY_EXIT",
                "gross_proceeds": (self.to_dollars(gross)),
                "exit_fee": (self.to_dollars(fee)),
                "net_proceeds": (self.to_dollars(net)),
                "realized_profit": (self.to_dollars(profit)),
                "balance_after": (self.to_dollars(balance)),
                "mode": "paper",
                "live_trading_enabled": False,
                "order_placed": False,
            }

    # =========================================
    # OFFICIAL SETTLEMENT PROTECTION
    # =========================================

    def settle_trade(self, trade_id, outcome, now=None):

        with self.reader() as connection:
            existing = connection.execute(
                """
                SELECT exit_id
                FROM early_exits
                WHERE trade_id = ?
            """,
                (trade_id,),
            ).fetchone()

        if existing is not None:
            return {"settled": False, "reason": "POSITION_ALREADY_SOLD"}

        return super().settle_trade(trade_id, outcome, now)

    # =========================================
    # EXIT HISTORY
    # =========================================

    def get_early_exits(self):

        with self.reader() as connection:
            rows = connection.execute("""
                SELECT *
                FROM early_exits
                ORDER BY exited_at DESC
            """).fetchall()

        return [
            {
                **dict(row),
                "gross_proceeds": (self.to_dollars(row["gross_units"])),
                "exit_fee": (self.to_dollars(row["exit_fee_units"])),
                "net_proceeds": (self.to_dollars(row["net_units"])),
                "realized_profit": (self.to_dollars(row["profit_units"])),
            }
            for row in rows
        ]

    # =========================================
    # EXTENDED PERFORMANCE METRICS
    # =========================================

    def performance(self):

        results = super().performance()

        with self.reader() as connection:
            for account in results:
                stats = connection.execute(
                    """
                    SELECT
                        COUNT(*) AS exits,

                        COALESCE(SUM(
                            CASE WHEN profit_units > 0
                            THEN 1 ELSE 0 END
                        ), 0) AS profitable_exits,

                        COALESCE(
                            SUM(profit_units), 0
                        ) AS profit,

                        COALESCE(
                            SUM(exit_fee_units), 0
                        ) AS fees

                    FROM early_exits
                    WHERE account_id = ?
                """,
                    (account["account_id"],),
                ).fetchone()

                exit_fees = self.to_dollars(stats["fees"])

                account.update(
                    {
                        "early_exits": stats["exits"],
                        "profitable_early_exits": (stats["profitable_exits"]),
                        "early_exit_profit": (self.to_dollars(stats["profit"])),
                        "early_exit_fees": exit_fees,
                        "official_settlements": (
                            account["settled_trades"] - stats["exits"]
                        ),
                        "total_closed_trade_fees": (
                            account["settled_trade_fees"] + exit_fees
                        ),
                    }
                )

        return results

    # =========================================
    # EXTENDED FINANCIAL AUDIT
    # =========================================

    def audit(self):

        report = super().audit()

        with self.reader() as connection:
            invalid = connection.execute("""
                SELECT COUNT(*)

                FROM early_exits e

                JOIN trades t
                    ON e.trade_id = t.trade_id

                WHERE t.status != 'SETTLED'

                   OR t.outcome IS NOT 'EARLY_EXIT'

                   OR t.account_id != e.account_id

                   OR t.quantity != e.quantity

                   OR t.side != e.side

                   OR t.ticker != e.ticker

                   OR t.payout_units IS NOT e.net_units

                   OR t.profit_units IS NOT e.profit_units

                   OR e.net_units != (
                       e.gross_units - e.exit_fee_units
                   )

                   OR e.profit_units != (
                       e.net_units - t.cost_units
                   )

                   OR (
                       SELECT COUNT(*)
                       FROM ledger l
                       WHERE l.trade_id = e.trade_id
                         AND l.event_type = 'PAPER_EARLY_SALE'
                         AND l.amount_units = e.net_units
                   ) != 1
            """).fetchone()[0]

            missing = connection.execute("""
                SELECT COUNT(*)
                FROM trades t
                WHERE t.outcome = 'EARLY_EXIT'
                  AND NOT EXISTS (
                      SELECT 1
                      FROM early_exits e
                      WHERE e.trade_id = t.trade_id
                  )
            """).fetchone()[0]

        report["early_exit_errors"] = invalid + missing

        report["passed"] = report["passed"] and report["early_exit_errors"] == 0

        return report


# =============================================
# SYNTHETIC TEST POSITION
# =============================================


def create_test_position(db):

    from src.control_test_support import authorize_test_database

    authorize_test_database(db)

    risk = db.risk

    now = pd.Timestamp("2026-12-07T12:01:15Z")

    prediction = {
        "ready": True,
        "prediction_parity_passed": True,
        "mode": "paper",
        "live_trading_enabled": False,
        "ticker": "KXETH15M-EXIT-DB-TEST",
        "contract_start": ("2026-12-07T12:00:00Z"),
        "contract_end": ("2026-12-07T12:15:00Z"),
        "decision_time": ("2026-12-07T12:01:00Z"),
        "timestamp": now.isoformat(),
        "probability_combined": 0.95,
        "probability_raw_market": 0.50,
        "yes_ask": 0.40,
        "no_ask": 0.61,
    }

    signal = risk.create_signal(risk.adapt(prediction), now)

    assert signal["approved"], signal

    assert db.save_signal(signal, now)

    immediate = getattr(risk, "IMMEDIATE_PAPER_EXECUTION", False)

    expected_delay = 0 if immediate else 60

    assert (
        risk.parse_time(signal["execution_time"])
        - risk.parse_time(signal["signal_time"])
    ).total_seconds() == expected_delay

    execution_time = now if immediate else now + pd.Timedelta(minutes=1)

    prediction.update(
        decision_time=signal["execution_time"], timestamp=execution_time.isoformat()
    )

    quote = {
        "ticker": signal["ticker"],
        "timestamp": signal["execution_time"],
        "received_at": execution_time.isoformat(),
        "valid_quote": True,
        "yes_ask": 0.40,
        "no_ask": 0.61,
        "prediction": prediction,
        "asks": [["0.40", "100"]],
    }

    result = db.execute_signal(signal["signal_id"], quote, "B5", execution_time)

    assert result["approved"], result

    return result


def create_exit_inputs(trade, profitable=True):

    now = pd.Timestamp("2026-12-07T12:05:15Z")

    bid = 0.75 if profitable else 0.25

    prediction = {
        "ready": True,
        "prediction_parity_passed": True,
        "mode": "paper",
        "live_trading_enabled": False,
        "ticker": trade["ticker"],
        "contract_end": trade["contract_end"],
        "decision_time": ("2026-12-07T12:05:00Z"),
        "timestamp": now.isoformat(),
        "probability_combined": (0.45 if profitable else 0.01),
        "probability_raw_market": bid,
    }

    book = {
        "ticker": trade["ticker"],
        "received_at": now.isoformat(),
        "sequence": 100,
        "yes_bid": bid,
        "no_bid": round(0.99 - bid, 2),
        "yes_asks": [[str(round(bid + 0.01, 2)), "100"]],
        "no_asks": [[str(round(1 - bid, 2)), "100"]],
    }

    return prediction, book, now


# =============================================
# OFFLINE ACCOUNTING TESTS
# =============================================


def test():

    with TemporaryDirectory() as folder:
        path = Path(folder) / "exit_test.db"

        db = ExitDatabase(path, starting_balance=17.0232)

        trade = create_test_position(db)

        assert db.audit()["passed"]

        print("PASS: Paper purchase and audit")

        prediction, book, now = create_exit_inputs(trade)

        cash_before = db.get_account("B5")["available_cash"]

        # 1. Reject stale exit quote.

        stale = dict(book, received_at=(now - pd.Timedelta(seconds=3)).isoformat())

        result = db.sell_position(trade["trade_id"], prediction, stale, now)

        assert not result["approved"]

        assert result["reason"] == ("STALE_ORDERBOOK")

        assert db.get_account("B5")["available_cash"] == cash_before

        print("PASS: Stale sale blocked")

        # 2. Reject insufficient liquidity.

        thin = dict(book, no_asks=[["0.25", "0.1"]])

        result = db.sell_position(trade["trade_id"], prediction, thin, now)

        assert not result["approved"]

        assert result["reason"] == ("INSUFFICIENT_EXIT_LIQUIDITY")

        print("PASS: Insufficient sale liquidity blocked")

        # 3. Successful early sale.

        result = db.sell_position(trade["trade_id"], prediction, book, now)

        assert result["approved"], result

        assert result["position_closed"]

        assert result["realized_profit"] > 0

        print("PASS: Profitable early sale")

        # 4. Exact sale accounting.

        expected = cash_before + result["net_proceeds"]

        assert abs(result["balance_after"] - expected) < 1e-8

        assert (
            abs(result["gross_proceeds"] - result["exit_fee"] - result["net_proceeds"])
            < 1e-8
        )

        print("PASS: Net proceeds and fees")

        # 5. Duplicate prevention.

        repeated = db.sell_position(trade["trade_id"], prediction, book, now)

        assert not repeated["approved"]

        print("PASS: Duplicate sale prevented")

        # 6. Position closure.

        assert not db.get_open_trades()

        assert len(db.get_early_exits()) == 1

        print("PASS: Position closed and recorded")

        # 7. Prevent double payout.

        settlement = db.settle_trade(
            trade["trade_id"], "YES", pd.Timestamp("2026-12-07T12:16:00Z")
        )

        assert settlement["reason"] == ("POSITION_ALREADY_SOLD")

        print("PASS: Duplicate settlement prevented")

        # 8. Daily profit accounting.

        account = db.get_account("B5", now)

        assert abs(account["daily_pnl"] - result["realized_profit"]) < 1e-8

        print("PASS: Daily realized profit")

        # 9. Performance accounting.

        performance = db.performance()[0]

        assert performance["early_exits"] == 1

        assert performance["official_settlements"] == 0

        assert performance["total_closed_trade_fees"] >= result["exit_fee"]

        print("PASS: Early exit performance metrics")

        # 10. Financial reconciliation.

        assert db.audit()["passed"]

        print("PASS: Extended financial audit")

        # 11. Restart protection.

        restarted = ExitDatabase(path)

        assert restarted.audit()["passed"]

        assert len(restarted.get_early_exits()) == 1

        assert (
            abs(restarted.get_account("B5")["balance"] - result["balance_after"]) < 1e-8
        )

        print("PASS: Exit history survives restart")

        # 12. Loss mitigation accounting.

        loss_db = ExitDatabase(Path(folder) / "loss_test.db", starting_balance=17.0232)

        loss_trade = create_test_position(loss_db)

        p, b, t = create_exit_inputs(loss_trade, profitable=False)

        loss = loss_db.sell_position(loss_trade["trade_id"], p, b, t)

        assert loss["approved"], loss

        assert loss["realized_profit"] < 0

        assert loss_db.audit()["passed"]

        assert (
            abs(loss_db.get_account("B5", t)["daily_pnl"] - loss["realized_profit"])
            < 1e-8
        )

        print("PASS: Early loss accounting")

        # 13. Paper-only safety.

        assert result["order_placed"] is False

        assert loss["order_placed"] is False

        assert result["live_trading_enabled"] is False

        print("PASS: Paper-only protection")

    print("\nExit database tests: 14/14 passed")
    print("Production databases modified: False")
    print("Real orders placed: 0")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--test", action="store_true")

    args = parser.parse_args()

    if args.test:
        test()

    else:
        print("Exit database ready for integration.")

        print("Run --test for isolated validation.")


if __name__ == "__main__":
    main()
