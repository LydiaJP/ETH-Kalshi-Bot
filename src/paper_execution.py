import argparse
import json
import math
import time
import tempfile
import logging

from decimal import Decimal
from pathlib import Path

import pandas as pd

from src.kalshi_client import KalshiClient
from src.trading_database import TradingDatabase


class PaperExecution:

    REFRESH_SECONDS = 2
    MAX_BOOK_REQUEST_SECONDS = 5

    FINAL_STATUSES = {
        "finalized",
        "settled"
    }

    def __init__(self, database=None, client=None):

        self.db = (
            database
            if database is not None
            else TradingDatabase()
        )

        self.client = (
            client
            if client is not None
            else KalshiClient()
        )

        self.risk = self.db.risk

        self.directory = Path("data/live/execution")
        self.directory.mkdir(
            parents=True,
            exist_ok=True
        )

        Path("logs").mkdir(exist_ok=True)

        self.logger = logging.getLogger(
            "paper_execution"
        )

        self.logger.setLevel(logging.INFO)

        if not self.logger.handlers:

            handler = logging.FileHandler(
                "logs/paper_execution.log",
                encoding="utf-8"
            )

            handler.setFormatter(
                logging.Formatter(
                    "%(asctime)s | %(levelname)s | "
                    "%(message)s"
                )
            )

            self.logger.addHandler(handler)

        self.signals_created = 0
        self.positions_opened = 0
        self.positions_settled = 0
        self.last_prediction_key = None

    # =========================================
    # 1. UTILITIES
    # =========================================

    @staticmethod
    def utc_now():
        return pd.Timestamp.now(tz="UTC")

    @staticmethod
    def parse_time(value):

        timestamp = pd.Timestamp(value)

        if pd.isna(timestamp):
            raise ValueError("Missing timestamp.")

        if timestamp.tzinfo is None:
            raise ValueError(
                "Timestamp must be timezone-aware."
            )

        return timestamp.tz_convert("UTC")

    @staticmethod
    def read_json(path):

        with open(
            path,
            "r",
            encoding="utf-8"
        ) as file:

            return json.load(file)

    def save_status(self, status, ready=False):

        payload = {
            "timestamp": self.utc_now().isoformat(),
            "status": status,
            "ready": ready,
            "signals_created": self.signals_created,
            "positions_opened": self.positions_opened,
            "positions_settled": self.positions_settled,
            "accounts": self.db.performance(),
            "mode": "paper",
            "live_trading_enabled": False
        }

        self.risk.atomic_json(
            self.directory / "execution_status.json",
            payload
        )

    # =========================================
    # 2. ORDER BOOK NORMALIZATION
    # =========================================

    @staticmethod
    def normalize_levels(levels):

        normalized = {}

        if not isinstance(levels, list):

            raise ValueError(
                "Invalid order book levels."
            )

        for level in levels:

            if (
                not isinstance(level, (list, tuple))
                or len(level) != 2
            ):

                raise ValueError(
                    "Malformed order book level."
                )

            price = Decimal(str(level[0]))
            quantity = Decimal(str(level[1]))

            if (
                not price.is_finite()
                or not quantity.is_finite()
                or not 0 < price < 1
                or quantity < 0
            ):

                raise ValueError(
                    "Invalid order book price or quantity."
                )

            if quantity == 0:
                continue

            normalized[price] = (
                normalized.get(price, Decimal("0"))
                + quantity
            )

        return sorted(
            normalized.items(),
            key=lambda item: item[0],
            reverse=True
        )

    def parse_orderbook(self, response):

        book = response.get("orderbook_fp")

        if not isinstance(book, dict):

            raise ValueError(
                "Unsupported order book format."
            )

        yes_bids = self.normalize_levels(
            book.get("yes_dollars", [])
        )

        no_bids = self.normalize_levels(
            book.get("no_dollars", [])
        )

        if not yes_bids or not no_bids:

            raise ValueError(
                "Two-sided liquidity unavailable."
            )

        yes_bid = yes_bids[0][0]
        no_bid = no_bids[0][0]

        yes_asks = [
            (Decimal("1") - price, quantity)
            for price, quantity in no_bids
        ]

        no_asks = [
            (Decimal("1") - price, quantity)
            for price, quantity in yes_bids
        ]

        yes_ask = yes_asks[0][0]
        no_ask = no_asks[0][0]

        if yes_bid > yes_ask:

            raise ValueError(
                "Crossed order book."
            )

        return {
            "yes_bid": float(yes_bid),
            "no_bid": float(no_bid),
            "yes_ask": float(yes_ask),
            "no_ask": float(no_ask),
            "spread": float(yes_ask - yes_bid),
            "yes_asks": yes_asks,
            "no_asks": no_asks
        }

    # =========================================
    # 3. LIQUIDITY VERIFICATION
    # =========================================

    def check_liquidity(
        self,
        book,
        side,
        maximum_price,
        quantity
    ):

        if side not in ("YES", "NO"):

            raise ValueError("Invalid side.")

        if quantity < 1:

            raise ValueError("Invalid quantity.")

        limit = Decimal(str(maximum_price))

        levels = book[
            "yes_asks"
            if side == "YES"
            else "no_asks"
        ]

        available = sum(
            (
                size
                for price, size in levels
                if price <= limit
            ),
            Decimal("0")
        )

        return {
            "sufficient": (
                available >= Decimal(quantity)
            ),
            "available_quantity": float(available),
            "requested_quantity": quantity,
            "maximum_price": maximum_price
        }

    def fetch_orderbook(self, ticker):

        started = time.monotonic()

        response = self.client.get_orderbook(
            ticker
        )

        received = self.utc_now()

        elapsed = time.monotonic() - started

        if elapsed > self.MAX_BOOK_REQUEST_SECONDS:

            raise RuntimeError(
                "Order book request exceeded freshness limit."
            )

        book = self.parse_orderbook(response)

        book["ticker"] = ticker
        book["received_at"] = received.isoformat()
        book["request_seconds"] = elapsed

        return book

    # =========================================
    # 4. SIGNAL INGESTION
    # =========================================

    def process_prediction(self, prediction):

        if prediction.get("ready") is not True:
            return None

        key = (
            prediction.get("ticker"),
            prediction.get("decision_time")
        )

        if key == self.last_prediction_key:
            return None

        self.last_prediction_key = key

        now = self.utc_now()

        signal = self.risk.create_signal(
            prediction,
            now
        )

        if not signal["approved"]:

            self.logger.info(
                "%s | NO TRADE | %s",
                prediction.get("ticker"),
                signal["reason"]
            )

            return signal

        saved = self.db.save_signal(
            signal,
            now
        )

        if not saved:

            return self.risk.reject(
                "CONTRACT_SIGNAL_ALREADY_EXISTS"
            )

        self.signals_created += 1

        self.db.log_event(
            "SIGNAL_CREATED",
            "First qualifying paper signal saved.",
            signal
        )

        print("\n" + "=" * 65)
        print("PAPER SIGNAL CREATED")
        print("=" * 65)

        print(f"Ticker: {signal['ticker']}")
        print(f"Side: {signal['side']}")

        print(
            f"Probability: "
            f"{signal['signal_probability']:.2%}"
        )

        print(
            f"Signal edge: "
            f"${signal['signal_edge']:.4f}"
        )

        print(
            f"Execution minute: "
            f"{signal['execution_time']}"
        )

        print("Actual order placed: False")

        return signal

    # =========================================
    # 5. EXECUTION QUOTE
    # =========================================

    def build_execution_quote(
        self,
        signal,
        prediction
    ):

        if prediction.get("ready") is not True:
            return None

        if prediction.get("ticker") != signal["ticker"]:
            return None

        expected = self.parse_time(
            signal["execution_time"]
        )

        decision = self.parse_time(
            prediction["decision_time"]
        )

        if decision != expected:
            return None

        now = self.utc_now()

        if not (
            expected <= now
            < self.parse_time(signal["contract_end"])
        ):

            return None

        if (
            now - expected
        ).total_seconds() > self.risk.MAX_EXECUTION_AGE:

            return None

        if (
            prediction.get("prediction_parity_passed")
            is not True
            or prediction.get("mode") != "paper"
            or prediction.get("live_trading_enabled")
            is not False
        ):

            return None

        # Verify actual current market liquidity.
        book = self.fetch_orderbook(
            signal["ticker"]
        )

        # Use the worse of the completed-candle
        # quote and the current order book quote.
        # This avoids optimistic simulated fills.

        yes_ask = max(
            float(prediction["yes_ask"]),
            book["yes_ask"]
        )

        no_ask = max(
            float(prediction["no_ask"]),
            book["no_ask"]
        )

        if not (
            self.risk.valid_price(yes_ask)
            and self.risk.valid_price(no_ask)
        ):

            return None

        quote = {
            "ticker": signal["ticker"],
            "timestamp": expected.isoformat(),
            "received_at": book["received_at"],
            "yes_ask": yes_ask,
            "no_ask": no_ask,
            "valid_quote": True
        }

        return quote, book

    # =========================================
    # 6. EXECUTION ATTEMPT TRACKING
    # =========================================

    def already_attempted(
        self,
        signal_id,
        account_id
    ):

        with self.db.reader() as connection:

            row = connection.execute("""
                SELECT 1
                FROM execution_attempts
                WHERE signal_id = ?
                  AND account_id = ?
            """, (
                signal_id,
                account_id
            )).fetchone()

            return row is not None

    def record_rejection(
        self,
        signal,
        account_id,
        reason,
        details=None
    ):

        now = self.utc_now().isoformat()

        result = self.risk.reject(
            reason,
            details=details
        )

        with self.db.transaction() as connection:

            connection.execute("""
                INSERT OR IGNORE
                INTO execution_attempts (
                    signal_id,
                    account_id,
                    approved,
                    reason,
                    attempted_at,
                    payload
                )
                VALUES (?, ?, 0, ?, ?, ?)
            """, (
                signal["signal_id"],
                account_id,
                reason,
                now,
                self.db.encode(result)
            ))

            count = connection.execute("""
                SELECT COUNT(*)
                FROM execution_attempts
                WHERE signal_id = ?
            """, (
                signal["signal_id"],
            )).fetchone()[0]

            if count == len(self.risk.STRATEGIES):

                connection.execute("""
                    UPDATE signals
                    SET status = 'PROCESSED'
                    WHERE signal_id = ?
                      AND status = 'PENDING'
                """, (
                    signal["signal_id"],
                ))

        return result

    # =========================================
    # 7. PAPER EXECUTION
    # =========================================

    def execute_pending(self, prediction):

        results = []

        self.db.expire_signals()

        for signal in self.db.get_pending_signals():

            now = self.utc_now()

            execution_time = self.parse_time(
                signal["execution_time"]
            )

            if now < execution_time:
                continue

            prepared = self.build_execution_quote(
                signal,
                prediction
            )

            if prepared is None:
                continue

            quote, book = prepared

            for account_id in self.risk.STRATEGIES:

                if self.already_attempted(
                    signal["signal_id"],
                    account_id
                ):

                    continue

                now = self.utc_now()

                # Recheck freshness for each account.

                if (
                    now - execution_time
                ).total_seconds() > (
                    self.risk.MAX_EXECUTION_AGE
                ):

                    break

                account = self.db.get_account(
                    account_id,
                    now
                )

                candidate = self.risk.evaluate_execution(
                    signal,
                    quote,
                    account,
                    account_id,
                    now
                )

                # Shadow research is isolated from paper decisions.
                try:
                    from src.shadow_execution import evaluate, record
                    record(evaluate(
                        self.risk, self.check_liquidity,
                        signal, prediction, account, account_id,
                        quote, book, candidate
                    ))
                except Exception:
                    self.logger.exception("SHADOW_EVALUATION_FAILED")

                if not candidate["approved"]:

                    result = self.record_rejection(
                        signal,
                        account_id,
                        candidate["reason"],
                        candidate
                    )

                    results.append(result)

                    print(
                        f"{account_id} | NO TRADE | "
                        f"{result['reason']}"
                    )

                    continue

                liquidity = self.check_liquidity(
                    book,
                    candidate["side"],
                    candidate["entry_price"],
                    candidate["quantity"]
                )

                if not liquidity["sufficient"]:

                    result = self.record_rejection(
                        signal,
                        account_id,
                        "INSUFFICIENT_ORDERBOOK_LIQUIDITY",
                        liquidity
                    )

                    results.append(result)

                    print(
                        f"{account_id} | NO TRADE | "
                        "Insufficient liquidity"
                    )

                    continue

                # Database rechecks account risk
                # and records the simulated purchase.

                result = self.db.execute_signal(
                    signal["signal_id"],
                    quote,
                    account_id,
                    self.utc_now()
                )

                results.append(result)

                if result.get(
                    "paper_trade_recorded"
                ) is True:

                    self.positions_opened += 1

                    self.db.log_event(
                        "PAPER_POSITION_OPENED",
                        "Simulated purchase recorded.",
                        {
                            "trade": result,
                            "liquidity": liquidity,
                            "orderbook_received_at": (
                                book["received_at"]
                            )
                        }
                    )

                    self.display_trade(result)

                else:

                    print(
                        f"{account_id} | NO TRADE | "
                        f"{result['reason']}"
                    )

        return results

    # =========================================
    # 8. OFFICIAL SETTLEMENT VERIFICATION
    # =========================================

    def get_official_outcome(self, ticker):

        market = self.client.get_market(ticker)

        if market.get("ticker") != ticker:

            raise RuntimeError(
                "Settlement ticker mismatch."
            )

        status = str(
            market.get("status", "")
        ).lower()

        result = str(
            market.get("result", "")
        ).upper()

        if status not in self.FINAL_STATUSES:
            return None

        if result not in ("YES", "NO"):
            return None

        return {
            "ticker": ticker,
            "outcome": result,
            "market_status": status,
            "received_at": (
                self.utc_now().isoformat()
            ),
            "source": "Kalshi market API"
        }

    def verify_existing_outcomes(
        self,
        ticker,
        outcome
    ):

        with self.db.reader() as connection:

            rows = connection.execute("""
                SELECT DISTINCT outcome
                FROM trades
                WHERE ticker = ?
                  AND status = 'SETTLED'
            """, (ticker,)).fetchall()

        if any(
            row["outcome"] != outcome
            for row in rows
        ):

            raise RuntimeError(
                "Conflicting official settlement outcome."
            )

    def settle_open_positions(self):

        now = self.utc_now()

        expired = {}

        for trade in self.db.get_open_trades():

            end = self.parse_time(
                trade["contract_end"]
            )

            if now >= end:

                expired.setdefault(
                    trade["ticker"],
                    []
                ).append(trade)

        results = []

        for ticker, trades in expired.items():

            official = self.get_official_outcome(
                ticker
            )

            if official is None:
                continue

            outcome = official["outcome"]

            self.verify_existing_outcomes(
                ticker,
                outcome
            )

            self.db.log_event(
                "OFFICIAL_SETTLEMENT",
                "Kalshi finalized contract outcome.",
                official
            )

            # All accounts holding the same ticker
            # receive the same official outcome.

            for trade in trades:

                result = self.db.settle_trade(
                    trade["trade_id"],
                    outcome,
                    self.utc_now()
                )

                if result["settled"]:

                    self.positions_settled += 1

                    self.db.log_event(
                        "PAPER_POSITION_SETTLED",
                        "Paper settlement recorded.",
                        result
                    )

                    self.display_settlement(result)

                    results.append(result)

        return results

    # =========================================
    # 9. DISPLAY
    # =========================================

    @staticmethod
    def display_trade(trade):

        print("\n" + "=" * 65)
        print("PAPER POSITION OPENED")
        print("=" * 65)

        print(f"Account: {trade['strategy']}")
        print(f"Ticker: {trade['ticker']}")
        print(f"Side: {trade['side']}")
        print(f"Quantity: {trade['quantity']}")

        print(
            f"Entry price: "
            f"${trade['entry_price']:.4f}"
        )

        print(f"Fee: ${trade['fee']:.2f}")
        print(f"Total cost: ${trade['cost']:.4f}")

        print(
            f"Expected edge: "
            f"${trade['net_edge']:.4f}"
        )

        print(
            f"Expected profit: "
            f"${trade['expected_profit']:.4f}"
        )

        print(
            f"Available cash: "
            f"${trade['available_cash_after']:.4f}"
        )

        print("Actual order placed: False")

    @staticmethod
    def display_settlement(result):

        print("\n" + "=" * 65)
        print("PAPER POSITION SETTLED")
        print("=" * 65)

        print(f"Account: {result['account_id']}")
        print(f"Ticker: {result['ticker']}")
        print(f"Official outcome: {result['outcome']}")

        print(
            f"Result: "
            f"{'WIN' if result['won'] else 'LOSS'}"
        )

        print(f"Payout: ${result['payout']:.2f}")
        print(f"Profit: ${result['profit']:+.4f}")

        print(
            f"New balance: "
            f"${result['balance_after']:.4f}"
        )

    # =========================================
    # 10. SINGLE EXECUTION CYCLE
    # =========================================

    def refresh(self, prediction=None):

        self.settle_open_positions()

        self.db.expire_signals()

        if prediction is not None:

            # Process existing pending signals first.
            self.execute_pending(prediction)

            # Then consider the current observation.
            self.process_prediction(prediction)

        audit = self.db.audit()

        if not audit["passed"]:

            raise RuntimeError(
                "Financial reconciliation failed."
            )

        self.save_status(
            "RUNNING",
            ready=True
        )

    # =========================================
    # 11. STANDALONE FILE-BASED MONITOR
    # =========================================

    def run(self):

        prediction_path = Path(
            "data/live/predictions/prediction_status.json"
        )

        print("=" * 65)
        print("ETH KALSHI BOT - PAPER EXECUTION")
        print("=" * 65)

        print("Mode: PAPER")
        print("Real-money orders: DISABLED")
        print("Strategies: B1, B2, B3")
        print(f"Prediction source: {prediction_path}")
        print("Press Ctrl+C to stop.")

        self.save_status("STARTING")

        try:

            while True:

                started = time.monotonic()

                try:

                    prediction = None

                    if prediction_path.exists():

                        prediction = self.read_json(
                            prediction_path
                        )

                    self.refresh(prediction)

                except Exception as error:

                    self.logger.exception(
                        "Paper execution cycle failed."
                    )

                    print(
                        f"EXECUTION ERROR: {error}"
                    )

                    self.save_status(
                        f"ERROR: {error}"
                    )

                elapsed = (
                    time.monotonic() - started
                )

                time.sleep(
                    max(
                        0.5,
                        self.REFRESH_SECONDS - elapsed
                    )
                )

        except KeyboardInterrupt:

            print("\nStopping paper execution.")

        finally:

            self.save_status("STOPPED")

            self.client.session.close()

            print("=" * 65)
            print(
                f"Signals created: "
                f"{self.signals_created}"
            )

            print(
                f"Positions opened: "
                f"{self.positions_opened}"
            )

            print(
                f"Positions settled: "
                f"{self.positions_settled}"
            )

            print("Live trading enabled: False")

    # =========================================
    # 12. OFFLINE VALIDATION
    # =========================================

    @classmethod
    def self_test(cls):

        print("=" * 65)
        print("PAPER EXECUTION - OFFLINE TESTS")
        print("=" * 65)

        results = []

        def check(name, condition):

            passed = bool(condition)
            results.append(passed)

            print(
                f"{'PASS' if passed else 'FAIL'}"
                f" | {name}"
            )

        with tempfile.TemporaryDirectory() as folder:

            db = TradingDatabase(
                Path(folder) / "execution_test.db"
            )

            engine = cls(database=db)

            sample = {
                "orderbook_fp": {
                    "yes_dollars": [
                        ["0.9720", "510.00"],
                        ["0.9800", "810.41"],
                        ["0.9810", "70.61"]
                    ],
                    "no_dollars": [
                        ["0.0160", "110.00"],
                        ["0.0170", "468.92"],
                        ["0.0180", "386.00"]
                    ]
                }
            }

            book = engine.parse_orderbook(sample)

            check(
                "Fixed-point order book parsed",
                bool(book)
            )

            check(
                "Best YES bid",
                math.isclose(
                    book["yes_bid"], 0.981
                )
            )

            check(
                "Best NO bid",
                math.isclose(
                    book["no_bid"], 0.018
                )
            )

            check(
                "Implied YES ask",
                math.isclose(
                    book["yes_ask"], 0.982
                )
            )

            check(
                "Implied NO ask",
                math.isclose(
                    book["no_ask"], 0.019
                )
            )

            check(
                "Sub-cent spread preserved",
                math.isclose(
                    book["spread"], 0.001
                )
            )

            yes = engine.check_liquidity(
                book, "YES", 0.982, 1
            )

            check(
                "YES liquidity available",
                yes["sufficient"]
            )

            check(
                "YES quantity correctly mapped",
                math.isclose(
                    yes["available_quantity"],
                    386.00
                )
            )

            no = engine.check_liquidity(
                book, "NO", 0.019, 1
            )

            check(
                "NO liquidity available",
                no["sufficient"]
            )

            check(
                "Fractional quantity preserved",
                math.isclose(
                    no["available_quantity"],
                    70.61
                )
            )

            check(
                "Insufficient liquidity rejected",
                not engine.check_liquidity(
                    book, "NO", 0.019, 71
                )["sufficient"]
            )

            check(
                "Price limit enforced",
                not engine.check_liquidity(
                    book, "NO", 0.018, 1
                )["sufficient"]
            )

            check(
                "Multiple price levels aggregated",
                math.isclose(
                    engine.check_liquidity(
                        book, "NO", 0.020, 1
                    )["available_quantity"],
                    881.02
                )
            )

            try:

                engine.parse_orderbook({
                    "orderbook_fp": {
                        "yes_dollars": [],
                        "no_dollars": []
                    }
                })

                blocked = False

            except ValueError:
                blocked = True

            check(
                "Empty order book rejected",
                blocked
            )

            try:

                engine.parse_orderbook({
                    "orderbook_fp": {
                        "yes_dollars": [
                            ["0.80", "10"]
                        ],
                        "no_dollars": [
                            ["0.40", "10"]
                        ]
                    }
                })

                blocked = False

            except ValueError:
                blocked = True

            check(
                "Crossed order book rejected",
                blocked
            )

            try:

                engine.normalize_levels([
                    ["0.50", "-10"]
                ])

                blocked = False

            except ValueError:
                blocked = True

            check(
                "Negative liquidity rejected",
                blocked
            )

            try:

                engine.normalize_levels([
                    ["NaN", "10"]
                ])

                blocked = False

            except ValueError:
                blocked = True

            check(
                "Invalid price rejected",
                blocked
            )

            # Mock market responses without
            # accessing the actual exchange.

            original_get_market = (
                engine.client.get_market
            )

            ticker = "KXETH15M-TEST"

            engine.client.get_market = lambda _: {
                "ticker": ticker,
                "status": "finalized",
                "result": "yes"
            }

            official = engine.get_official_outcome(
                ticker
            )

            check(
                "Finalized YES outcome accepted",
                official["outcome"] == "YES"
            )

            engine.client.get_market = lambda _: {
                "ticker": ticker,
                "status": "finalized",
                "result": "no"
            }

            check(
                "Finalized NO outcome accepted",
                engine.get_official_outcome(
                    ticker
                )["outcome"] == "NO"
            )

            engine.client.get_market = lambda _: {
                "ticker": ticker,
                "status": "active",
                "result": ""
            }

            check(
                "Unsettled contract ignored",
                engine.get_official_outcome(
                    ticker
                ) is None
            )

            engine.client.get_market = lambda _: {
                "ticker": ticker,
                "status": "finalized",
                "result": ""
            }

            check(
                "Missing settlement outcome rejected",
                engine.get_official_outcome(
                    ticker
                ) is None
            )

            engine.client.get_market = lambda _: {
                "ticker": "WRONG-TICKER",
                "status": "finalized",
                "result": "yes"
            }

            try:

                engine.get_official_outcome(
                    ticker
                )

                blocked = False

            except RuntimeError:
                blocked = True

            check(
                "Wrong settlement ticker rejected",
                blocked
            )

            engine.client.get_market = (
                original_get_market
            )

            check(
                "Database reconciliation passed",
                db.audit()["passed"]
            )

            check(
                "No test positions opened",
                len(db.get_open_trades()) == 0
            )

            check(
                "Test balances unchanged",
                all(
                    account["balance"] == 15.00
                    for account in db.get_accounts()
                )
            )

            engine.client.session.close()

        passed = sum(results)
        failed = len(results) - passed

        print("\nPAPER EXECUTION TEST SUMMARY")
        print("=" * 65)

        print(f"Total tests: {len(results)}")
        print(f"Passed: {passed}")
        print(f"Failed: {failed}")
        print("Production database untouched: True")
        print("Live trading enabled: False")

        if failed:

            raise RuntimeError(
                "Paper execution validation failed."
            )

        print("Paper execution ready: True")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="ETH Kalshi paper execution engine"
    )

    parser.add_argument(
        "--test",
        action="store_true",
        help="Run isolated offline tests"
    )

    args = parser.parse_args()

    if args.test:

        PaperExecution.self_test()

    else:

        engine = PaperExecution()
        engine.run()
