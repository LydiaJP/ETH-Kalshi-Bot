
import argparse
from src.reliable_io import atomic_json
from src.stream_execution import read_book
import json
import time
import hashlib

from pathlib import Path
from datetime import datetime, timezone
from decimal import Decimal
from uuid import uuid4

from src.fractional_transactions import FractionalTransactions
from src.fractional_capital_sizer import FractionalCapitalSizer
from src.realtime_opportunities import RealtimeOpportunities
from src.realtime_evaluation import RealtimeEvaluation
from src.market_price_validator import MarketPriceValidator


class RealtimePortfolios:

    ROOT = Path("data/realtime_portfolios")

    CAPITALS = [
        Decimal("2.533"),
        Decimal("17.0232"),
    ]

    TARGET = Decimal("100")
    INTERVAL = 2
    SETTLEMENT_INTERVAL = 30

    def __init__(self):

        self.ROOT.mkdir(parents=True, exist_ok=True)

        self.db = FractionalTransactions(
            self.ROOT / "portfolios.db"
        )

        self.sizer = FractionalCapitalSizer()
        self.opportunities = RealtimeOpportunities()
        self.evaluator = RealtimeEvaluation()

        self.last_settlement_check = 0
        self.last_key = None

    @staticmethod
    def now():
        return datetime.now(timezone.utc)

    @staticmethod
    def decimal(value):
        result = Decimal(str(value))

        if not result.is_finite():
            raise ValueError("Invalid numeric value")

        return result

    @staticmethod
    def account_id(model, capital):
        return f"V5:{model}:{capital}"

    @staticmethod
    def position_id(account_id, ticker):

        value = f"{account_id}:{ticker}"

        return hashlib.sha256(
            value.encode()
        ).hexdigest()

    def get_positions(self, account_id=None):

        with self.db.transaction() as connection:

            sql = "SELECT * FROM fractional_positions"

            if account_id is None:
                rows = connection.execute(sql).fetchall()
            else:
                rows = connection.execute(
                    sql + " WHERE account_id=?",
                    (account_id,),
                ).fetchall()

            return [dict(row) for row in rows]

    def get_accounts(self):

        with self.db.transaction() as connection:

            rows = connection.execute(
                "SELECT * FROM fractional_accounts"
            ).fetchall()

            return [dict(row) for row in rows]

    def daily_profit(self, account_id):

        today = self.now().date().isoformat()

        with self.db.transaction() as connection:

            rows = connection.execute(
                """
                SELECT realized_profit
                FROM fractional_ledger
                WHERE account_id=?
                AND substr(created_at, 1, 10)=?
                """,
                (account_id, today),
            ).fetchall()

        return sum(
            (self.decimal(row[0]) for row in rows),
            Decimal(0),
        )

    def limits(self, account):

        starting = self.decimal(
            account["starting_cash"]
        )

        cash = self.decimal(
            account["available_cash"]
        )

        daily_limit = min(
            Decimal("3"),
            starting * Decimal("0.20"),
        )

        total_limit = min(
            Decimal("5"),
            starting / Decimal("3"),
        )

        floor = starting - total_limit

        daily_pnl = self.daily_profit(
            account["account_id"]
        )

        daily_remaining = max(
            Decimal(0),
            min(
                daily_limit,
                daily_limit + daily_pnl,
            ),
        )

        total_remaining = max(
            Decimal(0),
            cash - floor,
        )

        return daily_remaining, total_remaining

    def settle_positions(self):

        positions = [
            row for row in self.get_positions()
            if row["status"] == "OPEN"
        ]

        outcomes = {}

        for position in positions:

            ticker = position["ticker"]

            if ticker not in outcomes:

                market = self.evaluator.client.get_market(
                    ticker
                )

                if market.get("ticker") != ticker:
                    continue

                if market.get("status") not in (
                    "finalized",
                    "settled",
                ):
                    continue

                outcome = str(
                    market.get("result", "")
                ).upper()

                if outcome not in ("YES", "NO"):
                    continue

                outcomes[ticker] = outcome

            result = self.db.settle(
                "settle:" + position["position_id"],
                position["position_id"],
                outcomes[ticker],
            )

            print(
                "SETTLED",
                position["account_id"],
                ticker,
                outcomes[ticker],
                "Profit:",
                result["realized_profit"],
            )

    def candidates(
        self,
        prediction,
        market,
        probability,
        account,
    ):

        cash = self.decimal(
            account["available_cash"]
        )

        daily, total = self.limits(account)

        results = []

        for side in ("YES", "NO"):

            p = (
                probability
                if side == "YES"
                else 1 - probability
            )

            ask = self.decimal(
                prediction[side.lower() + "_ask"]
            )

            price = ask + Decimal("0.01")

            if not MarketPriceValidator.validate(
                price,
                market,
            ):
                continue

            if not MarketPriceValidator.validate(
                1 - price,
                market,
            ):
                continue

            sizing = self.sizer.calculate(
                cash,
                p,
                price,
                daily,
                total,
            )

            if not sizing["approved"]:
                continue

            quantity = self.decimal(
                sizing["quantity"]
            )

            depth = sum(
                (
                    self.decimal(q)
                    for level, q in prediction[
                        side.lower() + "_asks"
                    ]
                    if self.decimal(level) <= price
                ),
                Decimal(0),
            )

            if depth < quantity:
                continue

            results.append({
                **sizing,
                "side": side,
                "available_depth": str(depth),
            })

        return sorted(
            results,
            key=lambda row: self.decimal(
                row["expected_profit"]
            ),
            reverse=True,
        )

    def process_prediction(self):

        prediction = self.opportunities.load_prediction()

        ticker = prediction["ticker"]

        key = (
            ticker,
            prediction["decision_time"],
        )

        if key == self.last_key:
            return 0

        market = self.evaluator.client.get_market(
            ticker
        )

        if (
            market.get("ticker") != ticker
            or market.get("status") != "active"
            or market.get("exchange_index") != 2
        ):
            return 0

        entries = 0

        for model, probability in (
            prediction["probabilities"].items()
        ):

            probability = self.decimal(probability)

            if not 0 <= probability <= 1:
                continue

            for capital in self.CAPITALS:

                account_id = self.account_id(
                    model,
                    capital,
                )

                self.db.initialize_account(
                    account_id,
                    capital,
                )

                positions = self.get_positions(
                    account_id
                )

                if any(
                    row["status"] == "OPEN"
                    or row["ticker"] == ticker
                    for row in positions
                ):
                    continue

                account = self.db.get_account(
                    account_id
                )

                choices = self.candidates(
                    prediction,
                    market,
                    probability,
                    account,
                )

                if not choices:
                    continue

                # Reject superseded or stale observations.

                current = (
                    self.opportunities.load_prediction()
                )

                if (
                    current["ticker"] != ticker
                    or current["decision_time"]
                    != prediction["decision_time"]
                ):
                    return entries

                choice = choices[0]

                # Confirm current executable depth.
                book = read_book(
                    ticker,
                    prediction["contract_end"],
                )

                side = choice["side"].lower()
                limit = self.decimal(choice["price"])
                quantity = self.decimal(
                    choice["quantity"]
                )

                current_ask = self.decimal(
                    book[side + "_ask"]
                )

                if current_ask > limit:
                    continue

                current_depth = sum(
                    (
                        self.decimal(q)
                        for p, q in book[side + "_asks"]
                        if self.decimal(p) <= limit
                    ),
                    Decimal(0),
                )

                if current_depth < quantity:
                    continue

                # Recheck freshness after book validation.
                current = self.opportunities.load_prediction()

                if (
                    current["ticker"] != ticker
                    or current["decision_time"]
                    != prediction["decision_time"]
                ):
                    return entries


                position_id = self.position_id(
                    account_id,
                    ticker,
                )

                result = self.db.purchase(
                    "buy:" + position_id,
                    account_id,
                    position_id,
                    ticker,
                    choice["side"],
                    choice["quantity"],
                    choice["price"],
                    choice["estimated_fee"],
                )

                entries += 1

                print(
                    "SIMULATED ENTRY",
                    account_id,
                    choice["side"],
                    "Quantity:",
                    choice["quantity"],
                    "Cost:",
                    result["cost"],
                    "Remaining:",
                    result["balance"],
                )

        self.last_key = key

        return entries

    def portfolio_summary(self):

        report = []

        for account in self.get_accounts():

            account_id = account["account_id"]

            starting = self.decimal(
                account["starting_cash"]
            )

            cash = self.decimal(
                account["available_cash"]
            )

            profit = self.decimal(
                account["realized_profit"]
            )

            positions = self.get_positions(
                account_id
            )

            closed = [
                row for row in positions
                if row["status"] == "CLOSED"
            ]

            opened = [
                row for row in positions
                if row["status"] == "OPEN"
            ]

            wins = sum(
                self.decimal(row["realized_profit"]) > 0
                for row in closed
            )

            reserved = sum(
                (
                    self.decimal(
                        row["remaining_cost_basis"]
                    )
                    for row in opened
                ),
                Decimal(0),
            )

            reconciliation = self.db.reconcile(
                account_id
            )

            report.append({
                "account_id": account_id,
                "starting_balance": str(starting),
                "available_cash": str(cash),
                "reserved_capital": str(reserved),
                "equity_at_cost": str(cash + reserved),
                "realized_profit": str(profit),
                "return_pct": float(
                    profit / starting * 100
                ),
                "closed_trades": len(closed),
                "open_positions": len(opened),
                "wins": wins,
                "win_rate": (
                    wins / len(closed)
                    if closed else None
                ),
                "target_balance": str(self.TARGET),
                "target_progress_pct": float(
                    cash / self.TARGET * 100
                ),
                "target_reached_now": (
                    cash >= self.TARGET
                ),
                "compound_profits": True,
                "stop_at_target": False,
                "reconciled": reconciliation[
                    "reconciled"
                ],
            })

        return report

    def publish(self, status="RUNNING", error=None):

        portfolios = self.portfolio_summary()

        payload = {
            "timestamp": self.now().isoformat(),
            "status": status,
            "error": error,
            "portfolios": portfolios,
            "portfolio_count": len(portfolios),
            "closed_trades": sum(
                row["closed_trades"]
                for row in portfolios
            ),
            "open_positions": sum(
                row["open_positions"]
                for row in portfolios
            ),
            "all_reconciled": all(
                row["reconciled"]
                for row in portfolios
            ),
            "mode": "research_only",
            "profitability_verified": False,
            "live_trading_enabled": False,
            "order_placed": False,
        }

        path = self.ROOT / "status.json"

        atomic_json(path, payload)

        return payload

    def run(self, seconds=0):

        started = time.monotonic()
        cycles = 0
        entries = 0
        blocked = 0

        print("=" * 60)
        print("V5 COMPOUNDED FORWARD PORTFOLIOS")
        print("Mode: RESEARCH ONLY")
        print("Real-money trading: DISABLED")
        print("=" * 60)

        try:

            while (
                seconds == 0
                or time.monotonic() - started < seconds
            ):

                try:

                    if (
                        time.monotonic()
                        - self.last_settlement_check
                        >= self.SETTLEMENT_INTERVAL
                    ):

                        self.settle_positions()

                        self.last_settlement_check = (
                            time.monotonic()
                        )

                    entries += self.process_prediction()

                    status = self.publish()

                    cycles += 1

                    print(
                        "Portfolios:",
                        status["portfolio_count"],
                        "| Open:",
                        status["open_positions"],
                        "| Closed:",
                        status["closed_trades"],
                        "| Reconciled:",
                        status["all_reconciled"],
                    )

                except Exception as error:

                    blocked += 1

                    print("WAIT:", error)

                    self.publish(
                        status="WAIT",
                        error=str(error),
                    )

                time.sleep(self.INTERVAL)

        except KeyboardInterrupt:
            pass

        finally:

            self.publish(status="STOPPED")
            self.evaluator.client.session.close()

            print("\n=== PORTFOLIO SUMMARY ===")
            print("Successful cycles:", cycles)
            print("Simulated entries:", entries)
            print("Blocked cycles:", blocked)
            print("Real orders placed: 0")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--seconds",
        type=int,
        default=0,
    )

    args = parser.parse_args()

    import msvcrt

    root = Path("data/realtime_portfolios")
    root.mkdir(parents=True, exist_ok=True)

    lock_path = root / "worker.lock"

    with lock_path.open("a+b") as lock:

        lock.seek(0, 2)

        if lock.tell() == 0:
            lock.write(b"0")
            lock.flush()

        lock.seek(0)

        try:
            msvcrt.locking(
                lock.fileno(),
                msvcrt.LK_NBLCK,
                1,
            )
        except OSError:
            raise SystemExit(
                "Another V5 portfolio worker is running."
            )

        try:
            RealtimePortfolios().run(args.seconds)
        finally:
            lock.seek(0)
            msvcrt.locking(
                lock.fileno(),
                msvcrt.LK_UNLCK,
                1,
            )
