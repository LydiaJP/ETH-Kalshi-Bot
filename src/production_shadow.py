import json
import time
import sqlite3
import msvcrt
from pathlib import Path
from decimal import Decimal, ROUND_CEILING
from datetime import datetime, timezone
from uuid import uuid4
from contextlib import closing

from src.adaptive_ai import load_prediction
from src.stream_execution import read_book
from src.live_capital import LiveCapitalVerifier
from src.fractional_capital_sizer import FractionalCapitalSizer
from src.fractional_order_builder import FractionalOrderBuilder
from src.fractional_transactions import FractionalTransactions
from src.market_price_validator import MarketPriceValidator
from src.kalshi_client import KalshiClient
from src.trading_control import TradingControl


class ProductionShadowWorker:
    ROOT = Path("data/live/production_shadow")
    DB_PATH = ROOT / "portfolio.db"
    ACCOUNT = "B6_V2"
    INTERVAL = 2
    SLIPPAGE = Decimal("0.01")
    EXIT_EDGE = Decimal("0.03")
    STOP_LOSS_FRACTION = Decimal("0.50")
    FEE_RATE = Decimal("0.07")
    MINIMUM_HOLD = 30
    MAX_PREDICTION_AGE = 30
    MAX_OBSERVATION_AGE = 60
    MAX_BOOK_AGE = 2

    def __init__(self):
        self.ROOT.mkdir(parents=True, exist_ok=True)
        self.control = TradingControl()
        self.capital = LiveCapitalVerifier()
        self.client = KalshiClient()
        self.accounting = FractionalTransactions(self.DB_PATH)

        try:
            self.accounting.get_account(self.ACCOUNT)
        except ValueError:
            capital = self.capital.verify()
            self.accounting.initialize_account(
                self.ACCOUNT,
                capital["exchange_available_cash"],
            )

    @staticmethod
    def now():
        return datetime.now(timezone.utc)

    @staticmethod
    def parse_time(value):
        result = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if result.tzinfo is None:
            raise ValueError("Timezone required")
        return result.astimezone(timezone.utc)

    @staticmethod
    def decimal(value):
        result = Decimal(str(value))
        if not result.is_finite():
            raise ValueError("Invalid decimal")
        return result

    def fee(self, quantity, price):
        return (self.FEE_RATE * quantity * price * (1 - price)).quantize(
            Decimal("0.01"),
            rounding=ROUND_CEILING,
        )

    def query(self, sql, parameters=()):
        with closing(sqlite3.connect(self.DB_PATH)) as connection:
            connection.row_factory = sqlite3.Row
            return [dict(row) for row in connection.execute(sql, parameters)]

    def open_position(self):
        rows = self.query(
            """
            SELECT *
            FROM fractional_positions
            WHERE account_id = ? AND status = 'OPEN'
            """,
            (self.ACCOUNT,),
        )
        if len(rows) > 1:
            raise RuntimeError("Multiple open positions")
        return rows[0] if rows else None

    def traded_contract(self, ticker):
        return bool(
            self.query(
                """
                SELECT position_id
                FROM fractional_positions
                WHERE account_id = ? AND ticker = ?
                """,
                (self.ACCOUNT, ticker),
            )
        )

    def portfolio(self):
        account = self.accounting.get_account(self.ACCOUNT)

        starting = self.decimal(account["starting_cash"])
        cash = self.decimal(account["available_cash"])
        realized = self.decimal(account["realized_profit"])

        position = self.open_position()

        basis = (
            self.decimal(position["remaining_cost_basis"]) if position else Decimal("0")
        )

        today = self.now().date().isoformat()

        ledger = self.query(
            """
            SELECT realized_profit
            FROM fractional_ledger
            WHERE account_id = ?
            AND date(created_at) = ?
            """,
            (self.ACCOUNT, today),
        )

        daily_pnl = sum(
            (self.decimal(row["realized_profit"]) for row in ledger),
            Decimal("0"),
        )

        daily_limit = min(
            Decimal("3"),
            starting * Decimal("0.20"),
        )

        total_limit = min(
            Decimal("5"),
            starting / Decimal("3"),
        )

        minimum_balance = starting - total_limit

        daily_remaining = max(
            Decimal("0"),
            min(daily_limit, daily_limit + daily_pnl) - basis,
        )

        total_remaining = max(
            Decimal("0"),
            cash - minimum_balance,
        )

        return {
            "account_id": self.ACCOUNT,
            "starting_balance": starting,
            "available_cash": cash,
            "reserved_capital": basis,
            "equity_at_cost": cash + basis,
            "realized_profit": realized,
            "daily_pnl": daily_pnl,
            "daily_remaining": daily_remaining,
            "total_remaining": total_remaining,
            "minimum_balance": minimum_balance,
            "open_position": position,
            "target_balance": Decimal("100"),
            "stop_at_target": False,
        }

    def publish(self, result):
        result.update(
            timestamp=self.now().isoformat(),
            mode="production_shadow",
            live_trading_enabled=False,
            order_placed=False,
            portfolio_id=self.ACCOUNT,
        )

        target = self.ROOT / "status.json"

        for attempt in range(6):
            temporary = self.ROOT / f"{uuid4().hex}.tmp"

            try:
                temporary.write_text(
                    json.dumps(result, indent=2, default=str),
                    encoding="utf-8",
                )
                temporary.replace(target)
                return result
            except PermissionError:
                if attempt == 5:
                    raise
                time.sleep(0.1 * (attempt + 1))
            finally:
                temporary.unlink(missing_ok=True)

    def record(self, event, payload):
        with (self.ROOT / "transactions.jsonl").open("a", encoding="utf-8") as file:
            file.write(
                json.dumps(
                    {
                        "timestamp": self.now().isoformat(),
                        "event": event,
                        "payload": payload,
                        "mode": "simulation",
                        "order_placed": False,
                    },
                    default=str,
                )
                + "\n"
            )

    def settle_position(self, position):
        ticker = position["ticker"]
        market = self.client.get_market(ticker)

        if market.get("ticker") != ticker:
            raise ValueError("Settlement ticker mismatch")

        if market.get("status") not in ("finalized", "settled"):
            return None

        outcome = str(market.get("result", "")).upper()

        if outcome not in ("YES", "NO"):
            return None

        result = self.accounting.settle(
            f"settlement:{position['position_id']}",
            position["position_id"],
            outcome,
        )

        self.record("SIMULATED_SETTLEMENT", result)
        return result

    def valid_prediction(self, prediction):
        if prediction is None:
            return False, "PREDICTION_UNAVAILABLE"

        if (
            prediction.get("ready") is not True
            or prediction.get("prediction_parity_passed") is not True
            or prediction.get("mode") != "paper"
            or prediction.get("live_trading_enabled") is not False
        ):
            return False, "UNSAFE_PREDICTION"

        for key in (
            "probability_combined",
            "probability_raw_market",
        ):
            probability = self.decimal(prediction[key])

            if not 0 <= probability <= 1:
                return False, "INVALID_PROBABILITY"

        now = self.now()
        generated = self.parse_time(prediction["timestamp"])
        decision = self.parse_time(prediction["decision_time"])
        end = self.parse_time(prediction["contract_end"])

        if not decision <= generated <= now:
            return False, "INVALID_PREDICTION_TIME"

        if (now - generated).total_seconds() > self.MAX_PREDICTION_AGE:
            return False, "STALE_PREDICTION"

        if (now - decision).total_seconds() > self.MAX_OBSERVATION_AGE:
            return False, "STALE_OBSERVATION"

        if now >= end:
            return False, "CONTRACT_EXPIRED"

        return True, "READY"

    def validated_book(self, prediction):
        valid, reason = self.valid_prediction(prediction)

        if not valid:
            raise RuntimeError(reason)

        book = read_book(
            prediction["ticker"],
            prediction["contract_end"],
        )

        if book.get("ticker") != prediction["ticker"]:
            raise RuntimeError("ORDERBOOK_TICKER_MISMATCH")

        received = self.parse_time(book["received_at"])
        now = self.now()

        age = (now - received).total_seconds()

        if not 0 <= age <= self.MAX_BOOK_AGE:
            raise RuntimeError("STALE_ORDERBOOK")

        valid, reason = self.valid_prediction(prediction)

        if not valid:
            raise RuntimeError(reason)

        return book

    def exit_position(self, position, prediction, book, market):
        if market.get("can_close_early") is not True:
            return None

        held = (self.now() - self.parse_time(position["opened_at"])).total_seconds()

        if held < self.MINIMUM_HOLD:
            return None

        side = position["side"]
        quantity = self.decimal(position["quantity"])

        combined = self.decimal(prediction["probability_combined"])

        raw = self.decimal(prediction["probability_raw_market"])

        probability = Decimal("0.40") * combined + Decimal("0.60") * raw

        if side == "NO":
            probability = 1 - probability

        bid = self.decimal(book[side.lower() + "_bid"])

        price = bid - self.SLIPPAGE

        if not 0 < price < 1:
            return None

        if not MarketPriceValidator.validate(price, market):
            return None

        opposite = "no" if side == "YES" else "yes"

        depth = sum(
            (
                self.decimal(size)
                for ask, size in book[opposite + "_asks"]
                if 1 - self.decimal(ask) >= price
            ),
            Decimal("0"),
        )

        if depth < quantity:
            return None

        fee = self.fee(quantity, price)
        proceeds = quantity * price - fee

        if proceeds < 0:
            return None

        hold_value = quantity * probability
        exit_edge = (proceeds - hold_value) / quantity

        if exit_edge < self.EXIT_EDGE:
            return None

        FractionalOrderBuilder.build(
            position["ticker"],
            side,
            "SELL",
            quantity,
            price,
            f"exit:{position['position_id']}",
            market,
        )

        fresh_book = self.validated_book(prediction)

        fresh_depth = sum(
            (
                self.decimal(size)
                for ask, size in fresh_book[opposite + "_asks"]
                if 1 - self.decimal(ask) >= price
            ),
            Decimal("0"),
        )

        if fresh_depth < quantity:
            return None

        valid, _ = self.valid_prediction(prediction)

        if not valid:
            return None

        result = self.accounting.sell(
            f"sale:{position['position_id']}",
            position["position_id"],
            quantity,
            price,
            fee,
        )

        self.record("SIMULATED_EARLY_EXIT", result)
        return result


    def protective_exit(self, position):
        ticker = position["ticker"]
        market = self.client.get_market(ticker)

        if (
            market.get("ticker") != ticker
            or market.get("exchange_index") != 2
            or market.get("status") != "active"
            or market.get("can_close_early") is not True
        ):
            return None

        end = self.parse_time(market["close_time"])
        side = position["side"]
        quantity = self.decimal(position["quantity"])
        cost = self.decimal(position["remaining_cost_basis"])

        if side not in ("YES", "NO"):
            return None

        if quantity <= 0 or cost <= 0:
            return None

        if self.now() >= end:
            return None

        opposite = "no" if side == "YES" else "yes"

        def quote():
            book = read_book(ticker, end.isoformat())

            if book["ticker"] != ticker:
                return None

            age = (
                self.now()
                - self.parse_time(book["received_at"])
            ).total_seconds()

            if not 0 <= age <= self.MAX_BOOK_AGE:
                return None

            price = (
                self.decimal(book[side.lower() + "_bid"])
                - self.SLIPPAGE
            )

            if not 0 < price < 1:
                return None

            if not MarketPriceValidator.validate(price, market):
                return None

            depth = Decimal("0")

            for ask, size in book[opposite + "_asks"]:
                ask = self.decimal(ask)
                size = self.decimal(size)

                if not 0 < ask < 1 or size < 0:
                    return None

                if 1 - ask >= price:
                    depth += size

            sell_quantity = min(quantity, depth)
            sell_quantity = (
                sell_quantity // Decimal("0.01")
            ) * Decimal("0.01")

            if sell_quantity <= 0:
                return None

            fee = self.fee(sell_quantity, price)
            proceeds = sell_quantity * price - fee
            allocated_cost = cost * sell_quantity / quantity

            if proceeds <= 0:
                return None

            threshold = allocated_cost * (
                1 - self.STOP_LOSS_FRACTION
            )

            if proceeds > threshold:
                return None

            return sell_quantity, price, fee

        if quote() is None:
            return None

        fresh = quote()

        if fresh is None or self.now() >= end:
            return None

        sell_quantity, price, fee = fresh

        event_id = (
            f"protective:{position['position_id']}:"
            f"{quantity}"
        )

        FractionalOrderBuilder.build(
            ticker,
            side,
            "SELL",
            sell_quantity,
            price,
            event_id,
            market,
        )

        result = self.accounting.sell(
            event_id,
            position["position_id"],
            sell_quantity,
            price,
            fee,
        )

        self.record("SIMULATED_STOP_LOSS", result)
        return result

    def evaluate(self):
        reconciliation = self.accounting.reconcile(self.ACCOUNT)

        if not reconciliation["reconciled"]:
            raise RuntimeError("Portfolio reconciliation failed")

        position = self.open_position()

        if position:
            settlement = self.settle_position(position)

            if settlement is not None:
                return self.publish(
                    {
                        "status": "READY",
                        "action": "SIMULATED_SETTLEMENT",
                        "transaction": settlement,
                        "portfolio": self.portfolio(),
                    }
                )

        if position:
            protective = self.protective_exit(position)

            if protective is not None:
                return self.publish({
                    "status": "READY",
                    "action": "SIMULATED_STOP_LOSS",
                    "transaction": protective,
                    "portfolio": self.portfolio(),
                })

        authorized, control_reason = self.control.authorize_entry()

        if not position and not authorized:
            return self.publish(
                {
                    "status": "PAUSED",
                    "action": "WAIT",
                    "reason": control_reason,
                    "portfolio": self.portfolio(),
                }
            )

        prediction = load_prediction()
        valid, reason = self.valid_prediction(prediction)

        if not valid:
            return self.publish(
                {
                    "status": "WAITING",
                    "reason": reason,
                    "portfolio": self.portfolio(),
                }
            )

        ticker = prediction["ticker"]
        end = self.parse_time(prediction["contract_end"])
        remaining = (end - self.now()).total_seconds()

        if position and position["ticker"] != ticker:
            return self.publish(
                {
                    "status": "WAITING",
                    "reason": "AWAITING_OFFICIAL_SETTLEMENT",
                    "portfolio": self.portfolio(),
                }
            )

        market = self.client.get_market(ticker)

        if (
            market.get("ticker") != ticker
            or market.get("exchange_index") != 2
            or market.get("status") != "active"
        ):
            return self.publish(
                {
                    "status": "BLOCKED",
                    "reason": "INVALID_MARKET",
                    "portfolio": self.portfolio(),
                }
            )

        book = self.validated_book(prediction)

        probability = self.decimal(prediction["probability_combined"])

        if not 0 <= probability <= 1:
            raise ValueError("Invalid probability")

        if position:
            result = self.exit_position(position, prediction, book, market)

            return self.publish(
                {
                    "status": "READY",
                    "ticker": ticker,
                    "action": ("SIMULATED_EARLY_EXIT" if result else "HOLD"),
                    "transaction": result,
                    "portfolio": self.portfolio(),
                }
            )

        if remaining <= 60:
            return self.publish(
                {
                    "status": "WAITING",
                    "reason": "ENTRY_WINDOW_CLOSED",
                    "portfolio": self.portfolio(),
                }
            )

        if self.traded_contract(ticker):
            return self.publish(
                {
                    "status": "READY",
                    "action": "WAIT",
                    "reason": "CONTRACT_ALREADY_TRADED",
                    "portfolio": self.portfolio(),
                }
            )

        capital = self.capital.verify()
        verified_cash = self.decimal(capital["exchange_available_cash"])

        portfolio = self.portfolio()
        cash = min(
            portfolio["available_cash"],
            verified_cash,
        )

        candidates = []
        diagnostics = []

        for side in ("YES", "NO"):
            p = probability if side == "YES" else 1 - probability

            live_ask = self.decimal(book[side.lower() + "_ask"])

            candle_ask = self.decimal(prediction[side.lower() + "_ask"]).quantize(
                Decimal("0.0001")
            )

            price = max(live_ask, candle_ask) + self.SLIPPAGE

            sizing = FractionalCapitalSizer.calculate(
                cash,
                p,
                price,
                portfolio["daily_remaining"],
                portfolio["total_remaining"],
            )

            diagnostic = {
                "side": side,
                "probability": p,
                "live_ask": live_ask,
                "candle_ask": candle_ask,
                "entry_price": price,
                "gross_edge": p - price,
                "sizing": sizing,
            }

            diagnostics.append(diagnostic)

            if not sizing["approved"]:
                diagnostic["decision"] = "SIZING_REJECTED"
                continue

            quantity = self.decimal(sizing["quantity"])

            depth = sum(
                (
                    self.decimal(size)
                    for level, size in book[side.lower() + "_asks"]
                    if self.decimal(level) <= price
                ),
                Decimal("0"),
            )

            diagnostic["available_depth"] = depth

            if depth < quantity:
                diagnostic["decision"] = "INSUFFICIENT_DEPTH"
                continue

            try:
                request = FractionalOrderBuilder.build(
                    ticker,
                    side,
                    "BUY",
                    quantity,
                    price,
                    f"B6:{ticker}:{side}",
                    market,
                )
            except ValueError as error:
                diagnostic["decision"] = "INVALID_ORDER"
                diagnostic["error"] = str(error)
                continue

            fee = self.fee(quantity, price)
            cost = quantity * price + fee
            expected_profit = quantity * p - cost

            if (
                cost > cash
                or cost > self.decimal(sizing["budget"])
                or cost > portfolio["daily_remaining"]
                or cost > portfolio["total_remaining"]
                or expected_profit / quantity < Decimal("0.075")
            ):
                diagnostic["decision"] = "FINAL_RISK_REJECTED"
                continue

            diagnostic["decision"] = "APPROVED"

            candidates.append(
                {
                    "side": side,
                    "quantity": quantity,
                    "price": price,
                    "fee": fee,
                    "cost": cost,
                    "expected_profit": expected_profit,
                    "request": request,
                }
            )

        candidates.sort(
            key=lambda item: item["expected_profit"],
            reverse=True,
        )

        transaction = None
        best = candidates[0] if candidates else None

        if best:
            valid, reason = self.valid_prediction(prediction)

            if not valid or (end - self.now()).total_seconds() <= 60:
                return self.publish(
                    {
                        "status": "WAITING",
                        "reason": "ENTRY_REVALIDATION_FAILED",
                        "portfolio": self.portfolio(),
                    }
                )

            fresh_book = self.validated_book(prediction)

            side = best["side"]

            depth = sum(
                (
                    self.decimal(size)
                    for level, size in fresh_book[side.lower() + "_asks"]
                    if self.decimal(level) <= best["price"]
                ),
                Decimal("0"),
            )

            if depth >= best["quantity"]:
                position_id = f"B6:{ticker}"

                with self.control.entry_guard():
                    valid, reason = self.valid_prediction(prediction)

                    if not valid:
                        raise RuntimeError(reason)

                    if (end - self.now()).total_seconds() <= 60:
                        raise RuntimeError("ENTRY_WINDOW_CLOSED")

                    fresh_book = self.validated_book(prediction)

                    final_depth = sum(
                        (
                            self.decimal(size)
                            for level, size in fresh_book[side.lower() + "_asks"]
                            if self.decimal(level) <= best["price"]
                        ),
                        Decimal("0"),
                    )

                    if final_depth < best["quantity"]:
                        raise RuntimeError("INSUFFICIENT_FINAL_DEPTH")

                    if self.open_position():
                        raise RuntimeError("POSITION_ALREADY_OPEN")

                    if self.traded_contract(ticker):
                        raise RuntimeError("CONTRACT_ALREADY_TRADED")

                    valid, reason = self.valid_prediction(prediction)

                    if not valid:
                        raise RuntimeError(reason)

                    if (end - self.now()).total_seconds() <= 60:
                        raise RuntimeError("ENTRY_WINDOW_CLOSED")

                    latest_capital = self.capital.verify()

                    latest_cash = self.decimal(
                        latest_capital["exchange_available_cash"]
                    )

                    latest_portfolio = self.portfolio()

                    effective_cash = min(
                        latest_cash,
                        latest_portfolio["available_cash"],
                    )

                    maximum_cost = min(
                        effective_cash * Decimal("0.10"),
                        latest_portfolio["daily_remaining"],
                        latest_portfolio["total_remaining"],
                    )

                    if best["cost"] > maximum_cost:
                        raise RuntimeError(
                            "FINAL_CAPITAL_REVALIDATION_FAILED"
                        )

                    from src.demo_execution import DemoExecution

                    adapter = DemoExecution()
                    execution = adapter.execute(best["request"])

                    if (
                        execution["state"] != "DRY_RUN_VALIDATED"
                        or execution["environment"] != "demo"
                        or execution["order_placed"] is not False
                        or execution["submission_enabled"] is not False
                    ):
                        raise RuntimeError("EXECUTION_SAFETY_CHECK_FAILED")

                    self.record(
                        "DEMO_EXECUTION_VALIDATED",
                        execution,
                    )

                    transaction = self.accounting.purchase(
                        f"purchase:{position_id}",
                        self.ACCOUNT,
                        position_id,
                        ticker,
                        side,
                        best["quantity"],
                        best["price"],
                        best["fee"],
                    )

                self.record("SIMULATED_PURCHASE", transaction)

        return self.publish(
            {
                "status": "READY",
                "ticker": ticker,
                "decision_time": prediction["decision_time"],
                "seconds_remaining": remaining,
                "verified_exchange_cash": verified_cash,
                "probability_yes": probability,
                "probability_no": 1 - probability,
                "action": ("SIMULATED_PURCHASE" if transaction else "WAIT"),
                "best_candidate": best,
                "diagnostics": diagnostics,
                "transaction": transaction,
                "portfolio": self.portfolio(),
            }
        )

    def run(self):
        print("B6 FRACTIONAL SHADOW PORTFOLIO", flush=True)
        print("Real market data: ENABLED", flush=True)
        print("Simulated execution: ENABLED", flush=True)
        print("Real order submission: DISABLED", flush=True)

        try:
            while True:
                try:
                    result = self.evaluate()
                    print(
                        json.dumps(result, default=str),
                        flush=True,
                    )

                except Exception as error:
                    self.publish(
                        {
                            "status": "BLOCKED",
                            "reason": type(error).__name__,
                            "error": str(error),
                        }
                    )

                    print(f"BLOCKED: {error}", flush=True)

                time.sleep(self.INTERVAL)

        except KeyboardInterrupt:
            print("Shadow worker stopped.")

        finally:
            self.client.session.close()


def main():
    root = ProductionShadowWorker.ROOT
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
            print(
                "BLOCKED: Another B6 worker is running.",
                flush=True,
            )
            return

        try:
            ProductionShadowWorker().run()
        finally:
            lock.seek(0)
            msvcrt.locking(
                lock.fileno(),
                msvcrt.LK_UNLCK,
                1,
            )


if __name__ == "__main__":
    main()
