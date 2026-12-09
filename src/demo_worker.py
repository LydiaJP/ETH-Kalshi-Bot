import os
import re
from concurrent.futures import ThreadPoolExecutor
import time
from datetime import datetime, timedelta, timezone
from decimal import Decimal, ROUND_DOWN
from pathlib import Path
from uuid import uuid4

import requests

from src.demo_accounting import DemoAccounting, timestamp
from src.demo_client import DemoClient
from src.demo_execution import DemoExecution
from src.demo_policy import MAX_ALLOCATION, MIN_EDGE
from src.exchange_response import ExchangeResponse
from src.fractional_capital_sizer import FractionalCapitalSizer
from src.fractional_order_builder import FractionalOrderBuilder
from src.reliable_io import atomic_json, read_json, worker_lock
from src.trading_control import TradingControl

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/demo_execution"
PREDICTION = ROOT / "data/live/predictions/latest_prediction.json"
TICKER = re.compile(r"KXETH15M-[A-Z0-9-]+")


class DemoWorker:
    def __init__(self, client=None, data=DATA, prediction=PREDICTION, now=None):
        self.data = Path(data)
        self.prediction = Path(prediction)
        self.now = now or (lambda: datetime.now(timezone.utc))
        self.client = client if client is not None else DemoClient()
        self.execution = DemoExecution(self.client, self.data / "orders")
        self.control = TradingControl(self.data / "demo_control.db")
        self.last_account = {}
        self.account_started = None

    @staticmethod
    def armed():
        return os.getenv("KALSHI_DEMO_AUTOMATION") == "1"

    def publish(self, status, **values):
        if "ai_decision" in values:
            self.last_account["ai_decision"] = {**values.pop("ai_decision"), "timestamp": self.now().isoformat()}
        if "last_order" in values:
            self.last_account["last_order"] = values["last_order"]
        snapshot = {
            **self.last_account,
            "timestamp": self.now().isoformat(),
            "environment": "demo",
            "submission_enabled": False,
            "live_trading_enabled": False,
            "status": status,
            **values,
        }
        atomic_json(self.data / "worker_status.json", snapshot)
        return snapshot

    @staticmethod
    def fetch_market(client, ticker):
        if not TICKER.fullmatch(ticker):
            raise ValueError("INVALID_ETH_TICKER")
        market = client.get(f"/markets/{ticker}")["market"]
        if market["ticker"] != ticker or market["exchange_index"] != 2:
            raise ValueError("DEMO_MARKET_IDENTITY_MISMATCH")
        return market

    def market(self, ticker):
        return self.fetch_market(self.client, ticker)

    def book(self, ticker):
        return self.client.get(f"/markets/{ticker}/orderbook")["orderbook_fp"]

    @staticmethod
    def best_bid(book, side):
        prices = {}
        for price, depth in book[f"{side.lower()}_dollars"] or []:
            price = ExchangeResponse.number(price)
            depth = ExchangeResponse.number(depth)
            if not 0 < price < 1 or depth % Decimal("0.01") or price in prices:
                raise ValueError("INVALID_DEMO_BOOK_LEVEL")
            if depth:
                prices[price] = depth
        if not prices:
            return None
        price = max(prices)
        return price, prices[price]

    def balance(self):
        balance = self.client.get("/portfolio/balance", {"exchange_index": 2, "subaccount": 0})
        cash = ExchangeResponse.number(balance["balance_dollars"])
        if cash.quantize(Decimal("0.01"), rounding=ROUND_DOWN) != Decimal(balance["balance"]) / 100:
            raise ValueError("DEMO_BALANCE_MISMATCH")
        equity = balance.get("portfolio_value_dollars")
        if equity is not None:
            self.last_account["demo_equity"] = str(ExchangeResponse.number(equity))
        return cash

    def funding(self, since):
        fetch = self.execution.reconciliation.fetch
        observed = {}
        for endpoint, kind in (
            ("/portfolio/intra_exchange_instance_transfers", "exchange"),
            ("/portfolio/subaccounts/transfers", "subaccount"),
        ):
            for row in fetch(endpoint, "transfers", account_scoped=False):
                if not since < row["created_ts"] <= int(self.now().timestamp()):
                    continue
                if kind == "exchange":
                    if row["status"] != "complete":
                        continue
                    source = row["source"] == "event_contract" and row["source_exchange_shard"] == 2
                    target = row["destination"] == "event_contract" and row["destination_exchange_shard"] == 2
                    amount = ExchangeResponse.number(row["amount"])
                else:
                    if row["exchange_index"] != 2:
                        continue
                    source = row["from_subaccount"] == 0
                    target = row["to_subaccount"] == 0
                    amount = ExchangeResponse.number(row["amount_cents"]) / 100
                if source == target:
                    continue
                key = kind + ":" + row["transfer_id"]
                if key in observed:
                    raise ValueError("DUPLICATE_FUNDING_EVENT")
                observed[key] = str(amount if target else -amount)
        return observed.items()

    @staticmethod
    def get_fee_rate(client, market):
        series = client.get("/series/KXETH15M")["series"]
        if series.get("ticker") != "KXETH15M" or series.get("fee_type") not in (
            "quadratic", "quadratic_with_maker_fees", "quadratic_with_combo_maker_fees",
        ):
            raise ValueError("UNSUPPORTED_DEMO_FEE_SCHEDULE")
        multiplier = ExchangeResponse.number(market.get("fee_multiplier", series["fee_multiplier"]))
        if market.get("fee_type", series["fee_type"]) != series["fee_type"]:
            raise ValueError("UNSUPPORTED_DEMO_MARKET_FEE")
        return FractionalCapitalSizer.FEE_RATE * multiplier

    @staticmethod
    def fee_bound(quantity, curve_price, rate):
        # Each 0.01-contract fill can round its trading fee up by $0.000001
        # and its direct-member cash by $0.0001. Also reserve one legacy cent.
        return quantity * (rate * curve_price * (1 - curve_price) + Decimal("0.0101")) + Decimal("0.01")

    def evaluate(self):
        with worker_lock(self.execution.ROOT / "submission.lock"):
            return self.evaluate_locked()

    def evaluate_locked(self):
        records = self.execution.recover_orders()
        ledger = DemoAccounting(self.data, records, self.now())
        self.last_account.update(ledger.summary())
        self.last_account["reserved_capital"] = str(sum(
            Decimal(row["intent"].get("maximum_entry_cost") or (
                Decimal(row["request"]["count"]) * Decimal(row["intent"]["price"])
            ))
            for row in records
            if row["state"] not in ("FILLS_VERIFIED", "REJECTED") and row.get("intent", {}).get("action") == "BUY"
        ))
        unresolved = any(row["state"] not in ("FILLS_VERIFIED", "REJECTED") for row in records)

        self.last_account["positions_reconciled"] = False
        self.account_started = time.monotonic()
        fetch = self.execution.reconciliation.fetch
        positions = {}
        for row in fetch("/portfolio/positions", "market_positions", settlement_status="unsettled"):
            amount = Decimal(row["position_fp"])
            if not amount.is_finite() or amount % Decimal("0.01"):
                raise ValueError("INVALID_DEMO_POSITION_QTY")
            if amount:
                ticker = row["ticker"]
                if row["exchange_index"] != 2 or not TICKER.fullmatch(ticker) or ticker in positions:
                    return self.publish("BLOCKED", reason="UNMANAGED_EXCHANGE_POSITION")
                positions[ticker] = amount

        self.last_account["positions"] = [
            {"ticker": ticker, "side": "YES" if qty > 0 else "NO", "quantity": str(abs(qty))}
            for ticker, qty in positions.items()
        ]
        if unresolved:
            return self.publish("BLOCKED", reason="UNRESOLVED_ORDER")
        for ticker in list(ledger.positions):
            if ticker not in positions:
                settlements = fetch("/portfolio/settlements", "settlements", ticker)
                if len(settlements) == 1 and settlements[0]["ticker"] == ticker:
                    ledger.settle(settlements[0])
                else:
                    return self.publish("WAITING", reason="AWAITING_VERIFIED_SETTLEMENT")

        expected = {
            ticker: pos["quantity"] * (1 if pos["side"] == "YES" else -1)
            for ticker, pos in ledger.positions.items()
        }
        if positions != expected:
            return self.publish("BLOCKED", reason="POSITION_RECONCILIATION_MISMATCH")
        self.last_account["positions_reconciled"] = True
        if fetch("/portfolio/orders", "orders", status="resting"):
            return self.publish("BLOCKED", reason="RESTING_EXCHANGE_ORDER")

        cash = self.balance()
        self.last_account["unrealized_pnl"] = None if positions else "0"
        self.last_account["estimated_equity"] = None if positions else str(cash)
        capital = ledger.verify_capital(cash, self.funding)
        self.last_account.update(
            ledger.summary(), capital=capital, demo_cash=str(cash),
            account_verified_at=self.now().isoformat(),
        )

        state = self.control.status()
        if state["emergency_stop"]:
            return self.publish("EMERGENCY_STOP")
        if not self.armed():
            return self.publish("PAUSED", reason="AUTOMATION_GATE_DISABLED")
        if not capital["verified"]:
            return self.publish("BLOCKED", reason="DEMO_CASH_RECONCILIATION_MISMATCH")
        if ledger.positions:
            ticker, position = next(iter(ledger.positions.items()))
            return self.protect(ticker, position)
        if state["selected_mode"] != "demo" or not state["enabled"] or state["last_action"] != "DEMO_START":
            return self.publish("PAUSED")
        if ledger.entry_overruns:
            return self.publish("BLOCKED", reason="VERIFIED_ENTRY_COST_EXCEEDED_RESERVATION")
        return self.enter(ledger, cash, state["demo_risk"], state["updated_at"])

    def protect(self, ticker, position):
        market = self.market(ticker)
        if market["status"] != "active" or timestamp(market["close_time"]) <= self.now():
            return self.publish("WAITING", reason="AWAITING_SETTLEMENT", ticker=ticker)
        quote_start = time.monotonic()
        bid = self.best_bid(self.book(ticker), position["side"])
        if bid is None:
            return self.publish("HOLDING", reason="NO_EXECUTABLE_EXIT_LIQUIDITY", ticker=ticker)
        price, depth = bid
        latch = self.data / "protective_exits" / (ticker + ".json")
        mark = price * position["quantity"]
        self.last_account["unrealized_pnl"] = str(mark - position["basis"])
        self.last_account["estimated_equity"] = str(Decimal(self.last_account["demo_cash"]) + mark)
        if not latch.exists() and mark > position["basis"] * (1 - position["stop_loss"]):
            return self.publish("HOLDING", reason="STOP_NOT_TRIGGERED", ticker=ticker, bid=str(price))
        if not latch.exists():
            atomic_json(latch, {"triggered_at": self.now().isoformat(), "bid": str(price)})

        qty = min(position["quantity"], depth)
        rate = self.get_fee_rate(self.client, market)
        # A reduction must not increase the maximum cash loss. Direct-member
        # fee rounding is bounded per minimum-sized fill.
        fee_bound = self.fee_bound(qty, Decimal("0.50"), rate) - Decimal("0.01")
        if qty * price <= fee_bound:
            return self.publish("HOLDING", reason="EXIT_NO_POSITIVE_NET_PROCEEDS", ticker=ticker)
        request = FractionalOrderBuilder.build(
            ticker, position["side"], "SELL", qty, price, f"protect:{uuid4().hex}", market,
        )
        return self.submit(request, quote_start, timestamp(market["close_time"]))

    @staticmethod
    def compatible(prediction, market, now):
        start = timestamp(prediction["contract_start"])
        end = timestamp(prediction["contract_end"])
        rules = [market.get("rules_primary"), market.get("rules_secondary")]
        return (
            market["status"] == "active"
            and market["market_type"] == prediction.get("market_type") == "binary"
            and market["event_ticker"] == prediction.get("event_ticker")
            and market["strike_type"] == prediction.get("strike_type") == "greater_or_equal"
            and Decimal(str(market["floor_strike"])) == Decimal(str(prediction["strike_price"])) > 0
            and bool(rules[0]) and rules == prediction.get("contract_rules")
            and timestamp(market["open_time"]) == start
            and timestamp(market["close_time"]) == end
            and end - start == timedelta(minutes=15)
            and start.minute % 15 == 0 and start.second == start.microsecond == 0
            and start <= timestamp(prediction["decision_time"]) <= now < end
        )

    def enter(self, ledger, cash, settings=None, control_revision=None):
        settings = settings or {"allocation": MAX_ALLOCATION, "minimum_edge": MIN_EDGE}
        allocation = ExchangeResponse.number(settings["allocation"])
        minimum_edge = ExchangeResponse.number(settings["minimum_edge"])
        if not 0 < allocation <= MAX_ALLOCATION or not MIN_EDGE <= minimum_edge <= 1:
            raise ValueError("INVALID_PERSISTENT_RISK_SETTINGS")
        daily = ledger.DAILY_LIMIT - ledger.daily_loss
        total = ledger.TOTAL_LIMIT - ledger.total_loss
        if min(daily, total, cash) <= 0:
            return self.publish("WAITING", reason="RISK_LIMIT_REACHED")
        try:
            prediction = read_json(self.prediction)
        except (FileNotFoundError, ValueError):
            return self.publish("WAITING", reason="PREDICTION_UNAVAILABLE")
        if prediction.get("ready") is not True or prediction.get("prediction_parity_passed") is not True:
            return self.publish("WAITING", reason="PREDICTION_NOT_READY")
        if self.prediction == PREDICTION:
            try:
                readiness = read_json(PREDICTION.with_name("prediction_status.json"))
            except (OSError, ValueError):
                return self.publish("WAITING", reason="PREDICTION_NOT_READY")
            if readiness.get("ready") is not True or any(
                readiness.get(key) != prediction.get(key) for key in ("ticker", "decision_time", "timestamp")
            ):
                return self.publish("WAITING", reason="PREDICTION_NOT_READY")

        now = self.now()
        from src.research_intelligence import news_entry_pause, validated_decision

        pause = news_entry_pause(self.data / "research", now)
        if pause:
            return self.publish("WAITING", reason="NEWS_ENTRY_PAUSE",
                                ai_decision={"action": "WAIT", "news_reason": pause})

        generated = timestamp(prediction["timestamp"])
        decision = timestamp(prediction["decision_time"])
        end = timestamp(prediction["contract_end"])
        if (
            not decision <= generated <= now
            or now - generated > timedelta(seconds=30)
            or now - decision > timedelta(seconds=60)
            or end - now <= timedelta(seconds=60)
        ):
            return self.publish("WAITING", reason="PREDICTION_NOT_FRESH")

        ticker = prediction["ticker"]
        if ticker in ledger.trades:
            return self.publish("WAITING", reason="CONTRACT_ALREADY_TRADED", ticker=ticker)
        market = self.market(ticker)
        if not self.compatible(prediction, market, now):
            return self.publish("WAITING", reason="NO_COMPATIBLE_DEMO_CONTRACT", ticker=ticker)
        model = validated_decision(self.data / "research", prediction, now)
        probability = ExchangeResponse.number(model["probability"])
        minimum_edge += Decimal(str(model["edge_buffer"]))
        if probability > 1:
            raise ValueError("INVALID_AI_PROBABILITY")
        rate = self.get_fee_rate(self.client, market)
        self.last_account["market"] = {
            "ticker": ticker, "strike": str(prediction["strike_price"]), "close_time": end.isoformat(),
            "eth_reference_price": prediction.get("reference_price"),
            "prediction_timestamp": generated.isoformat(), "yes_probability": str(probability),
            "predicted_outcome": "YES" if probability >= Decimal("0.50") else "NO",
            "model": model["id"],
        }

        quote_start = time.monotonic()
        book = self.book(ticker)
        self.last_account["market"]["book_received_at"] = self.now().isoformat()
        bids = {side: self.best_bid(book, side) for side in ("YES", "NO")}
        for side, other in (("YES", "NO"), ("NO", "YES")):
            self.last_account["market"][side.lower() + "_ask"] = str(1 - bids[other][0]) if bids[other] else None
        candidates = []
        for side, p, opposite in (("YES", probability, "NO"), ("NO", 1 - probability, "YES")):
            bid = bids[opposite]
            if bid is None:
                continue
            price, depth = 1 - bid[0], bid[1]
            sizing = FractionalCapitalSizer.calculate(
                cash, p, price, daily, total, max_quantity=depth,
                allocation=allocation, minimum_edge=minimum_edge,
            )
            if not sizing["approved"]:
                continue
            # The quadratic fee can peak at $0.50 even if a fill improves a higher limit.
            fee_per_contract = self.fee_bound(Decimal(1), min(price, Decimal("0.50")), rate) - Decimal("0.01")
            budget = Decimal(sizing["budget"])
            qty = min(Decimal(sizing["quantity"]), max(Decimal(0), (budget - Decimal("0.01"))
                      / (price + fee_per_contract))).quantize(Decimal("0.01"), rounding=ROUND_DOWN)
            if not qty:
                continue
            fees = qty * fee_per_contract + Decimal("0.01")
            edge = p - price - fees / qty
            if edge < minimum_edge:
                continue

            intent = f"entry:{decision.isoformat()}:{side}"
            request = FractionalOrderBuilder.build(ticker, side, "BUY", qty, price, intent, market)
            candidates.append((edge, request, {
                "side": side, "probability": str(p), "limit_price": str(price), "quantity": str(qty),
                "net_edge": str(edge), "estimated_fee_bound": str(fees),
                "maximum_entry_cost": str(qty * price + fees), "model": model["id"],
                "early_stop": str(model["early_stop"]),
            }))

        if not candidates:
            return self.publish("WAITING", reason="NO_LIQUID_TRADE_WITH_REQUIRED_EDGE", ticker=ticker,
                                ai_decision={"yes_probability": str(probability), "action": "WAIT"})
        _, request, details = max(candidates, key=lambda item: item[0])
        deadline = min(generated + timedelta(seconds=30), decision + timedelta(seconds=60),
                       end - timedelta(seconds=60))
        return self.submit(request, quote_start, deadline, control_revision=control_revision, ai_decision=details)

    def submit(self, request, quote_start, deadline, *, control_revision=None, **details):
        prepared = self.execution.prepare(request)
        protective = prepared["intent"]["action"] == "SELL"
        audit = details.get("ai_decision")
        if audit:
            prepared["intent"]["maximum_entry_cost"] = audit["maximum_entry_cost"]
            prepared["intent"]["early_stop"] = audit["early_stop"]
        with self.control.entry_guard(
            protective_exit=protective, selected_mode="demo", expected_updated_at=control_revision,
        ):
            clock = time.monotonic()
            if (
                not self.armed() or clock - quote_start > 3 or self.now() >= deadline
                or self.account_started is None or clock - self.account_started > 10
            ):
                return self.publish("WAITING", reason="SUBMISSION_GATE_OR_DATA_EXPIRED", **details)
            result = self.execution._submit_locked(prepared, automated=True)
        result = self.execution.confirm(result)
        return self.publish(
            "ORDER_" + result["state"], ticker=prepared["payload"]["ticker"],
            action=prepared["intent"]["action"], submission_enabled=True, last_order=result, **details,
        )

    def run(self):
        while True:
            try:
                self.evaluate()
            except (OSError, ValueError, KeyError, ArithmeticError, TypeError, RuntimeError,
                    requests.RequestException) as error:
                # The response or exception may contain account information.
                reason = str(error) if isinstance(error, RuntimeError) and re.fullmatch(
                    r"[A-Z_0-9 ]{1,80}", str(error)
                ) else type(error).__name__
                self.publish("BLOCKED", reason=reason)
            time.sleep(5)


def main():
    from threading import Event
    from src.research_intelligence import ResearchIntelligence

    with worker_lock(DATA / "worker.lock"), ThreadPoolExecutor(max_workers=1) as pool:
        researcher = ResearchIntelligence(DATA, PREDICTION, DemoClient.public())
        stop = Event()
        pool.submit(researcher.run, stop)
        try:
            while True:
                try:
                    worker = DemoWorker()
                except (OSError, ValueError, RuntimeError):
                    atomic_json(DATA / "worker_status.json", {
                        "timestamp": TradingControl.now(), "status": "DISCONNECTED",
                        "environment": "demo", "reason": "LOCAL_DEMO_AUTHENTICATION_UNAVAILABLE",
                        "submission_enabled": False, "live_trading_enabled": False,
                    })
                    time.sleep(30)
                    continue
                worker.run()
        finally:
            stop.set()


if __name__ == "__main__":
    main()
