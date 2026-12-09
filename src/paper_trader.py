"""Single-account Paper execution using public Kalshi quotes and a local ledger."""
import time
from datetime import datetime, timezone
from decimal import Decimal, ROUND_DOWN
from pathlib import Path

from src.demo_accounting import timestamp
from src.demo_policy import BALANCE_MILESTONE, CUMULATIVE_LOSS_LIMIT, DAILY_LOSS_LIMIT, MAX_ALLOCATION, MIN_EDGE, STOP_LOSS
from src.fractional_capital_sizer import FractionalCapitalSizer
from src.fractional_transactions import FractionalTransactions
from src.kalshi_client import KalshiClient
from src.market_price_validator import MarketPriceValidator
from src.paper_execution import PaperExecution
from src.prediction_freshness import SERIES, current_prediction
from src.reliable_io import atomic_json

D = Decimal
ACCOUNT = "PAPER"
DEFAULTS = {
    "starting_balance": D("15"), "max_allocation": MAX_ALLOCATION,
    "minimum_edge": MIN_EDGE, "stop_loss": STOP_LOSS, "daily_loss": DAILY_LOSS_LIMIT,
    "cumulative_loss": CUMULATIVE_LOSS_LIMIT, "milestone": BALANCE_MILESTONE,
    "max_open_positions": D(1),
}

PAPER_EDITABLE = DEFAULTS.keys() - {"starting_balance", "max_open_positions"}


def adjust_paper_cash(control, ledger_path, target, revision):
    if not ledger_path.is_file():
        raise RuntimeError("The Paper worker needs to initialize its account first.")
    ledger = FractionalTransactions(ledger_path)
    with control.transaction() as db:
        control.require_paper(db, revision, paused=True)
        if not ledger.reconcile(ACCOUNT)["reconciled"]:
            raise RuntimeError("Paper ledger must reconcile before adjusting cash.")
        return ledger.adjust_simulated_cash(ACCOUNT, target)


def paper_settings(config):
    supplied = config.get("paper_trading", {})
    if not isinstance(supplied, dict) or supplied.keys() - DEFAULTS.keys():
        raise ValueError("Unknown paper_trading setting")
    settings = {key: D(str(supplied.get(key, default))) for key, default in DEFAULTS.items()}
    if any(not value.is_finite() or value <= 0 for value in settings.values()):
        raise ValueError("Paper settings must be positive and finite")
    for key in ("max_allocation", "stop_loss", "daily_loss", "cumulative_loss"):
        if settings[key] > DEFAULTS[key]:
            raise ValueError(f"Unsafe Paper limit: {key}")
    if settings["max_open_positions"] != 1:
        raise ValueError("Paper supports exactly one open position")
    if not MIN_EDGE <= settings["minimum_edge"] <= 1:
        raise ValueError("Unsafe Paper minimum edge")
    return settings


class PaperTrader:
    def __init__(self, control, config, directory=Path("data/live/paper"), client=None, now=None):
        self.control = control
        self.settings = paper_settings(config)
        self.directory = Path(directory)
        self.ledger = FractionalTransactions(self.directory / "ledger.db")
        self.client = client if client is not None else KalshiClient()
        self.now = now or (lambda: datetime.now(timezone.utc))
        self.fee_schedule = None
        with self.ledger.transaction() as db:
            existing = db.execute("SELECT 1 FROM fractional_accounts WHERE account_id=?", (ACCOUNT,)).fetchone()
            db.execute("CREATE TABLE IF NOT EXISTS paper_stops (position_id TEXT PRIMARY KEY)")
        if not existing:
            self.ledger.initialize_account(ACCOUNT, self.settings["starting_balance"])

    def read_account(self):
        with self.ledger.transaction() as db:
            positions = db.execute(
                "SELECT * FROM fractional_positions WHERE account_id=? AND status='OPEN'", (ACCOUNT,),
            ).fetchall()
            history = db.execute("""
                SELECT l.*, p.ticker, p.side FROM fractional_ledger l
                LEFT JOIN fractional_positions p ON l.position_id=p.position_id
                WHERE l.account_id=? ORDER BY l.rowid DESC
            """, (ACCOUNT,)).fetchall()
        events = [dict(row) for row in history]
        for event in events:
            if event["event_id"].startswith("funding:"):
                event["event_type"] = "PAPER_FUNDING"
        return [dict(row) for row in positions], events

    def market(self, ticker):
        if not SERIES.fullmatch(ticker):
            raise ValueError("INVALID_PAPER_CONTRACT")
        market = self.client.get_market(ticker)
        if market.get("ticker") != ticker or market.get("market_type") != "binary":
            raise ValueError("PAPER_MARKET_IDENTITY_MISMATCH")
        start, end = timestamp(market["open_time"]), timestamp(market["close_time"])
        if (end - start).total_seconds() != 900 or start.minute % 15 or start.second or start.microsecond:
            raise ValueError("PAPER_MARKET_WINDOW_INVALID")
        return market

    def quotes(self, ticker):
        started = time.monotonic()
        book = self.client.get_orderbook(ticker)["orderbook_fp"]
        levels = {side: PaperExecution.normalize_levels(book[f"{side.lower()}_dollars"]) for side in ("YES", "NO")}
        if all(levels.values()) and levels["YES"][0][0] + levels["NO"][0][0] > 1:
            raise ValueError("CROSSED_PAPER_BOOK")
        return started, levels

    def rate(self, market):
        # Use the public fee schedule. Cache only for the verified contract.
        if self.fee_schedule is None or self.fee_schedule[0] != market["ticker"]:
            schedule = self.client.get_series()
            if schedule.get("ticker") != "KXETH15M" or schedule.get("fee_type") not in (
                "quadratic", "quadratic_with_maker_fees", "quadratic_with_combo_maker_fees",
            ):
                raise ValueError("PAPER_FEE_SCHEDULE_UNAVAILABLE")
            if market.get("fee_type", schedule["fee_type"]) != schedule["fee_type"]:
                raise ValueError("PAPER_MARKET_FEE_UNSUPPORTED")
            multiplier = D(str(market.get("fee_multiplier", schedule["fee_multiplier"])))
            if not multiplier.is_finite() or multiplier < 0:
                raise ValueError("PAPER_MARKET_FEE_UNSUPPORTED")
            self.fee_schedule = market["ticker"], FractionalCapitalSizer.FEE_RATE * multiplier
        return self.fee_schedule[1]

    def limits(self, history):
        today = self.now().date()
        realized = [row for row in history if D(row["realized_profit"]) < 0]
        daily = sum((-D(row["realized_profit"]) for row in realized
                     if timestamp(row["created_at"]).date() == today), D(0))
        total = sum((-D(row["realized_profit"]) for row in realized), D(0))
        return daily, total

    def cycle(self, prediction=None, *, legacy_open=False):
        decision = {}
        try:
            state = self.control.status()
            if state["paper_overrides"]:
                self.settings = paper_settings({"paper_trading": {**self.settings, **state["paper_overrides"]}})
            audit = self.ledger.reconcile(ACCOUNT)
            positions, history = self.read_account()
            if not audit["reconciled"]:
                reason = "PAPER_LEDGER_MISMATCH"
            elif positions:
                reason, decision = self.manage(positions[0])
            elif legacy_open:
                reason = "AWAITING_LEGACY_PAPER_SETTLEMENT"
            else:
                reason, decision = self.enter(prediction, audit, history, state)
        except (KeyError, ValueError, ArithmeticError, TypeError, RuntimeError, OSError) as error:
            reason = str(error) if isinstance(error, (ValueError, RuntimeError)) and str(error).isupper() else type(error).__name__
        return self.publish(reason, decision)

    def enter(self, prediction, audit, history, state):
        if state["emergency_stop"] or state["last_action"] != "PAPER_START" or not state["enabled"]:
            return "PAPER_PAUSED", {}
        if not prediction or not current_prediction(prediction, self.now()):
            return "WAITING_FOR_CURRENT_PREDICTION", {}

        ticker = prediction["ticker"]
        if any(row["ticker"] == ticker and row["event_type"] == "PURCHASE" for row in history):
            return "PAPER_CONTRACT_ALREADY_TRADED", {}
        market = self.market(ticker)
        if (market["status"] != "active"
            or timestamp(market["open_time"]) != timestamp(prediction["contract_start"])
            or timestamp(market["close_time"]) != timestamp(prediction["contract_end"])
            or market["strike_type"] != "greater_or_equal"
            or D(str(market["floor_strike"])) != D(str(prediction["strike_price"]))):
            return "PAPER_PREDICTION_MARKET_MISMATCH", {}
        if (timestamp(market["close_time"]) - self.now()).total_seconds() <= 60:
            return "PAPER_CONTRACT_CLOSING", {}
        cash = D(audit["available_cash"])
        daily, total = self.limits(history)
        if min(self.settings["daily_loss"] - daily, self.settings["cumulative_loss"] - total) <= 0:
            return "PAPER_LOSS_LIMIT_REACHED", {}

        rate = self.rate(market)
        started, levels = self.quotes(ticker)
        probability = D(str(prediction["probability_combined"]))
        options = []
        for side, opposite, p in (("YES", "NO", probability), ("NO", "YES", 1 - probability)):
            if not levels[opposite]:
                continue
            bid, depth = levels[opposite][0]
            price = 1 - bid
            if not MarketPriceValidator.validate(price, market):
                continue
            step = D("1") if market.get("fractional_trading_enabled") is False else D("0.01")
            size = FractionalCapitalSizer.calculate(
                cash, p, price, self.settings["daily_loss"] - daily, self.settings["cumulative_loss"] - total,
                allocation=self.settings["max_allocation"], minimum_edge=self.settings["minimum_edge"],
                max_quantity=depth, quantity_step=step, fee_rate=rate,
            )
            if size["approved"]:
                options.append((D(size["net_edge"]), side, size))
        if not options:
            return "NO_EXECUTABLE_PAPER_EDGE", {"ticker": ticker, "confidence": str(max(probability, 1 - probability))}
        _, side, size = max(options)
        position_id = f"paper:{ticker}"
        with self.control.entry_guard(selected_mode="paper", expected_updated_at=state["updated_at"]):
            if (
                time.monotonic() - started > 3 or not current_prediction(prediction, self.now())
                or (timestamp(market["close_time"]) - self.now()).total_seconds() <= 60
            ):
                return "PAPER_ENTRY_DATA_EXPIRED", {}
            self.ledger.purchase(f"entry:{position_id}", ACCOUNT, position_id, ticker, side,
                                 size["quantity"], size["price"], size["estimated_fee"])
        return "PAPER_BUY", {"ticker": ticker, "side": side, **size}

    def manage(self, position):
        ticker, side = position["ticker"], position["side"]
        market = self.market(ticker)
        position_id = position["position_id"]
        result = str(market.get("result", "")).upper()
        if (market["status"] in ("finalized", "settled") and result in ("YES", "NO")
            and self.now() >= timestamp(market["close_time"])):
            self.ledger.settle(f"settlement:{position_id}", position_id, result)
            return "PAPER_SETTLEMENT", {"ticker": ticker, "outcome": result}
        if market["status"] != "active" or self.now() >= timestamp(market["close_time"]):
            return "PAPER_WAITING_FOR_SETTLEMENT", {"ticker": ticker}
        if self.control.status()["emergency_stop"]:
            return "PAPER_EMERGENCY_POSITION_OPEN", {"ticker": ticker}
        rate = self.rate(market)
        started, levels = self.quotes(ticker)
        if not levels[side]:
            return "PAPER_NO_EXIT_LIQUIDITY", {"ticker": ticker}
        price, depth = levels[side][0]
        held = D(position["quantity"])
        basis = D(position["remaining_cost_basis"])
        mark = held * price
        details = {"ticker": ticker, "mark": str(mark), "unrealized": str(mark - basis)}
        with self.ledger.transaction() as db:
            latched = db.execute("SELECT 1 FROM paper_stops WHERE position_id=?", (position_id,)).fetchone()
            if not latched and mark > basis * (1 - self.settings["stop_loss"]):
                return "PAPER_HOLD", details
            db.execute("INSERT OR IGNORE INTO paper_stops VALUES (?)", (position_id,))
        step = D("1") if market.get("fractional_trading_enabled") is False else D("0.01")
        qty = min(held, depth).quantize(step, rounding=ROUND_DOWN)
        if qty <= 0 or not MarketPriceValidator.validate(price, market):
            return "PAPER_NO_EXIT_LIQUIDITY", details
        fee = FractionalCapitalSizer.estimate_fee(qty, price, rate)
        if qty * price <= fee:
            return "PAPER_EXIT_NO_POSITIVE_PROCEEDS", details
        with self.control.entry_guard(protective_exit=True, selected_mode="paper"):
            if time.monotonic() - started > 3 or self.now() >= timestamp(market["close_time"]):
                return "PAPER_EXIT_DATA_EXPIRED", details
            self.ledger.sell(f"exit:{position_id}:{held}", position_id, qty, price, fee)
        return "PAPER_SELL", {"ticker": ticker, "quantity": str(qty), "price": str(price)}

    def publish(self, reason, decision):
        positions, history = self.read_account()
        account = self.ledger.get_account(ACCOUNT)
        cash = D(account["available_cash"])
        daily, cumulative = self.limits(history)
        status = {
            "timestamp": self.now().isoformat(), "status": reason, "decision": decision,
            "available_cash": str(cash), "starting_balance": account["starting_cash"],
            "realized_pnl": account["realized_profit"],
            "unrealized_pnl": decision.get("unrealized") if positions else "0",
            "fees": str(sum((D(row["fee"]) for row in history), D(0))),
            "daily_losses": str(daily), "cumulative_losses": str(cumulative),
            "net_funding": str(sum((D(row["cash_change"]) for row in history
                                    if row["event_type"] == "PAPER_FUNDING"), D(0))),
            "positions": positions, "history": history[:100], "live_trading_enabled": False,
            "settings": {key: str(value) for key, value in self.settings.items()},
            "milestone_reached": cash >= self.settings["milestone"],
        }
        atomic_json(self.directory / "status.json", status)
        return status
