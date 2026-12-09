"""Rebuild demo risk and capital from verified exchange events."""
from datetime import datetime, timezone
from decimal import Decimal

from src.exchange_response import ExchangeResponse
from src.demo_policy import BALANCE_MILESTONE, DAILY_LOSS_LIMIT, CUMULATIVE_LOSS_LIMIT, STOP_LOSS
from src.reliable_io import atomic_json, read_json

ZERO = Decimal(0)


def timestamp(value):
    result = datetime.fromisoformat(value)
    if result.tzinfo is None:
        raise ValueError("TIMESTAMP_REQUIRES_TIMEZONE")
    return result.astimezone(timezone.utc)


class DemoAccounting:
    DAILY_LIMIT = DAILY_LOSS_LIMIT
    TOTAL_LIMIT = CUMULATIVE_LOSS_LIMIT

    def __init__(self, data, records, now):
        self.data = data
        self.now = now
        self.positions = {}
        self.history = []
        self.trades = {}
        self.cash_change = self.fees = self.realized = ZERO
        self.daily_loss = self.total_loss = self.daily_pnl = ZERO
        self.high_water_pnl = self.max_drawdown = ZERO
        self.order_ids = set()
        self.entry_overruns = False
        fill_ids = set()
        orders = []
        for record in records:
            if record["environment"] != "demo":
                raise ValueError("NON_DEMO_RECORD")
            if record["state"] != "FILLS_VERIFIED":
                continue
            fill = record["reconciliation"]
            if fill["order_id"] in self.order_ids:
                raise ValueError("DUPLICATE_EXCHANGE_ORDER")
            self.order_ids.add(fill["order_id"])
            ids = set(fill.get("fill_ids", []))
            if ids & fill_ids or fill["environment"] != "demo":
                raise ValueError("DUPLICATE_OR_NON_DEMO_FILL")
            fill_ids.update(ids)
            reservation = record.get("intent", {}).get("maximum_entry_cost")
            if reservation is not None and -Decimal(fill["cash_change"]) > Decimal(reservation):
                self.entry_overruns = True
            if Decimal(fill["quantity"]):
                when = fill.get("executed_at") or record.get("submitted_at")
                if not when:
                    # Legacy manually reconciled orders have no exchange time.
                    ms = record.get("response", {}).get("ts_ms")
                    when = (datetime.fromtimestamp(ms / 1000, timezone.utc).isoformat()
                            if ms else None)
                if not when:
                    raise ValueError("LEGACY_FILL_TIME_UNAVAILABLE")
                strategy_stop = Decimal(record.get("intent", {}).get("early_stop", str(STOP_LOSS)))
                if strategy_stop not in (Decimal("0.40"), STOP_LOSS):
                    raise ValueError("INVALID_VERIFIED_STOP_CONFIGURATION")
                orders.append((timestamp(when), {**fill, "stop_loss": strategy_stop}))

        events = [
            (when, 0 if fill["action"] == "SELL" else 2, fill["order_id"], fill)
            for when, fill in orders
        ]
        for path in (data / "settlements").glob("*.json"):
            event = read_json(path)
            events.append((timestamp(event["settled_time"]), 1, event["ticker"], event))

        for when, priority, _, event in sorted(events, key=lambda row: row[:3]):
            if priority == 1:
                self.apply_settlement(event)
            else:
                self.apply_fill(when, event)

    def apply_fill(self, when, fill):
        ticker = fill["ticker"]
        qty, gross, fee = (ExchangeResponse.number(fill[key]) for key in ("quantity", "gross", "fees"))
        pnl = ZERO
        side = fill["side"]
        if fill["action"] == "BUY":
            if ticker in self.trades or self.positions:
                raise ValueError("MULTIPLE_OR_REPEATED_DEMO_POSITION")
            self.positions[ticker] = {
                "side": side, "quantity": qty, "basis": gross + fee, "stop_loss": fill["stop_loss"],
            }
            self.trades[ticker] = ZERO
            cash = -gross - fee
        elif fill["action"] == "SELL":
            cash = gross - fee
            pnl = self.close(ticker, side, qty, cash)
        else:
            raise ValueError("UNKNOWN_FILL_ACTION")
        self.record(when, ticker, side, fill["action"], qty, cash, fee, pnl)

    def close(self, ticker, side, qty, proceeds):
        position = self.positions[ticker]
        if side != position["side"] or not 0 < qty <= position["quantity"]:
            raise ValueError("DEMO_EXIT_EXCEEDS_POSITION")
        basis = position["basis"] * qty / position["quantity"]
        pnl = proceeds - basis
        position["basis"] -= basis
        position["quantity"] -= qty
        self.trades[ticker] += pnl
        if not position["quantity"]:
            del self.positions[ticker]
        return pnl

    def record(self, when, ticker, side, action, qty, cash, fee, pnl):
        if when > self.now:
            raise ValueError("FUTURE_EXCHANGE_EVENT")
        self.cash_change += cash
        self.fees += fee
        self.realized += pnl
        loss = max(ZERO, -pnl)
        self.total_loss += loss
        if when.date() == self.now.date():
            self.daily_loss += loss
            self.daily_pnl += pnl
        self.high_water_pnl = max(self.high_water_pnl, self.realized)
        self.max_drawdown = max(self.max_drawdown, self.high_water_pnl - self.realized)
        self.history.append({
            "timestamp": when.isoformat(), "ticker": ticker, "side": side,
            "action": action, "quantity": str(qty), "cash_change": str(cash),
            "average_price": str(((-cash - fee) if action == "BUY" else (cash + fee)) / qty) if qty else None,
            "fee": str(fee), "realized_pnl": str(pnl), "cumulative_pnl": str(self.realized),
        })

    def apply_settlement(self, row):
        ticker = row["ticker"]
        position = self.positions[ticker]
        side = position["side"]
        qty = ExchangeResponse.number(row[f"{side.lower()}_count_fp"])
        opposite = "no" if side == "YES" else "yes"
        when = timestamp(row["settled_time"])
        if (
            row["exchange_index"] != 2 or qty != position["quantity"]
            or ExchangeResponse.number(row[f"{opposite}_count_fp"]) != ZERO
            or row["market_result"] not in ("yes", "no", "scalar")
            or qty <= ZERO or when > self.now
        ):
            raise ValueError("SETTLEMENT_IDENTITY_MISMATCH")

        if row["market_result"] == "scalar":
            yes_value = ExchangeResponse.number(row["value_dollars"])
            if yes_value > 1:
                raise ValueError("INVALID_SCALAR_PAYOUT")
            gross = qty * (yes_value if side == "YES" else 1 - yes_value)
        else:
            gross = qty if side.lower() == row["market_result"] else ZERO
        payout = ExchangeResponse.number(row["revenue_dollars"])
        settlement_fee = gross - payout
        if not ZERO <= settlement_fee < Decimal("0.01"):
            raise ValueError("UNEXPECTED_SETTLEMENT_PAYOUT")
        pnl = self.close(ticker, side, qty, payout)
        self.record(when, ticker, side, "SETTLEMENT", qty, payout, settlement_fee, pnl)

    def settle(self, row):
        self.apply_settlement(row)
        atomic_json(self.data / "settlements" / (row["ticker"] + ".json"), row)

    def verify_capital(self, cash, load_funding=lambda since: ()):
        path = self.data / "capital.json"
        previous = read_json(path) if path.exists() else {}
        initial = Decimal(previous["opening_capital"]) if previous else cash - self.cash_change
        if initial < ZERO:
            raise ValueError("INVALID_OPENING_CAPITAL")
        started = previous.get("funding_since", int(self.now.timestamp()))
        flows = previous.get("funding_events", {})
        expected = initial + self.cash_change + sum((Decimal(v) for v in flows.values()), ZERO)
        if abs(expected - cash) > Decimal("0.0001"):
            discovered = dict(load_funding(started))
            for key, value in flows.items():
                if key in discovered and discovered[key] != value:
                    raise ValueError("CHANGED_FUNDING_EVENT")
            additions = {key: value for key, value in discovered.items() if key not in flows}
            adjusted = expected + sum((Decimal(v) for v in additions.values()), ZERO)
            if abs(adjusted - cash) <= Decimal("0.0001"):
                flows = {**flows, **additions}
                expected = adjusted

        verified = abs(expected - cash) <= Decimal("0.0001")
        reached = previous.get("milestone_reached", False) or (verified and cash >= BALANCE_MILESTONE)
        snapshot = {
            "opening_capital": str(initial), "expected_cash": str(expected),
            "verified": verified, "milestone_reached": reached,
            "funding_since": started, "funding_events": flows,
            "funding_in": str(sum((Decimal(v) for v in flows.values() if Decimal(v) > ZERO), ZERO)),
            "funding_out": str(-sum((Decimal(v) for v in flows.values() if Decimal(v) < ZERO), ZERO)),
        }
        if previous != snapshot:
            atomic_json(path, snapshot)
        return {key: value for key, value in snapshot.items() if key != "funding_events"}

    def growth_history(self):
        daily = {}
        for event in self.history:
            daily[event["timestamp"][:10]] = float(event["cumulative_pnl"])
        return [{"date": day, "realized_pnl": pnl} for day, pnl in list(daily.items())[-365:]]

    def summary(self):
        closed = [pnl for ticker, pnl in self.trades.items() if ticker not in self.positions]
        wins = [pnl for pnl in closed if pnl > ZERO]
        losses = [pnl for pnl in closed if pnl < ZERO]
        return {
            "realized_pnl": str(self.realized), "fees": str(self.fees),
            "daily_loss": str(self.daily_loss), "total_loss": str(self.total_loss),
            "closed_trades": len(closed),
            "daily_pnl": str(self.daily_pnl),
            "max_drawdown": str(self.max_drawdown),
            "average_win": str(sum(wins) / len(wins)) if wins else None,
            "average_loss": str(sum(losses) / len(losses)) if losses else None,
            "profit_factor": str(sum(wins) / -sum(losses)) if losses else None,
            "growth_history": self.growth_history(),
            "win_rate": sum(pnl > ZERO for pnl in closed) / len(closed) if closed else None,
            "trade_history": self.history[-100:][::-1],
        }
