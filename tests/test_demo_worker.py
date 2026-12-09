from datetime import datetime, timedelta, timezone
from decimal import Decimal
from types import SimpleNamespace

import pytest
import requests

from src.demo_accounting import DemoAccounting
from src.demo_client import DemoClient
from src.demo_worker import DemoWorker
from src.reliable_io import atomic_json, read_json, worker_lock

D = Decimal
T0 = datetime(2026, 12, 8, 19, 0, tzinfo=timezone.utc)


class DemoExchange:
    BASE_URL = DemoClient.BASE_URL

    def __init__(self):
        self.time = T0 + timedelta(minutes=2)
        self.cash = D("120")
        self.position = D(0)
        self.orders = []
        self.fills = []
        self.settlements = []
        self.transfers = []
        self.posts = []
        self.session = SimpleNamespace(post=self.post, delete=self.delete)
        self.leave_resting = False
        self.cancellations = []
        self.partial = None
        self.fail_after_accept = False
        self.reject_code = None
        self.fail_without_accept = False
        self.api_error = None
        self.hidden_orders = False
        self.market_status = "active"
        self.no_bids = [["0.60", "30.00"]]
        self.yes_bids = [["0.38", "30.00"]]
        self.set_contract(T0, "1900")

    def set_contract(self, start, suffix):
        self.ticker = "KXETH15M-TEST-" + suffix
        self.market = {
            "ticker": self.ticker, "market_type": "binary", "exchange_index": 2,
            "event_ticker": self.ticker, "floor_strike": "3000.01",
            "strike_type": "greater_or_equal",
            "rules_primary": "ETHUSDRTI rule", "rules_secondary": "Settlement rule",
            "open_time": start.isoformat(), "close_time": (start + timedelta(minutes=15)).isoformat(),
            "price_ranges": [{"start": "0", "end": "1", "step": "0.001"}],
        }

    def headers(self, path, method):
        expected = "/trade-api/v2/portfolio/events/orders"
        assert (path == expected and method == "POST") or (path.startswith(expected + "/") and method == "DELETE")
        return {"mock": "signature"}

    def get(self, url, params=None):
        if url == self.api_error:
            raise requests.Timeout()
        if url == "/portfolio/intra_exchange_instance_transfers":
            return {"transfers": self.transfers}
        if url == "/portfolio/subaccounts/transfers":
            return {"transfers": []}
        if url == "/portfolio/balance":
            assert params == {"exchange_index": 2, "subaccount": 0}
            return {"balance_dollars": str(self.cash), "balance": int(self.cash * 100)}
        if url == "/portfolio/positions":
            return {"market_positions": [
                {"ticker": self.ticker, "exchange_index": 2, "position_fp": str(self.position)}
            ]}
        if url == "/portfolio/orders":
            rows = [] if self.hidden_orders else self.orders
            return {"orders": [
                row for row in rows
                if row["ticker"] == params.get("ticker", row["ticker"])
                and row["status"] == params.get("status", row["status"])
            ]}
        if url == "/portfolio/fills":
            return {"fills": [row for row in self.fills if row["ticker"] == params["ticker"]]}
        if url == "/portfolio/settlements":
            return {"settlements": [row for row in self.settlements if row["ticker"] == params["ticker"]]}
        if url == "/series/KXETH15M":
            return {"series": {"ticker": "KXETH15M", "fee_type": "quadratic", "fee_multiplier": 1}}
        if url == f"/markets/{self.ticker}":
            return {"market": {**self.market, "status": self.market_status}}
        if url == f"/markets/{self.ticker}/orderbook":
            return {"orderbook_fp": {"no_dollars": self.no_bids, "yes_dollars": self.yes_bids}}
        raise AssertionError(url)

    def post(self, url, *, headers, json, timeout, allow_redirects):
        assert url == self.BASE_URL + "/trade-api/v2/portfolio/events/orders"
        assert not allow_redirects and headers == {"mock": "signature"} and timeout == 10
        assert json["exchange_index"] == 2 and json["subaccount"] == 0
        assert json["ticker"] == self.ticker
        assert all(old["client_order_id"] != json["client_order_id"] for old in self.posts)
        self.posts.append(json)
        if self.reject_code:
            return SimpleNamespace(status_code=409, json=lambda: {"error": {"code": self.reject_code}})
        if self.fail_without_accept:
            raise requests.Timeout()

        oid = str(len(self.posts))
        requested = D(json["count"])
        sell = json["reduce_only"]
        assert json["time_in_force"] == ("immediate_or_cancel" if sell else "fill_or_kill")
        filled = min(requested, self.partial) if sell and self.partial is not None else requested
        if self.leave_resting:
            filled = D(0)
        yes_price = D(json["price"])
        yes = (json["side"] == "bid") != sell
        price = yes_price if yes else 1 - yes_price
        direction = (1 if yes else -1) * (-1 if sell else 1)
        fee = D("0.01") if filled else D(0)
        gross = price * filled
        self.position += direction * filled
        self.cash += (gross if sell else -gross) - fee

        base = {
            "ticker": self.ticker, "order_id": oid, "exchange_index": 2,
            "book_side": json["side"], "outcome_side": "yes" if json["side"] == "bid" else "no",
        }
        self.orders.append({
            **base, "client_order_id": json["client_order_id"],
            "status": "resting" if self.leave_resting else "executed" if filled == requested else "canceled",
            "initial_count_fp": str(requested), "fill_count_fp": str(filled),
            "remaining_count_fp": str(requested) if self.leave_resting else "0",
            "maker_fees_dollars": "0", "taker_fees_dollars": str(fee),
            "maker_fill_cost_dollars": "0", "taker_fill_cost_dollars": str(gross),
        })
        if filled:
            self.fills.append({
                **base, "fill_id": "fill-" + oid, "fee_cost": str(fee), "count_fp": str(filled),
                "yes_price_dollars": str(yes_price), "no_price_dollars": str(1 - yes_price),
                "created_time": self.time.isoformat(),
            })
        if self.fail_after_accept:
            raise requests.ConnectionError()
        return SimpleNamespace(status_code=201)

    def delete(self, url, *, headers, params, timeout, allow_redirects):
        assert url == self.BASE_URL + "/trade-api/v2/portfolio/events/orders/" + self.orders[0]["order_id"]
        assert not allow_redirects and headers == {"mock": "signature"} and timeout == 10
        assert params == {"exchange_index": 2, "subaccount": 0, "market_ticker": self.ticker}
        row = self.orders[0]
        self.cancellations.append(row["order_id"])
        row.update(status="canceled", remaining_count_fp="0")
        return SimpleNamespace(status_code=200, json=lambda: {
            "order_id": row["order_id"], "client_order_id": row["client_order_id"],
        })

    def settle(self, result):
        payouts = abs(self.position) if (self.position > 0) == (result == "yes") else D(0)
        self.cash += payouts
        self.settlements.append({
            "ticker": self.ticker, "exchange_index": 2, "market_result": result,
            "settled_time": self.time.isoformat(), "yes_count_fp": str(max(D(0), self.position)),
            "no_count_fp": str(max(D(0), -self.position)), "revenue_dollars": str(payouts),
        })
        self.position = D(0)


@pytest.fixture
def setup(tmp_path, monkeypatch):
    def deny(*args, **kwargs):
        raise AssertionError("Unexpected real HTTP request")
    monkeypatch.setattr(requests.sessions.Session, "request", deny)
    monkeypatch.delenv("KALSHI_DEMO_AUTOMATION", raising=False)
    exchange = DemoExchange()
    worker = DemoWorker(exchange, tmp_path, tmp_path / "prediction.json", lambda: exchange.time)
    return worker, exchange


def prediction(worker, exchange, **overrides):
    market = exchange.market
    atomic_json(worker.prediction, {
        "ready": True, "prediction_parity_passed": True, "ticker": exchange.ticker,
        "timestamp": exchange.time.isoformat(),
        "decision_time": (exchange.time - timedelta(seconds=5)).isoformat(),
        "contract_start": market["open_time"], "contract_end": market["close_time"],
        "strike_price": market["floor_strike"], "strike_type": market["strike_type"],
        "market_type": market["market_type"], "event_ticker": market["event_ticker"],
        "contract_rules": [market["rules_primary"], market["rules_secondary"]],
        "probability_combined": "0.85", **overrides,
    })


def arm(worker, monkeypatch):
    monkeypatch.setenv("KALSHI_DEMO_AUTOMATION", "1")
    worker.control.update("SELECT_DEMO")
    worker.control.update("DEMO_START")


def test_paused_gate_and_legacy_start(setup, monkeypatch):
    worker, exchange = setup
    prediction(worker, exchange)
    assert worker.evaluate()["status"] == "PAUSED"
    worker.control.update("SELECT_DEMO")
    worker.control.update("DEMO_START")
    assert worker.evaluate()["reason"] == "AUTOMATION_GATE_DISABLED"
    worker.control.update("START")
    monkeypatch.setenv("KALSHI_DEMO_AUTOMATION", "1")
    assert worker.evaluate()["status"] == "PAUSED"
    assert not exchange.posts


@pytest.mark.parametrize("overrides", [
    {"strike_price": "3000.02"}, {"contract_rules": ["other", "rules"]},
    {"contract_end": (T0 + timedelta(minutes=16)).isoformat()},
    {"prediction_parity_passed": False}, {"timestamp": T0.isoformat()},
    {"probability_combined": "0.45"}, {"event_ticker": "other"},
])
def test_incompatible_stale_predictions_and_low_edge(setup, monkeypatch, overrides):
    worker, exchange = setup
    arm(worker, monkeypatch)
    prediction(worker, exchange, **overrides)
    assert worker.evaluate()["status"] == "WAITING"
    assert not exchange.posts


@pytest.mark.parametrize("side", ["YES", "NO"])
def test_buy_partial_sell_settlement_restart(setup, monkeypatch, side):
    worker, exchange = setup
    arm(worker, monkeypatch)
    prediction(worker, exchange, probability_combined="0.85" if side == "YES" else "0.10")
    result = worker.evaluate()
    assert result["status"] == "ORDER_FILLS_VERIFIED"
    assert result["last_order"]["side"] == side
    assert D(result["ai_decision"]["maximum_entry_cost"]) <= D("3")
    assert D(result["ai_decision"]["net_edge"]) >= D("0.075")
    assert D(exchange.posts[0]["count"]) > 1  # Automated path passed the old manual test cap.
    assert result["capital"]["milestone_reached"]

    worker.control.update("PAUSE")
    worker.prediction.unlink()
    assert worker.evaluate()["reason"] == "STOP_NOT_TRIGGERED"
    exchange.time += timedelta(seconds=5)
    exchange.partial = D("0.50")
    if side == "YES":
        exchange.yes_bids = [["0.10", "0.80"]]
    else:
        exchange.no_bids = [["0.10", "0.80"]]
    result = worker.evaluate()
    assert result["action"] == "SELL"
    assert D(result["last_order"]["quantity"]) == D("0.50")
    assert D(exchange.posts[-1]["count"]) == D("0.80")

    # Once triggered, protect the residual even after the price recovers.
    worker = DemoWorker(exchange, worker.data, worker.prediction, lambda: exchange.time)
    worker.control.update("EMERGENCY_STOP")
    assert worker.evaluate()["status"] == "EMERGENCY_STOP"
    assert len(exchange.posts) == 2
    worker.control.update("RESET_EMERGENCY", "RESET EMERGENCY")
    exchange.time += timedelta(seconds=5)
    exchange.partial = D("0.25")
    exchange.no_bids = exchange.yes_bids = [["0.40", "2.00"]]
    assert worker.evaluate()["action"] == "SELL"

    exchange.market_status = "closed"
    exchange.time = T0 + timedelta(minutes=16)
    assert worker.evaluate()["reason"] == "AWAITING_SETTLEMENT"
    exchange.settle(side.lower())
    result = worker.evaluate()
    assert result["status"] == "PAUSED"
    assert result["capital"]["verified"]
    assert result["win_rate"] == 1
    assert D(result["fees"]) == D("0.03")
    assert [row["action"] for row in result["trade_history"]] == ["SETTLEMENT", "SELL", "SELL", "BUY"]
    assert D(result["realized_pnl"]) == exchange.cash - 120
    assert worker.evaluate()["realized_pnl"] == result["realized_pnl"]
    assert len(exchange.posts) == 3


def test_losing_settlements_daily_and_cumulative_limits(setup, monkeypatch):
    worker, exchange = setup
    arm(worker, monkeypatch)
    prediction(worker, exchange)
    assert worker.evaluate()["action"] == "BUY"
    exposure = 120 - exchange.cash
    assert D("2.8") <= exposure <= D("3")
    exchange.time = T0 + timedelta(minutes=16)
    exchange.settle("no")
    assert worker.evaluate()["daily_loss"] == str(exposure)
    exchange.set_contract(T0 + timedelta(minutes=15), "1915")
    prediction(worker, exchange)
    result = worker.evaluate()
    assert result["status"] == "ORDER_FILLS_VERIFIED"
    assert D(result["ai_decision"]["maximum_entry_cost"]) <= D("3") - exposure
    exchange.time = T0 + timedelta(minutes=31)
    exchange.settle("no")
    assert D(worker.evaluate()["daily_loss"]) <= D("3")
    exchange.set_contract(T0 + timedelta(minutes=30), "1930")
    prediction(worker, exchange)
    assert worker.evaluate()["status"] == "WAITING"
    assert len(exchange.posts) == 2

    exchange.time = T0 + timedelta(days=1, minutes=2)
    exchange.set_contract(T0 + timedelta(days=1), "NEXT")
    prediction(worker, exchange)
    result = worker.evaluate()
    assert result["action"] == "BUY"
    assert D(result["ai_decision"]["maximum_entry_cost"]) <= D("5") - D(result["total_loss"])
    exchange.time += timedelta(minutes=15)
    exchange.settle("no")
    result = worker.evaluate()
    assert D("4.8") < D(result["total_loss"]) <= D("5")
    assert D(result["daily_loss"]) < D(result["total_loss"])
    assert result["win_rate"] == 0


@pytest.mark.parametrize("accepted", [True, False])
def test_submission_interruption_never_resubmits(setup, monkeypatch, accepted):
    worker, exchange = setup
    arm(worker, monkeypatch)
    prediction(worker, exchange)
    exchange.fail_after_accept = accepted
    exchange.fail_without_accept = not accepted
    assert worker.evaluate()["status"] == "ORDER_UNCERTAIN"
    path = next((worker.data / "orders").glob("*.json"))
    assert read_json(path)["state"] == "UNCERTAIN"
    exchange.hidden_orders = True
    restarted = DemoWorker(exchange, worker.data, worker.prediction, lambda: exchange.time)
    assert restarted.evaluate()["reason"] == "UNRESOLVED_ORDER"
    exchange.hidden_orders = False
    assert restarted.evaluate()["status"] == ("HOLDING" if accepted else "BLOCKED")
    assert len(exchange.posts) == 1


def test_liquidity_api_failure_and_capital_drift(setup, monkeypatch):
    worker, exchange = setup
    arm(worker, monkeypatch)
    prediction(worker, exchange)
    exchange.no_bids = []
    assert worker.evaluate()["reason"] == "NO_LIQUID_TRADE_WITH_REQUIRED_EDGE"
    exchange.no_bids = [["0.60", "0.50"]]
    exchange.api_error = "/portfolio/balance"
    with pytest.raises(requests.Timeout):
        worker.evaluate()
    assert not exchange.posts
    exchange.api_error = None
    exchange.cash += 1
    assert worker.evaluate()["reason"] == "DEMO_CASH_RECONCILIATION_MISMATCH"
    exchange.cash -= 1
    assert worker.evaluate()["action"] == "BUY"
    assert exchange.posts[0]["count"] == "0.50"


def test_no_exit_bid_and_external_position(setup, monkeypatch):
    worker, exchange = setup
    arm(worker, monkeypatch)
    prediction(worker, exchange)
    exchange.position = D("1.00")
    assert worker.evaluate()["reason"] == "POSITION_RECONCILIATION_MISMATCH"
    exchange.position = D(0)
    assert worker.evaluate()["action"] == "BUY"
    exchange.yes_bids = []
    assert worker.evaluate()["reason"] == "NO_EXECUTABLE_EXIT_LIQUIDITY"
    assert len(exchange.posts) == 1


def test_exact_loss_limit_blocks_entry(setup, monkeypatch):
    worker, exchange = setup
    arm(worker, monkeypatch)
    prediction(worker, exchange)
    ledger = DemoAccounting(worker.data, [], exchange.time)
    for attr, amount in (("daily_loss", "3"), ("total_loss", "5")):
        setattr(ledger, attr, D(amount))
        assert worker.enter(ledger, exchange.cash)["reason"] == "RISK_LIMIT_REACHED"
        setattr(ledger, attr, D(0))
    assert not exchange.posts


def test_host_and_process_lock(setup):
    worker, exchange = setup
    exchange.BASE_URL = "https://external-api.kalshi.com"
    with pytest.raises(PermissionError):
        DemoWorker(exchange, worker.data, worker.prediction)
    with worker_lock(worker.data / "worker.lock"), pytest.raises(SystemExit):
        with worker_lock(worker.data / "worker.lock"):
            pytest.fail("duplicate lock acquired")



def test_documented_fok_rejection_and_duplicate_intent(setup, monkeypatch):
    worker, exchange = setup
    arm(worker, monkeypatch)
    prediction(worker, exchange)
    exchange.reject_code = "fill_or_kill_insufficient_resting_volume"
    assert worker.evaluate()["status"] == "ORDER_REJECTED"
    assert worker.evaluate()["status"] == "ORDER_DUPLICATE_INTENT"
    assert len(exchange.posts) == 1
    exchange.time += timedelta(seconds=6)
    exchange.reject_code = None
    prediction(worker, exchange)
    assert worker.evaluate()["status"] == "ORDER_FILLS_VERIFIED"
    assert len(exchange.posts) == 2


def test_verified_funding_compounds_without_resetting_losses(setup, monkeypatch):
    worker, exchange = setup
    exchange.cash = D("8")
    arm(worker, monkeypatch)
    prediction(worker, exchange)
    initial = worker.evaluate()
    cap_before = D(initial["ai_decision"]["maximum_entry_cost"])
    assert cap_before <= D("0.80")
    exchange.time += timedelta(minutes=15)
    exchange.settle("no")
    losing = worker.evaluate()
    exchange.time += timedelta(seconds=5)
    exchange.cash += 20
    exchange.transfers.append({
        "transfer_id": "verified-demo-transfer", "status": "complete",
        "created_ts": int(exchange.time.timestamp()), "source": "event_contract",
        "source_exchange_shard": 0, "destination": "event_contract",
        "destination_exchange_shard": 2, "amount": "20",
    })
    exchange.set_contract(T0 + timedelta(minutes=15), "FOLLOWUP")
    prediction(worker, exchange)
    result = worker.evaluate()
    assert result["capital"]["verified"]
    assert result["capital"]["funding_in"] == "20"
    assert result["total_loss"] == losing["total_loss"]
    assert D(result["ai_decision"]["maximum_entry_cost"]) > cap_before


def test_risk_settings_pause_and_cannot_loosen_defaults(setup, monkeypatch):
    worker, exchange = setup
    arm(worker, monkeypatch)
    prediction(worker, exchange)
    with pytest.raises(ValueError):
        worker.control.configure_demo_risk(".11", ".075")
    with pytest.raises(ValueError):
        worker.control.configure_demo_risk(".10", ".06")
    worker.control.configure_demo_risk(".01", ".50")
    assert worker.evaluate()["status"] == "PAUSED"
    worker.control.update("DEMO_START")
    assert worker.evaluate()["status"] == "WAITING"
    assert not exchange.posts


def test_pause_between_quote_and_dispatch(setup, monkeypatch):
    worker, exchange = setup
    arm(worker, monkeypatch)
    prediction(worker, exchange)
    original = worker.book

    def pause_after_quote(ticker):
        result = original(ticker)
        worker.control.update("PAUSE")
        worker.control.update("DEMO_START")
        return result

    monkeypatch.setattr(worker, "book", pause_after_quote)
    with pytest.raises(RuntimeError, match="TRADING_CONTROL_CHANGED"):
        worker.evaluate()
    assert not exchange.posts


def test_late_fill_api_reconciles_without_placing_second_order(setup, monkeypatch):
    worker, exchange = setup
    arm(worker, monkeypatch)
    prediction(worker, exchange)
    exchange.api_error = "/portfolio/fills"
    assert worker.evaluate()["status"] == "ORDER_UNCERTAIN"
    exchange.api_error = None
    assert worker.evaluate()["status"] == "HOLDING"
    assert len(exchange.posts) == 1


def test_orderbook_http_freshness():
    client = DemoClient.__new__(DemoClient)
    client.key = None
    client.headers = lambda path: {}
    response = SimpleNamespace(
        status_code=200, elapsed=timedelta(seconds=1), headers={"Age": "4"},
        json=lambda: {"orderbook_fp": {}},
    )

    def get(url, **kwargs):
        assert url.startswith(DemoClient.BASE_URL)
        assert kwargs["allow_redirects"] is False
        return response

    client.session = SimpleNamespace(get=get)
    with pytest.raises(RuntimeError, match="STALE_DEMO_BOOK"):
        client.get("/markets/KXETH15M-TEST/orderbook")
    response.headers["Age"] = "0"
    assert client.get("/markets/KXETH15M-TEST/orderbook") == {"orderbook_fp": {}}



def test_emergency_cancels_only_a_verified_resting_bot_order(setup, monkeypatch):
    worker, exchange = setup
    arm(worker, monkeypatch)
    prediction(worker, exchange)
    exchange.leave_resting = True
    assert worker.evaluate()["status"] == "ORDER_RECONCILIATION_PENDING"
    assert not exchange.cancellations
    worker.control.update("EMERGENCY_STOP")
    assert worker.evaluate()["status"] == "EMERGENCY_STOP"
    assert exchange.cancellations == ["1"]
    assert len(exchange.posts) == 1

    exchange.orders.append({"status": "resting", "ticker": exchange.ticker})
    assert worker.evaluate()["reason"] == "RESTING_EXCHANGE_ORDER"
    assert exchange.cancellations == ["1"]
