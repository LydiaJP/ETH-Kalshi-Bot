from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pandas as pd
import pytest

from src.live_kalshi_buffer import LiveKalshiBuffer
from src.paper_trader import ACCOUNT, PaperTrader, paper_settings
from src.prediction_freshness import current_prediction
from src.trading_control import TradingControl

D = Decimal
START = datetime(2026, 12, 9, 16, 0, tzinfo=timezone.utc)
TICKER = "KXETH15M-TEST-ONE"


class PublicMarket:
    def __init__(self):
        self.ticker = TICKER
        self.start = START
        self.state = "active"
        self.outcome = ""
        self.yes = [["0.35", "10.00"]]
        self.no = [["0.55", "10.00"]]

    def get_market(self, ticker):
        assert ticker == self.ticker
        return {
            "ticker": ticker, "market_type": "binary", "status": self.state,
            "open_time": self.start.isoformat(), "close_time": (self.start + timedelta(minutes=15)).isoformat(),
            "strike_type": "greater_or_equal", "floor_strike": "1525.85", "exchange_index": 2,
            "price_ranges": [{"start": "0", "end": "1", "step": ".001"}], "result": self.outcome,
        }

    def get_orderbook(self, ticker):
        assert ticker == self.ticker
        return {"orderbook_fp": {"yes_dollars": self.yes, "no_dollars": self.no}}

    def get_series(self):
        return {"ticker": "KXETH15M", "fee_type": "quadratic", "fee_multiplier": 1}


def prediction(ticker=TICKER, start=START, probability="0.90"):
    return {
        "ready": True, "prediction_parity_passed": True, "mode": "paper", "live_trading_enabled": False,
        "ticker": ticker, "contract_start": start.isoformat(), "strike_price": "1525.85",
        "decision_time": (start + timedelta(minutes=2)).isoformat(),
        "timestamp": (start + timedelta(minutes=2, seconds=10)).isoformat(),
        "contract_end": (start + timedelta(minutes=15)).isoformat(), "probability_combined": probability,
    }


@pytest.fixture
def setup(tmp_path, monkeypatch):
    control = TradingControl(tmp_path / "demo_execution" / "demo_control.db")
    # The Demo worker's state is unhealthy and its position is awaiting settlement.
    demo_status = control.path.parent / "worker_status.json"
    demo_status.write_text('{"status":"AWAITING_SETTLEMENT","positions":[{"ticker":"KXETH15M-DEMO"}]}')
    market = PublicMarket()
    now = [START + timedelta(minutes=2, seconds=15)]
    trader = PaperTrader(control, {"paper_trading": {"starting_balance": 110}},
                         tmp_path / "paper", market, lambda: now[0])
    monkeypatch.setattr(trader.ledger, "now", lambda: now[0].isoformat())
    return trader, control, market, now, demo_status


def test_fresh_until_next_completed_minute_and_stale_on_rollover():
    record = prediction()
    assert current_prediction(record, START + timedelta(minutes=3, seconds=8))
    assert not current_prediction(record, START + timedelta(minutes=3, seconds=10))
    assert not current_prediction(record, START + timedelta(minutes=15))
    assert not current_prediction(dict(record, probability_combined="NaN"), START + timedelta(minutes=2, seconds=15))


def test_paper_entry_partial_stop_settlement_and_demo_isolation(setup, monkeypatch):
    trader, control, market, now, demo_status = setup
    saved_demo = demo_status.read_bytes()
    assert trader.cycle(prediction())["status"] == "PAPER_PAUSED"
    control.update("SELECT_DEMO")
    control.update("DEMO_START")
    assert trader.cycle(prediction())["status"] == "PAPER_PAUSED"
    control.update("SELECT_PAPER")
    control.update("PAPER_START")
    entry = trader.cycle(prediction())
    assert entry["status"] == "PAPER_BUY"
    assert entry["milestone_reached"]
    assert D(entry["decision"]["estimated_cost"]) <= 3
    assert D(entry["decision"]["net_edge"]) >= D(".075")
    assert entry["decision"]["side"] == "YES"
    control.update("PAUSE")
    market.yes = [["0.10", ".50"]]
    now[0] += timedelta(seconds=5)
    partial = trader.cycle()
    assert partial["status"] == "PAPER_SELL"
    assert D(partial["decision"]["quantity"]) == D(".50")
    assert partial["positions"]

    resumed = PaperTrader(control, {"paper_trading": {"starting_balance": 110}},
                          trader.directory, market, lambda: now[0])
    monkeypatch.setattr(resumed.ledger, "now", lambda: now[0].isoformat())
    control.update("EMERGENCY_STOP")
    assert resumed.cycle()["status"] == "PAPER_EMERGENCY_POSITION_OPEN"
    market.state, market.outcome = "finalized", "NO"
    now[0] = START + timedelta(minutes=16)
    result = resumed.cycle()
    assert result["status"] == "PAPER_SETTLEMENT"
    assert not result["positions"]
    assert D(result["daily_losses"]) <= 3
    assert resumed.ledger.reconcile(ACCOUNT)["reconciled"]
    assert resumed.cycle()["status"] == "PAPER_PAUSED"
    assert demo_status.read_bytes() == saved_demo


def test_no_entry_poor_edge_wrong_contract_and_one_per_contract(setup):
    trader, control, market, now, _ = setup
    control.update("PAPER_START")
    assert trader.cycle(prediction(probability=".51"))["status"] == "NO_EXECUTABLE_PAPER_EDGE"
    assert trader.cycle(dict(prediction(), strike_price="1524"))["status"] == "PAPER_PREDICTION_MARKET_MISMATCH"
    assert trader.cycle(prediction(probability=".05"))["decision"]["side"] == "NO"
    market.no = [[".10", "10"]]
    assert trader.cycle()["status"] == "PAPER_SELL"
    assert trader.cycle(prediction(probability=".05"))["status"] == "PAPER_CONTRACT_ALREADY_TRADED"
    assert len([row for row in trader.read_account()[1] if row["event_type"] == "PURCHASE"]) == 1


def test_daily_and_cumulative_loss_config_and_recovery(setup):
    trader, control, market, now, _ = setup
    trader.settings.update(daily_loss=D("1"), cumulative_loss=D("1"))
    control.update("PAPER_START")
    entry = trader.cycle(prediction())
    assert D(entry["decision"]["estimated_cost"]) <= 1
    market.state, market.outcome = "settled", "NO"
    now[0] = START + timedelta(minutes=16)
    result = trader.cycle()
    loss = D(result["cumulative_losses"])
    assert 0 < loss <= 1
    trader.settings["cumulative_loss"] = loss
    trader.settings["daily_loss"] = loss
    market.state, market.ticker, market.start = "active", "KXETH15M-TEST-TWO", START + timedelta(minutes=15)
    now[0] = market.start + timedelta(minutes=2, seconds=15)
    assert trader.cycle(prediction(market.ticker, market.start))["status"] == "PAPER_LOSS_LIMIT_REACHED"
    market.start += timedelta(days=1)
    now[0] += timedelta(days=1)
    assert trader.cycle(prediction(market.ticker, market.start))["status"] == "PAPER_LOSS_LIMIT_REACHED"
    for key, value in (("max_allocation", ".11"), ("daily_loss", "3.01"), ("cumulative_loss", "5.01"),
                       ("minimum_edge", ".07"), ("stop_loss", ".55")):
        with pytest.raises(ValueError):
            paper_settings({"paper_trading": {key: value}})


def test_rollover_ignores_expired_listing_and_accepts_new_contract():
    market = PublicMarket()
    before = market.get_market(TICKER)
    market.start += timedelta(minutes=15)
    market.ticker = "KXETH15M-TEST-TWO"
    after = market.get_market(market.ticker)

    class Listing:
        def get_active_markets(self):
            return [before, after]

    buffer = LiveKalshiBuffer.__new__(LiveKalshiBuffer)
    buffer.client = Listing()
    buffer.utc_now = lambda: pd.Timestamp(START + timedelta(minutes=14, seconds=59))
    assert buffer.discover_contract()["ticker"] == TICKER
    buffer.utc_now = lambda: pd.Timestamp(START + timedelta(minutes=15))
    assert buffer.discover_contract()["ticker"] == market.ticker



def test_checkout_environment_and_paper_gate(tmp_path, monkeypatch):
    import os
    from src.local_environment import load_local_environment

    for key in ("BOT_CONTROL_PASSWORD", "KALSHI_DEMO_AUTOMATION", "ETH_BOT_SERVICE_PROFILE"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("BOT_CONTROL_PASSWORD", "fixture-inherited")
    monkeypatch.setenv("ETH_BOT_SERVICE_PROFILE", "paper")
    (tmp_path / ".env").write_text("BOT_CONTROL_PASSWORD=fixture-local\nKALSHI_DEMO_AUTOMATION=1\n")
    load_local_environment(tmp_path)
    assert os.environ["BOT_CONTROL_PASSWORD"] == "fixture-local"
    assert os.environ["KALSHI_DEMO_AUTOMATION"] == "0"


def test_prediction_history_retains_existing_column_order(tmp_path):
    from src.live_prediction_engine import LivePredictionEngine

    engine = LivePredictionEngine.__new__(LivePredictionEngine)
    engine.directory = engine.archive_directory = tmp_path
    history = tmp_path / "prediction_history.csv"
    history.write_text("decision_time,ticker\nold,KXETH15M-OLD\n")
    engine.save_prediction(prediction())
    saved = pd.read_csv(history)
    assert list(saved.columns) == ["decision_time", "ticker"]
    assert list(saved.ticker) == ["KXETH15M-OLD", TICKER]
    assert not (tmp_path / "prediction_status.json").exists()


def test_dashboard_settings_and_funding_preserve_losses(setup):
    from src.paper_trader import adjust_paper_cash

    trader, control, market, now, _ = setup
    control.update("PAPER_START")
    assert trader.cycle(prediction())["status"] == "PAPER_BUY"
    with pytest.raises(RuntimeError, match="Pause"):
        adjust_paper_cash(control, trader.ledger.path, 50, control.status()["updated_at"])
    control.update("PAUSE")
    with pytest.raises(RuntimeError, match="position"):
        adjust_paper_cash(control, trader.ledger.path, 50, control.status()["updated_at"])
    market.state, market.outcome = "settled", "NO"
    now[0] = START + timedelta(minutes=16)
    closed = trader.cycle()
    revision = control.status()["updated_at"]
    adjust_paper_cash(control, trader.ledger.path, 50, revision)
    assert adjust_paper_cash(control, trader.ledger.path, 50, revision) == 0
    control.configure_paper({"max_allocation": ".05", "daily_loss": "1"}, expected_updated_at=revision)
    report = trader.cycle()
    assert D(report["available_cash"]) == 50
    assert report["realized_pnl"] == closed["realized_pnl"]
    assert report["cumulative_losses"] == closed["cumulative_losses"]
    assert D(report["net_funding"]) < 0
    assert report["history"][0]["event_type"] == "PAPER_FUNDING"
    assert report["settings"]["max_allocation"] == "0.05"
    assert not control.status()["enabled"]
    assert trader.ledger.reconcile(ACCOUNT)["reconciled"]
