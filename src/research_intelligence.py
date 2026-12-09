"""Observe Demo data and public news without touching the execution transport."""
import json
import logging
import os
import sqlite3
from datetime import datetime, timedelta, timezone

import requests

from src.adaptive_learning import AdaptiveLearning, BASELINE, model_probability, scores
from src.demo_accounting import timestamp
from src.news_intelligence import NewsIntelligence
from src.reliable_io import atomic_json, read_json


def snapshot(path):
    try:
        return read_json(path)
    except (OSError, ValueError):
        return {}


def recent(value, now, maximum):
    try:
        return timedelta() <= now - timestamp(value) <= maximum
    except (TypeError, ValueError):
        return False


def prior_news(root, decision):
    # Stored publication and first-seen times are both enforced by this read.
    if not (root / "news.db").exists():
        return 0.0
    try:
        return NewsIntelligence.read_sentiment(root / "news.db", decision)
    except sqlite3.Error:
        return 0.0


def validated_decision(root, prediction, now):
    report = snapshot(root / "learning_status.json")
    values = scores(prediction)
    baseline = {"id": BASELINE["id"], "edge_buffer": 0.0, "early_stop": 0.50,
                "probability": prediction["probability_combined"]}
    if "combined" not in values or os.getenv("ETH_BOT_ADAPTIVE") == "0" or not recent(
        report.get("updated_at"), now, timedelta(minutes=10),
    ):
        return baseline
    model = report["news_champion"] or report["technical"]
    regime = prediction.get("learning_context", {}).get("regime", "UNKNOWN")
    news = prior_news(root, timestamp(prediction["timestamp"])) if model["kind"] == "news" else 0.0
    p = model_probability(model, values, regime, news)
    if model["kind"] == "baseline":
        return baseline
    return {"probability": p, "id": model["id"], "edge_buffer": model["edge_buffer"],
            "early_stop": model["early_stop"]}


def news_entry_pause(root, now):
    if os.getenv("ETH_BOT_NEWS_PAUSE", "1") != "1":
        return None
    report = snapshot(root / "news_status.json")
    if not recent(report.get("updated_at"), now, timedelta(minutes=5)):
        return None
    for event in report.get("events", []):
        separation = (timestamp(event["at"]) - now).total_seconds()
        if -180 <= separation <= 120:
            return event["title"]
    for row in report.get("headlines", []):
        if row["headline"] == report.get("unexpected_impact") and recent(
            row["ingested"], now, timedelta(minutes=5),
        ) and recent(row["published"], now, timedelta(minutes=15)):
            return row["headline"]
    return None


class ResearchIntelligence:
    def __init__(self, data, prediction, client, status_path=None):
        self.data = data
        self.root = data / "research"
        self.prediction = prediction
        self.client = client
        self.status_path = status_path or data / "worker_status.json"
        self.learner = AdaptiveLearning(self.root)
        self.news = NewsIntelligence(self.root)
        self.last_sample = None
        self.last_fee = None
        self.fee_market = None

    def collect(self, now):
        # Import locally to keep the core worker's CLI entry point independent.
        from src.demo_worker import DemoWorker, TICKER

        prediction = snapshot(self.prediction)
        if not (
            prediction.get("ready") is True and prediction.get("prediction_parity_passed") is True
            and recent(prediction.get("timestamp"), now, timedelta(seconds=30))
            and recent(prediction.get("decision_time"), now, timedelta(seconds=60))
            and isinstance(prediction.get("ticker"), str) and TICKER.fullmatch(prediction["ticker"])
        ):
            return
        ticker = prediction["ticker"]
        key = (ticker, prediction["decision_time"])
        if key == self.last_sample:
            return
        market = DemoWorker.fetch_market(self.client, ticker)
        if not DemoWorker.compatible(prediction, market, now):
            return
        if ticker != self.fee_market:
            self.last_fee = float(DemoWorker.get_fee_rate(self.client, market))
            self.fee_market = ticker
        book = self.client.get(f"/markets/{ticker}/orderbook")["orderbook_fp"]
        received = datetime.now(timezone.utc)
        if not recent(prediction["timestamp"], received, timedelta(seconds=30)):
            return
        bids = {side: DemoWorker.best_bid(book, side) for side in ("YES", "NO")}
        quotes = {}
        for side, opposite in (("YES", "NO"), ("NO", "YES")):
            if bids[side]:
                price, depth = bids[side]
                quotes[side + "_bid"] = [float(price), float(depth)]
            if bids[opposite]:
                price, depth = bids[opposite]
                quotes[side + "_ask"] = [float(1 - price), float(depth)]
        values = scores(prediction)
        if "combined" not in values:
            return
        context = prediction.get("learning_context", {})
        worker = snapshot(self.status_path)
        decision = worker.get("decision", {})
        if not isinstance(decision, dict):
            decision = {}
        decision_time = timestamp(prediction["timestamp"])
        sentiment = prior_news(self.root, decision_time)
        self.learner.observe({
            "ticker": ticker, "time": received.isoformat(), "close_time": prediction["contract_end"],
            "prediction_at": prediction["timestamp"], "quotes": quotes, "models": values,
            "regime": context.get("regime", "UNKNOWN"), "patterns": context.get("patterns", []),
            "news": sentiment, "fee_rate": self.last_fee,
            "strike": str(market["floor_strike"]), "event_ticker": market["event_ticker"],
            "decision": worker.get("action", worker.get("status", "WAIT")) if (
                worker.get("ticker") == ticker or decision.get("ticker") == ticker
            ) else "WAIT",
            "reason": worker.get("reason", worker.get("status")) if (
                worker.get("ticker") == ticker or decision.get("ticker") == ticker
            ) else "NO_OBSERVED_ORDER",
        })
        report = snapshot(self.learner.report_path)
        active = report.get("technical", BASELINE)
        challengers = report.get("candidate") or {}
        stage = {"timestamp": received.isoformat(), "ticker": ticker,
                 "technical_yes": model_probability(active, values, context.get("regime", "UNKNOWN"), 0)}
        for name in ("technical", "news"):
            model = challengers.get(name)
            if model:
                stage[name + "_challenger_yes"] = model_probability(
                    model, values, context.get("regime", "UNKNOWN"), sentiment,
                )
        atomic_json(self.root / "shadow_predictions.json", stage)
        self.last_sample = key

    def settle(self, now):
        from src.demo_worker import DemoWorker
        for ticker, sample in self.learner.pending(now):
            row = json.loads(sample)
            try:
                market = DemoWorker.fetch_market(self.client, ticker)
            except (OSError, RuntimeError, ValueError, requests.RequestException):
                continue
            if (
                market["status"] in ("settled", "finalized")
                and market["event_ticker"] == row["event_ticker"]
                and float(market["floor_strike"]) == float(row["strike"])
                and timestamp(market["close_time"]) == timestamp(row["close_time"])
            ):
                self.learner.label(ticker, market["result"], datetime.now(timezone.utc))

    def public_market_snapshot(self, now):
        from src.market_data import MarketData

        spot = MarketData()
        try:
            price = spot.get_current_price()
        finally:
            spot.session.close()
        markets = self.client.get_active_markets()
        tickers = [item["ticker"] for item in markets if item.get("status") == "active"]
        atomic_json(self.root / "market_status.json", {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "eth_spot": price, "ticker": tickers[0] if len(tickers) == 1 else None,
        })

    def run(self, stop, *, public_monitor=False):
        next_news = next_fit = next_market = datetime.min.replace(tzinfo=timezone.utc)
        log = logging.getLogger("demo_research")
        while not stop.is_set():
            now = datetime.now(timezone.utc)
            for action, due in (
                (self.collect, True), (self.settle, now >= next_fit),
                (self.public_market_snapshot, public_monitor and now >= next_market),
                (self.learner.refresh, now >= next_fit), (self.news.refresh, now >= next_news),
            ):
                if due:
                    try:
                        action(datetime.now(timezone.utc))
                    except (OSError, ValueError, RuntimeError, TypeError, KeyError, ArithmeticError,
                            sqlite3.Error, requests.RequestException) as error:
                        log.warning("%s failed: %s", action.__name__, type(error).__name__)
                        atomic_json(self.root / "research_health.json", {
                            "at": now.isoformat(), "stage": action.__name__, "error": type(error).__name__,
                        })
            if now >= next_fit:
                next_fit = now + timedelta(minutes=2)
            if now >= next_news:
                next_news = now + timedelta(minutes=2)
            if now >= next_market:
                next_market = now + timedelta(seconds=45)
            stop.wait(15)


def main():
    from pathlib import Path
    from threading import Event

    from src.kalshi_client import KalshiClient
    from src.reliable_io import worker_lock

    live = Path("data/live")
    client = KalshiClient()
    with worker_lock(live / "research" / "worker.lock"):
        research = ResearchIntelligence(
            live, live / "predictions" / "latest_prediction.json", client,
            status_path=live / "paper" / "status.json",
        )
        try:
            research.run(Event(), public_monitor=True)
        except KeyboardInterrupt:
            pass
        finally:
            client.session.close()


if __name__ == "__main__":
    main()
