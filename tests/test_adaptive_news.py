from datetime import datetime, timedelta, timezone
from email.utils import format_datetime

import pandas as pd

from src.adaptive_learning import AdaptiveLearning, BASELINE, model_probability, replay
from src.news_intelligence import NewsIntelligence, bls_events, feed_articles, fomc_events
from src.reliable_io import atomic_json, read_json
from src.research_intelligence import news_entry_pause, prior_news, validated_decision

T0 = datetime(2026, 11, 1, 13, tzinfo=timezone.utc)


def sample(i, at, y, *, reverse=False):
    strong = 0.94 if y != reverse else 0.06
    return {
        "ticker": f"KXETH15M-TEST-{i}", "time": at.isoformat(), "prediction_at": at.isoformat(),
        "close_time": (at + timedelta(minutes=10)).isoformat(), "regime": "RANGING/NORMAL",
        "patterns": ["Doji"], "news": 0.0, "fee_rate": 0.07,
        "models": {"combined": 0.56, "eth_only": strong, "kalshi_only": strong,
                   "market_correction": strong, "calibrated_market": strong},
        "quotes": {"YES_ask": [0.50, 5], "NO_ask": [0.52, 5]},
    }


def feed_contracts(learner, offset, start, days, per_day, *, wrong=False):
    for day in range(days):
        for slot in range(per_day):
            i = day * per_day + slot
            at = start + timedelta(days=day, minutes=slot * 15)
            row = sample(offset + i, at, bool(i % 2), reverse=wrong)
            learner.observe(row)
            learner.label(row["ticker"], "yes" if i % 2 else "no", at + timedelta(minutes=12))
    return start + timedelta(days=days)


def test_promote_only_after_independent_forward_window_and_rollback(tmp_path):
    learner = AdaptiveLearning(tmp_path)
    start = feed_contracts(learner, 0, T0, 8, 30)
    report = learner.refresh(start)
    assert report["technical"]["id"] == BASELINE["id"]
    assert report["candidate"]["fit_at"] == start.isoformat()
    assert report["forward_contracts"] == 0
    assert learner.refresh(start + timedelta(minutes=5))["technical"]["id"] == BASELINE["id"]

    partial = feed_contracts(learner, 1000, start + timedelta(hours=1), 4, 30)
    assert learner.refresh(partial)["technical"]["id"] == BASELINE["id"]
    finish = feed_contracts(learner, 2000, partial, 4, 30)
    promoted = learner.refresh(finish)
    assert promoted["technical"]["kind"] == "technical"
    assert promoted["latest_validation"]["technical"]["trades"] >= 30
    assert promoted["latest_validation"]["technical"]["pnl"] > 0
    assert promoted["latest_validation"]["technical"]["brier"] < promoted["latest_validation"]["incumbent"]["brier"]
    assert promoted["patterns"][0]["settled"] >= 20

    settings = {f"probability_{key}": value for key, value in sample(1, finish, True)["models"].items()}
    settings["timestamp"] = finish.isoformat()
    assert validated_decision(tmp_path, settings, finish)["probability"] > 0.7

    degraded = feed_contracts(learner, 3000, finish + timedelta(hours=1), 8, 20, wrong=True)
    result = learner.refresh(degraded)
    assert result["technical"]["id"] == BASELINE["id"]
    assert any(event["event"] == "technical_rollback" for event in result["history"])


def test_shadow_never_used_without_promotion(tmp_path):
    settings = {"probability_combined": 0.54, "timestamp": T0.isoformat()}
    atomic_json(tmp_path / "learning_status.json", {
        "updated_at": T0.isoformat(), "technical": BASELINE, "news_champion": None,
        "candidate": {"news": {"id": "experimental"}},
    })
    assert validated_decision(tmp_path, settings, T0)["probability"] == 0.54


def test_replay_refuses_thin_book_and_requires_later_exit_quote():
    row = sample(1, T0, True)
    row["outcome"] = 1
    row["exit_quotes"] = [{"YES_bid": [0.20, 2]}, {"YES_bid": [0.30, 0.5]}]
    assert replay(BASELINE, row, 0.94) > 0  # Thin bid did not create an executable sale.
    row["exit_quotes"].append({"YES_bid": [0.30, 2]})
    assert replay(BASELINE, row, 0.94) < 0
    row["quotes"]["YES_ask"][1] = 0.75
    assert replay(BASELINE, row, 0.94) is None


def rss(title, published):
    return f"<rss><channel><item><title>{title}</title><pubDate>{format_datetime(published)}</pubDate></item></channel></rss>".encode()


def test_news_first_seen_dedup_decay_and_expiring_pause(tmp_path):
    news = NewsIntelligence(tmp_path)
    title = "Ethereum exchange hacked and ETH stolen"
    ingest = T0 + timedelta(minutes=2)
    rows = list(feed_articles(rss(title, T0), "Verified source", 1.0, ingest))
    news.store(rows)
    news.store(list(feed_articles(rss(title, T0), "Syndicated source", 0.70, ingest + timedelta(seconds=2))))
    assert prior_news(tmp_path, T0 + timedelta(minutes=1)) == 0
    at = ingest + timedelta(seconds=3)
    active = news.as_of(at)
    assert len(active["headlines"]) == 1
    assert active["sentiment"] < 0
    assert abs(news.as_of(ingest + timedelta(minutes=30))["sentiment"]) < abs(active["sentiment"])
    atomic_json(news.status_path, {**active, "updated_at": at.isoformat(), "events": []})
    assert news_entry_pause(tmp_path, at) == title
    assert news_entry_pause(tmp_path, at + timedelta(minutes=6)) is None
    assert list(feed_articles(rss("Ethereum news from tomorrow", T0 + timedelta(days=1)), "Fixture", 1, at)) == []


def test_calendars_and_five_forward_reactions(tmp_path):
    bls = b"BEGIN:VEVENT\nDTSTART;TZID=US-Eastern:20261209T083000\nSUMMARY:Consumer Price Index\nEND:VEVENT"
    assert next(bls_events(bls))["at"] == "2026-12-09T13:30:00+00:00"
    fed = b'2026 FOMC Meetings<div class="fomc-meeting__month"><strong>December</strong></div><div class="fomc-meeting__date">8-9*</div>'
    assert next(fomc_events(fed))["at"] == "2026-12-09T19:00:00+00:00"
    candles = tmp_path / "candles.csv"
    times = [T0 + timedelta(minutes=i - 1) for i in range(31)]
    pd.DataFrame({"timestamp": times, "close": list(range(100, 131))}).to_csv(candles, index=False)
    news = NewsIntelligence(tmp_path, candles)
    news.store(list(feed_articles(rss("Ethereum rally", T0), "Fixture", 1, T0)))
    stats, _ = news.correlation(T0 + timedelta(minutes=5))
    assert [item["observations"] for item in stats] == [1, 1, 1, 0, 0]
    stats, _ = news.correlation(T0 + timedelta(minutes=30))
    assert [item["minutes"] for item in stats] == [1, 3, 5, 15, 30]
    assert all(item["observations"] == 1 for item in stats)
    assert all(item["sentiment_correlation"] is None for item in stats)  # No small-sample claims.


def test_shadow_news_coefficient_is_learned(tmp_path):
    from src.adaptive_learning import fit_news

    rows = []
    for i in range(200):
        sign = -1 if i % 2 else 1
        row = sample(i, T0, sign == 1)
        row.update(outcome=int(sign == 1), news=0.75 * sign)
        rows.append(row)
    challenger = fit_news(rows, BASELINE, "news-test")
    assert challenger["news_weight"] > 0
    assert model_probability(challenger, {"combined": 0.56}, "UNKNOWN", 0.75) > 0.56
    assert model_probability(challenger, {"combined": 0.56}, "UNKNOWN", -0.75) < 0.56


def test_v4_record_preserves_model_and_contract_metadata():
    from types import SimpleNamespace

    import numpy as np

    from src.live_prediction_engine import LivePredictionEngine

    at = pd.Timestamp(T0)
    decision = at - pd.Timedelta(seconds=10)
    engine = LivePredictionEngine.__new__(LivePredictionEngine)
    engine.utc_now = lambda: at
    engine.feature_engine = SimpleNamespace(completed_boundary=lambda: decision)
    engine.feature_columns = ["kalshi_probability"]
    engine.selected_model = "Combined"
    engine.parity_passed = True
    engine.predict = lambda frame: {name: np.array([0.8]) for name in engine.MODEL_NAMES}
    market = {
        "ready": True, "live_trading_enabled": False, "ticker": "KXETH15M-RESEARCH-TEST",
        "generated_at": at.isoformat(), "decision_time": decision.isoformat(),
        "contract_start": (at - pd.Timedelta(minutes=3)).isoformat(),
        "contract_end": (at + pd.Timedelta(minutes=12)).isoformat(),
        "kalshi_received_at": at.isoformat(), "reference_price": 3001, "strike_price": 3000,
        "distance_from_strike": 1, "minutes_remaining_at_candle": 12,
        "yes_ask": .51, "no_ask": .51, "spread": .02, "statistical_probability": .56,
        "processing_seconds": .01, "market_type": "binary", "event_ticker": "KXETH15M-RESEARCH",
        "strike_type": "greater_or_equal", "contract_rules": ["rule text", "details"],
    }
    frame = pd.DataFrame([{"ticker": market["ticker"], "timestamp": decision,
                           "valid_quote": True, "kalshi_probability": 0.50}])
    record = engine.build_prediction_record(market, frame)
    assert record["probability_combined"] == 0.8
    assert record["contract_rules"] == market["contract_rules"]
    assert record["prediction_parity_passed"] and not record["live_trading_enabled"]
