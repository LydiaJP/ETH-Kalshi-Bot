"""Isolated V4 integration fixtures. No private files, network, or production training."""

import json
import logging
import tempfile
import unittest
import io
from contextlib import chdir, closing, redirect_stdout
from pathlib import Path
from unittest.mock import patch, Mock

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from src import team, team_eth
from src.live_feature_engineering import LiveFeatureEngineering as Features
from src.live_prediction_engine import LivePredictionEngine as Engine

BOUNDARY = pd.Timestamp("2026-01-01T00:12Z")
NOW = BOUNDARY + pd.Timedelta(seconds=22)
T = int(NOW.timestamp())
TICKER = "KXETH15M-FIXTURE"
CONTRACT = dict(
    ticker=TICKER,
    contract_start=BOUNDARY.floor("15min"),
    contract_end=BOUNDARY.ceil("15min"),
    strike_price=2000.0,
)
MARKET = dict(
    ticker=TICKER,
    start=int(CONTRACT["contract_start"].timestamp()),
    end=int(CONTRACT["contract_end"].timestamp()),
    UP=0.45,
    DOWN=0.56,
    UPDepth=10,
    DOWNDepth=10,
    quoted=T,
    spread=0.01,
)


def inputs():
    rng = np.random.default_rng(42)
    price = 2000 + rng.normal(size=12000).cumsum()
    candles = pd.DataFrame(
        dict(
            open=price,
            high=price + 2,
            low=price - 2,
            close=price + 0.3,
            volume=rng.uniform(1, 20, len(price)),
        ),
        index=pd.date_range(
            end=BOUNDARY, periods=len(price) + 1, freq="min", name="timestamp"
        )[:-1],
    )
    mid = np.linspace(0.4, 0.5, 12)
    quotes = pd.DataFrame(
        dict(
            timestamp=pd.date_range(end=BOUNDARY, periods=12, freq="min"),
            ticker=TICKER,
            market_midpoint=mid,
            spread=0.02,
            volume=np.arange(12) + 10,
            open_interest=np.arange(12) + 100,
            price_open=mid - 0.01,
            price_close=mid,
            price_low=mid - 0.02,
            price_high=mid + 0.02,
            valid_quote=True,
            yes_bid_close=mid - 0.01,
            yes_ask_close=mid + 0.01,
            no_bid_close=0.99 - mid,
            no_ask_close=1.01 - mid,
        )
    )
    return candles, quotes


def seed(features, candles, quotes, contract=CONTRACT, now=NOW):
    features.eth_buffer.buffer = candles
    features.eth_buffer.rebuild_timeframes(now.floor("min"))
    b = features.kalshi_buffer
    b.activate_contract(contract)
    b.features, b.feature_columns = features.market_engineer.build_market_features(
        quotes
    )
    features.kalshi_status = {"received_at": now.isoformat()}
    features.refresh_buffers = Mock(return_value=contract)


def fixture_files():
    # Derive an isolated test schema from the actual indicator implementations.
    Path("data").mkdir()
    Path("models").mkdir()
    schema = Path("data/feature_columns_v4.csv")
    pd.DataFrame({"feature": [f"temp{i}" for i in range(566)]}).to_csv(
        schema, index=False
    )
    f = Features()
    candles, quotes = inputs()
    seed(f, candles, quotes)
    original = f.build_contract_features

    def capture(dataset, prices):
        row = original(dataset, prices)
        f.eth_feature_columns = f.eth_engineer.get_feature_columns(row)
        return row

    f.build_contract_features = capture
    eth = f.build_eth_features(CONTRACT, BOUNDARY)
    market, cols = f.get_market_features(CONTRACT, BOUNDARY)
    cross = f.market_engineer.build_cross_market_features(
        eth.merge(market, on=["ticker", "timestamp"])
    )
    names = f.eth_feature_columns + cols + list(cross.columns)
    pd.DataFrame({"feature": names}).to_csv(schema, index=False)
    f.kalshi_buffer.client.session.close()
    f.eth_buffer.collector.session.close()

    # Tiny disposable classifier and calibration fixture, unrelated to real weights.
    columns = ["kalshi_probability", "kalshi_spread"]
    X = pd.DataFrame([[0.1, 0.01], [0.9, 0.02]] * 8, columns=columns)
    y = [0, 1] * 8
    model = XGBClassifier(n_estimators=2, n_jobs=1).fit(X, y)
    cal = LogisticRegression().fit([[-1], [1]], [0, 1])
    cal.intercept_[:] = 4
    bundle = dict(
        version=4,
        series_ticker="KXETH15M",
        contract_interval_minutes=15,
        target_type="actual_kalshi_outcome",
        market_correction_uses_base_margin=True,
        selected_model="Combined",
        probability_clip=[0.0001, 0.9999],
        models=dict.fromkeys(Engine.ML_MODELS, model),
        calibrators=dict.fromkeys(Engine.MODEL_NAMES, cal),
        selected_features=dict.fromkeys(Engine.ML_MODELS, columns),
    )
    joblib.dump(bundle, team_eth.FILES[0])
    historical = pd.DataFrame([[0.2] * len(names)], columns=names)
    saved = pd.DataFrame(dict(timestamp=["2024-01-01T00:00Z"], ticker=["EXPIRED"]))
    for name, values in Engine().predict(historical).items():
        saved["probability_" + name.lower().replace(" ", "_")] = values
    historical.assign(timestamp=saved.timestamp, ticker=saved.ticker).to_pickle(
        team_eth.FILES[2]
    )
    saved.to_csv(team_eth.FILES[3], index=False)
    return candles, quotes


class V4Pipeline(unittest.TestCase):
    def test_flat_candle_ages_out(self):
        with tempfile.TemporaryDirectory() as temp, chdir(temp), redirect_stdout(
            io.StringIO()
        ), patch("logging.FileHandler", return_value=logging.NullHandler()):
            candles, quotes = fixture_files()
            features = Features()
            try:
                for offset in (1, 20, 21):
                    bars = candles.copy()
                    bars.loc[bars.index[-offset], ["high", "low", "close"]] = (
                        bars.open.iloc[-offset]
                    )
                    seed(features, bars, quotes)
                    if offset <= 20:
                        with self.assertRaisesRegex(RuntimeError, "flat 1m candle"):
                            features.build_eth_features(CONTRACT, BOUNDARY)
                    else:
                        row = features.build_eth_features(CONTRACT, BOUNDARY)
                        self.assertTrue(
                            np.isfinite(
                                row["tf_1m_structure_volume_pressure_20"].iloc[0]
                            )
                        )
            finally:
                features.kalshi_buffer.client.session.close()
                features.eth_buffer.collector.session.close()

    def test_live_to_paper(self):
        config = team.read("team.json")
        config["assets"]["BTC"]["enabled"] = False
        with tempfile.TemporaryDirectory() as temp, chdir(temp), redirect_stdout(
            io.StringIO()
        ), patch.object(Features, "utc_now", return_value=NOW), patch.object(
            Engine, "utc_now", return_value=NOW
        ), patch(
            "logging.FileHandler", return_value=logging.NullHandler()
        ):
            candles, quotes = fixture_files()
            producer = team_eth.EthProducer()
            producer.engine = team_eth.load_engine()
            f = producer.engine.feature_engine
            seed(f, candles, quotes)
            producer.refresh()
            producer.refresh()
            record, _ = producer.snapshot()
            self.assertEqual(record["ticker"], TICKER)
            self.assertEqual(record["missing_features"], 0)
            self.assertEqual(
                f.latest_features.columns[-566:].tolist(),
                producer.engine.feature_columns,
            )
            f.kalshi_buffer.client.session.close()
            f.eth_buffer.collector.session.close()
            with closing(team.connect()) as db, patch.object(
                team.time, "time", return_value=T
            ), patch.object(
                team,
                "inspect_market",
                side_effect=lambda client, a, c, x: x.update(MARKET),
            ), patch.object(
                team, "candles", return_value=pd.DataFrame({"c": [1, 2]})
            ), patch.object(
                team,
                "technical",
                return_value=dict(bar=T - 82, regime="Sideways", RSI=50),
            ):
                team.cycle(db, config, [], producer)
                result = json.loads(
                    db.execute("select payload from journal where a='ETH'").fetchone()[
                        0
                    ]
                )
                self.assertEqual(result["decision"], "Paper UP", result)
                self.assertEqual(len(result["methods"]), 6)
                self.assertEqual(result["prob"], record["probability_selected"])
                self.assertEqual(
                    db.execute("select ticker from trades").fetchone()[0], TICKER
                )
                client = Mock()
                client.get_market.return_value = dict(
                    ticker=TICKER, status="finalized", result="yes"
                )
                with patch.object(team.time, "time", return_value=T + 200):
                    team.settle(db, client)
                self.assertGreater(
                    db.execute("select pnl from trades").fetchone()[0], 0
                )
            producer.publish(
                dict(record, missing_features=1, missing_names=["kalshi_momentum_5"]),
                "Ready",
            )
            proposal = MARKET.copy()
            with self.assertRaisesRegex(ValueError, "missing inputs"):
                team.forecast(
                    "ETH", config["assets"]["ETH"], proposal, T, config, producer
                )
            self.assertNotIn("chief", proposal)
            self.assertEqual(proposal["prob"], record["probability_selected"])
            for change in [
                dict(ticker="KXETH15M-OLD"),
                dict(source="holdout"),
                dict(prediction_parity_passed=False),
                dict(timestamp="2024-01-01T00:00Z"),
                dict(contract_end=NOW.isoformat()),
                dict(live_trading_enabled=True),
            ]:
                with self.assertRaises(ValueError):
                    team_eth.validate_live(dict(record, **change), MARKET, T, 90)
            with self.assertRaises(ValueError):
                team_eth.validate_live(record, MARKET, T + 60, 90)
            # Keep one producer and engine alive across two contract changes.
            previous = record
            for minutes in (15, 30):
                delta = pd.Timedelta(minutes=minutes)
                now = NOW + delta
                ticker = f"{TICKER}-{minutes}"
                contract = dict(
                    CONTRACT,
                    ticker=ticker,
                    contract_start=CONTRACT["contract_start"] + delta,
                    contract_end=CONTRACT["contract_end"] + delta,
                )
                market = dict(
                    MARKET,
                    ticker=ticker,
                    start=MARKET["start"] + minutes * 60,
                    end=MARKET["end"] + minutes * 60,
                    quoted=int(now.timestamp()),
                )
                with patch.object(Features, "utc_now", return_value=now), patch.object(
                    Engine, "utc_now", return_value=now
                ):
                    seed(
                        f,
                        candles.shift(minutes, freq="min"),
                        quotes.assign(
                            timestamp=quotes.timestamp + delta, ticker=ticker
                        ),
                        contract,
                        now,
                    )
                    producer.refresh()
                    current, reason = producer.snapshot()
                    self.assertIsNotNone(current, reason)
                    with self.assertRaisesRegex(ValueError, "ticker mismatch"):
                        team_eth.validate_live(
                            previous, market, int(now.timestamp()), 90
                        )
                    team_eth.validate_live(current, market, int(now.timestamp()), 90)
                    self.assertEqual(current["missing_features"], 0)
                    self.assertEqual(len(team.probabilities(current)), 6)
                    previous = current
            saved = pd.read_csv(team_eth.FILES[3])
            saved["probability_combined"] = 0.0
            saved.to_csv(team_eth.FILES[3], index=False)
            with self.assertRaisesRegex(RuntimeError, "parity failed"):
                team_eth.load_engine()

    def test_background_refresh_replaces_expired_snapshot(self):
        from threading import Event

        refreshed = Event()
        engine = Mock()
        producer = team_eth.EthProducer()

        def refresh():
            producer.publish({"decision_time": "first"}, "Ready")
            refreshed.set()

        with patch.object(team_eth, "load_engine", return_value=engine), patch.object(
            producer, "refresh", side_effect=refresh
        ):
            producer.thread.start()
            try:
                self.assertTrue(refreshed.wait(5))
                self.assertEqual(producer.snapshot()[0]["decision_time"], "first")
            finally:
                producer.close()
        engine.feature_engine.completed_boundary.return_value = BOUNDARY
        engine.refresh.return_value = None
        with patch.object(team_eth, "waiting", return_value="New minute"):
            producer.refresh()
        self.assertEqual(producer.snapshot(), (None, "New minute"))
        engine.feature_engine.eth_buffer.collector.session.close.assert_called_once()

    def test_no_disk_fallback(self):
        with patch.object(team, "read", side_effect=AssertionError("Disk fallback")):
            with self.assertRaisesRegex(ValueError, "loading"):
                team.forecast("ETH", {}, MARKET.copy(), T, {}, team_eth.EthProducer())
