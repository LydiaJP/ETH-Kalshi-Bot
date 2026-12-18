"""One V4 producer per paper worker. Never import historical rows as signals."""

from pathlib import Path
from threading import Thread, Event, Lock
from importlib.metadata import version
import json
import time

FILES = (
    "models/best_model_v4.joblib",
    "data/feature_columns_v4.csv",
    "data/training_dataset_v4.pkl",
    "data/holdout_predictions_v4.csv",
)


def load_engine():
    missing = [p for p in FILES if not Path(p).is_file()]
    if missing:
        raise FileNotFoundError("Missing " + ", ".join(missing))
    from src.live_prediction_engine import LivePredictionEngine, LiveFeatureEngineering

    engine = LivePredictionEngine()
    engine.validate_historical_predictions()
    if not engine.parity_passed:
        raise RuntimeError("Holdout parity failed")
    features = LiveFeatureEngineering()
    if features.feature_columns != engine.feature_columns:
        raise RuntimeError("Live V4 schema or column order mismatch")
    engine.feature_engine = features
    return engine


def waiting(features):
    status = features.eth_status
    if status and not status.get("ready"):
        return f"ETH buffer not ready, missing minutes {status.get('missing_1m_candles','unknown')}"
    path = features.kalshi_buffer.directory / "buffer_status.json"
    if path.exists():
        status = json.loads(path.read_text(encoding="utf-8"))
        if not status.get("ready"):
            return "Kalshi " + str(status.get("status", "waiting for candles"))
    return "Waiting for synchronized ETH and Kalshi completed minutes"


class EthProducer:
    def __init__(self):
        self.seen = frozenset()
        self.engine = None
        self.state = (None, "ETH V4 loading model and checking parity")
        self.lock = Lock()
        self.stop = Event()
        self.thread = Thread(target=self.run, daemon=True, name="eth-v4")

    def publish(self, record, message):
        with self.lock:
            self.state = (record, message)

    def snapshot(self):
        with self.lock:
            return self.state

    def refresh(self):
        features = self.engine.feature_engine
        features.kalshi_buffer.seen = self.seen
        record = self.engine.refresh()
        if record is not None:
            missing = (
                features.latest_features[self.engine.feature_columns].isna().iloc[0]
            )
            names = missing[missing].index.tolist()
            self.publish(
                dict(record, asset="ETH", source="live_v4", missing_names=names),
                "Ready",
            )
        else:
            previous, _ = self.snapshot()
            if (
                previous is None
                or previous["decision_time"]
                != features.completed_boundary().isoformat()
            ):
                self.publish(None, waiting(features))

    def run(self, once=False, retry_warmup=False):
        try:
            self.engine = load_engine()
            self.publish(
                None, "ETH V4 parity passed, synchronizing 30-day candle buffer"
            )
            while not self.stop.is_set():
                try:
                    self.refresh()
                except Exception as exc:
                    self.publish(
                        None, f"ETH live refresh {type(exc).__name__}: {exc}"[:400]
                    )
                # A cold 30-day download can span multiple minute boundaries.
                if retry_warmup and self.snapshot()[0] is None:
                    retry_warmup = False
                    print(self.snapshot()[1], "Retrying once after buffer warm-up.")
                    time.sleep(5)
                    continue
                if once or self.stop.wait(5):
                    break
        except Exception as exc:
            self.publish(None, f"ETH V4 startup {type(exc).__name__}: {exc}"[:400])
        finally:
            if self.engine is not None:
                features = self.engine.feature_engine
                features.eth_buffer.collector.session.close()
                features.kalshi_buffer.client.session.close()

    def close(self):
        self.stop.set()
        if self.thread.is_alive():
            self.thread.join(timeout=6)


def validate_live(p, market, now, age):
    from src.team import stamp

    if p.get("source") != "live_v4" or p.get("asset") != "ETH":
        raise ValueError("ETH requires a live V4 observation")
    if p["ticker"] != market["ticker"] or not p["ticker"].startswith("KXETH15M-"):
        raise ValueError(f"ETH ticker mismatch: {p['ticker']} vs {market['ticker']}")
    start, end = stamp(p["contract_start"]), stamp(p["contract_end"])
    if (
        (start, end) != (market["start"], market["end"])
        or end - start != 900
        or not start <= now < end
    ):
        raise ValueError("ETH contract window mismatch or expired")
    decision, received, generated, predicted = [
        stamp(p[key])
        for key in (
            "decision_time",
            "kalshi_received_at",
            "feature_generated_at",
            "timestamp",
        )
    ]
    if (
        not start < decision <= received <= generated <= predicted <= now
        or now - received > age
    ):
        raise ValueError(
            f"ETH stale or inconsistent observation, quote age {now-received}s"
        )
    if decision != (now - 10) // 60 * 60:
        raise ValueError(
            f"ETH waiting for current completed minute, observation age {now-decision}s"
        )
    if not (
        p.get("ready") is True
        and p.get("prediction_parity_passed") is True
        and p.get("mode") == "paper"
        and p.get("live_trading_enabled") is False
    ):
        raise ValueError("ETH readiness, parity or paper-mode check failed")


def diagnose(config):
    from src.team import inspect_market, KalshiClient

    for name in ("xgboost", "scikit-learn", "numpy", "pandas", "joblib"):
        try:
            print(name, version(name))
        except Exception:
            print(name, "distribution metadata unavailable")
    producer = EthProducer()
    producer.run(once=True, retry_warmup=True)
    record, reason = producer.snapshot()
    if not record:
        print(reason)
        return 1
    market = {}
    client = KalshiClient()
    try:
        inspect_market(client, "ETH", config["assets"]["ETH"], market)
        validate_live(record, market, int(time.time()), config["prediction_age"])
    except Exception as exc:
        print("Market alignment failed", exc)
        return 1
    finally:
        client.session.close()
    print(
        "V4 live alignment passed",
        record["ticker"],
        record["decision_time"],
        record["selected_model"],
        record["probability_selected"],
    )
    print("Missing inputs", record["missing_names"])
    return int(bool(record["missing_features"]))
