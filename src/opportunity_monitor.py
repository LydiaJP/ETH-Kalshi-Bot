import json
import os
import uuid
from pathlib import Path

from src.opportunity_engine import OpportunityEngine
from src.stream_execution import read_book, StreamUnavailable


class OpportunityMonitor:
    def __init__(self):

        self.engine = OpportunityEngine()

        self.directory = Path("data/live/opportunities")

        self.directory.mkdir(parents=True, exist_ok=True)

        self.latest_path = self.directory / "latest_opportunity.json"

        self.history_path = self.directory / "opportunity_history.jsonl"

        self.last_key = None

    def publish(self, result):

        temporary = self.directory / (uuid.uuid4().hex + ".tmp")

        try:
            temporary.write_text(
                json.dumps(result, indent=2, default=str, allow_nan=False),
                encoding="utf-8",
            )

            os.replace(temporary, self.latest_path)

        finally:
            temporary.unlink(missing_ok=True)

    def evaluate(self, db, prediction):

        now = db.risk.utc_now()

        result = {
            "timestamp": now.isoformat(),
            "status": "BLOCKED",
            "reason": "PREDICTION_UNAVAILABLE",
            "mode": "shadow",
            "live_trading_enabled": False,
            "order_placed": False,
            "opportunities": [],
            "best_opportunity": None,
        }

        if prediction is not None:
            try:
                book = read_book(prediction["ticker"], prediction["contract_end"])

                account = db.get_account("B5")

                result = self.engine.evaluate(prediction, book, account, db.risk)

                result["decision_time"] = prediction["decision_time"]

                result["account_balance"] = account["available_cash"]

            except StreamUnavailable as exc:
                result["reason"] = str(exc)

        result["timestamp"] = now.isoformat()

        result["portfolio"] = "B5"

        self.publish(result)

        if result["status"] == "READY":
            best = result.get("best_opportunity")

            if best:
                key = (
                    result["ticker"],
                    result["decision_time"],
                    best["side"],
                    best["action"],
                    best["entry_price"],
                    best["quantity"],
                )

                if key != self.last_key:
                    with self.history_path.open("a", encoding="utf-8") as file:
                        file.write(
                            json.dumps(result, default=str, allow_nan=False) + "\n"
                        )

                    self.last_key = key

        return result


MONITOR = None


def monitor_opportunities(db, prediction):

    global MONITOR

    if MONITOR is None:
        MONITOR = OpportunityMonitor()

    return MONITOR.evaluate(db, prediction)
