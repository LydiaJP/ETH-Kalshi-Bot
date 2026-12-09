
import json
import math
import time
from pathlib import Path
from datetime import datetime, timezone

import pandas as pd
import numpy as np

from src.kalshi_client import KalshiClient


class RealtimeEvaluation:

    ROOT = Path("data/live/realtime")
    OUTPUT = Path("data/realtime_evaluation")

    def __init__(self):
        self.OUTPUT.mkdir(parents=True, exist_ok=True)
        self.client = KalshiClient()

    @staticmethod
    def now():
        return datetime.now(timezone.utc)

    @staticmethod
    def read_jsonl(path):
        records = []

        if not path.exists():
            return records

        with path.open(encoding="utf-8") as file:
            for line in file:
                try:
                    records.append(json.loads(line))
                except ValueError:
                    continue

        return records

    def load_settlements(self):
        path = self.OUTPUT / "settlements.json"

        if path.exists():
            return json.loads(
                path.read_text(encoding="utf-8")
            )

        return {}

    def save_settlements(self, settlements):
        path = self.OUTPUT / "settlements.json"
        temporary = path.with_suffix(".tmp")

        temporary.write_text(
            json.dumps(settlements, indent=2),
            encoding="utf-8",
        )

        temporary.replace(path)

    def load_predictions(self):

        records = self.read_jsonl(
            self.ROOT / "prediction_history.jsonl"
        )

        valid = []

        for row in records:

            try:
                if (
                    row.get("status") != "READY"
                    or row.get("mode") != "research_only"
                    or row.get("live_trading_enabled") is not False
                    or row.get("execution_authorized") is not False
                ):
                    continue

                decision = pd.Timestamp(row["decision_time"])
                generated = pd.Timestamp(row["timestamp"])
                end = pd.Timestamp(row["contract_end"])
                eth_time = pd.Timestamp(row["eth_received_at"])
                book_time = pd.Timestamp(row["book_received_at"])

                if not (
                    eth_time <= decision <= generated < end
                    and book_time <= decision
                    and (end - decision).total_seconds() > 60
                    and 0 <= (decision - eth_time).total_seconds() <= 3
                    and 0 <= (decision - book_time).total_seconds() <= 2
                ):
                    continue

                probabilities = row["probabilities"]

                if not all(
                    math.isfinite(float(p))
                    and 0 <= float(p) <= 1
                    for p in probabilities.values()
                ):
                    continue

                valid.append(row)

            except (ValueError, KeyError, TypeError):
                continue

        if not valid:
            return pd.DataFrame()

        return (
            pd.DataFrame(valid)
            .drop_duplicates(
                ["ticker", "decision_time"]
            )
            .sort_values("decision_time")
        )

    def update_settlements(self, predictions):

        settlements = self.load_settlements()

        if predictions.empty:
            return settlements

        contracts = predictions[
            ["ticker", "contract_end"]
        ].drop_duplicates()

        for row in contracts.itertuples(index=False):

            if row.ticker in settlements:
                continue

            if pd.Timestamp(row.contract_end) > self.now():
                continue

            try:
                market = self.client.get_market(row.ticker)

                if market.get("ticker") != row.ticker:
                    continue

                if market.get("status") not in (
                    "finalized",
                    "settled",
                ):
                    continue

                outcome = str(
                    market.get("result", "")
                ).upper()

                if outcome not in ("YES", "NO"):
                    continue

                settlements[row.ticker] = {
                    "ticker": row.ticker,
                    "outcome": outcome,
                    "target": int(outcome == "YES"),
                    "contract_end": row.contract_end,
                    "verified_at": self.now().isoformat(),
                    "source": "official_kalshi_market",
                }

                self.save_settlements(settlements)

                print(
                    f"SETTLED: {row.ticker} | {outcome}"
                )

                time.sleep(0.2)

            except Exception as error:
                print(
                    f"Settlement pending: "
                    f"{row.ticker} | {error}"
                )

        return settlements

    def evaluate(self, predictions, settlements):

        records = []

        for row in predictions.to_dict("records"):

            settlement = settlements.get(row["ticker"])

            if settlement is None:
                continue

            target = settlement["target"]

            market_probability = float(
                row["probabilities"]["live_market"]
            )

            for model, probability in (
                row["probabilities"].items()
            ):

                p = float(probability)

                clipped = np.clip(
                    p, 0.0001, 0.9999
                )

                brier = (p - target) ** 2

                market_brier = (
                    market_probability - target
                ) ** 2

                log_loss = -(
                    target * np.log(clipped)
                    + (1 - target) * np.log(1 - clipped)
                )

                records.append({
                    "ticker": row["ticker"],
                    "decision_time": row["decision_time"],
                    "contract_end": row["contract_end"],
                    "seconds_remaining": row["seconds_remaining"],
                    "model": model,
                    "probability": p,
                    "market_probability": market_probability,
                    "target": target,
                    "correct": int(
                        (p >= 0.5) == bool(target)
                    ),
                    "brier": brier,
                    "market_brier": market_brier,
                    "brier_improvement": market_brier - brier,
                    "log_loss": float(log_loss),
                })

        return pd.DataFrame(records)

    def metrics(self, evaluated):

        if evaluated.empty:
            return pd.DataFrame()

        # Each contract receives equal weight.
        # Repeated five-second observations do not
        # count as independent contract outcomes.

        contracts = (
            evaluated.groupby(["model", "ticker"])
            .agg(
                accuracy=("correct", "mean"),
                brier=("brier", "mean"),
                market_brier=("market_brier", "mean"),
                log_loss=("log_loss", "mean"),
                observations=("correct", "size"),
            )
            .reset_index()
        )

        report = (
            contracts.groupby("model")
            .agg(
                contracts=("ticker", "nunique"),
                observations=("observations", "sum"),
                accuracy=("accuracy", "mean"),
                brier=("brier", "mean"),
                market_brier=("market_brier", "mean"),
                log_loss=("log_loss", "mean"),
            )
            .reset_index()
        )

        report["brier_skill"] = np.where(
            report["market_brier"] > 0,
            1 - report["brier"] / report["market_brier"],
            np.nan,
        )

        report["accuracy_pct"] = (
            report["accuracy"] * 100
        )

        report["brier_skill_pct"] = (
            report["brier_skill"] * 100
        )

        return report.sort_values(
            "brier_skill",
            ascending=False,
        )

    def run(self):

        predictions = self.load_predictions()

        settlements = self.update_settlements(
            predictions
        )

        evaluated = self.evaluate(
            predictions,
            settlements,
        )

        report = self.metrics(evaluated)

        evaluated.to_csv(
            self.OUTPUT / "evaluated_predictions.csv",
            index=False,
        )

        report.to_csv(
            self.OUTPUT / "model_metrics.csv",
            index=False,
        )

        summary = {
            "timestamp": self.now().isoformat(),
            "observations": len(predictions),
            "observed_contracts": (
                int(predictions.ticker.nunique())
                if not predictions.empty else 0
            ),
            "settled_contracts": (
                int(evaluated.ticker.nunique())
                if not evaluated.empty else 0
            ),
            "evaluated_model_predictions": len(evaluated),
            "models_evaluated": len(report),
            "research_only": True,
            "profitability_verified": False,
            "live_trading_enabled": False,
        }

        (self.OUTPUT / "summary.json").write_text(
            json.dumps(summary, indent=2),
            encoding="utf-8",
        )

        print("\n=== REALTIME MODEL EVALUATION ===")

        if report.empty:
            print("Awaiting official contract settlements.")
        else:
            print(report.to_string(index=False))

        print("\n=== SUMMARY ===")
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":

    evaluator = RealtimeEvaluation()

    try:
        evaluator.run()
    finally:
        evaluator.client.session.close()
