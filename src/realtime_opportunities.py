
import argparse
from src.reliable_io import (
    read_json,
    atomic_json,
    worker_lock,
)
import json
import time
from pathlib import Path
from datetime import datetime, timezone
from decimal import Decimal
from uuid import uuid4

from src.fractional_capital_sizer import (
    FractionalCapitalSizer,
)


class RealtimeOpportunities:

    ROOT = Path("data/live/realtime")

    CAPITALS = [
        Decimal("2.533"),
        Decimal("17.0232"),
    ]

    SLIPPAGE = Decimal("0.01")
    MAX_AGE = 6
    INTERVAL = 2

    def __init__(self):
        self.ROOT.mkdir(parents=True, exist_ok=True)
        self.sizer = FractionalCapitalSizer()
        self.last_key = None

    @staticmethod
    def now():
        return datetime.now(timezone.utc)

    @staticmethod
    def decimal(value):
        result = Decimal(str(value))

        if not result.is_finite():
            raise ValueError("Invalid decimal")

        return result

    @staticmethod
    def timestamp(value):
        result = datetime.fromisoformat(
            str(value).replace("Z", "+00:00")
        )

        if result.tzinfo is None:
            raise ValueError("Timezone required")

        return result

    def load_prediction(self):

        path = self.ROOT / "latest_prediction.json"

        prediction = read_json(path)

        if prediction.get("status") != "READY":
            raise ValueError("Prediction unavailable")

        if (
            prediction.get("mode") != "research_only"
            or prediction.get("live_trading_enabled") is not False
            or prediction.get("execution_authorized") is not False
        ):
            raise ValueError("Unsafe prediction")

        now = self.now()

        generated = self.timestamp(
            prediction["timestamp"]
        )

        decision = self.timestamp(
            prediction["decision_time"]
        )

        end = self.timestamp(
            prediction["contract_end"]
        )

        if not decision <= generated <= now < end:
            raise ValueError("Invalid observation window")

        if not 0 <= (
            now - decision
        ).total_seconds() <= self.MAX_AGE:
            raise ValueError("Stale observation")

        if (end - now).total_seconds() <= 60:
            raise ValueError("Contract closing")

        return prediction

    def evaluate(self, prediction):

        results = []

        for capital in self.CAPITALS:

            daily_limit = min(
                Decimal("3"),
                capital * Decimal("0.20"),
            )

            total_limit = min(
                Decimal("5"),
                capital / Decimal("3"),
            )

            for model, probability in (
                prediction["probabilities"].items()
            ):

                yes_probability = self.decimal(
                    probability
                )

                if not 0 <= yes_probability <= 1:
                    continue

                for side in ["YES", "NO"]:

                    p = (
                        yes_probability
                        if side == "YES"
                        else 1 - yes_probability
                    )

                    ask = self.decimal(
                        prediction[side.lower() + "_ask"]
                    )

                    price = ask + self.SLIPPAGE

                    if not 0 < price < 1:
                        continue

                    sizing = self.sizer.calculate(
                        capital,
                        p,
                        price,
                        daily_limit,
                        total_limit,
                    )

                    depth = sum(
                        (
                            self.decimal(q)
                            for level, q in prediction[
                                side.lower() + "_asks"
                            ]
                            if self.decimal(level) <= price
                        ),
                        Decimal("0"),
                    )

                    quantity = self.decimal(
                        sizing.get("quantity", 0)
                    )

                    approved = (
                        sizing.get("approved") is True
                        and quantity > 0
                        and depth >= quantity
                    )

                    reason = sizing.get(
                        "reason",
                        "UNKNOWN",
                    )

                    if sizing.get("approved") and not approved:
                        reason = "INSUFFICIENT_DEPTH"

                    results.append({
                        "ticker": prediction["ticker"],
                        "decision_time": prediction["decision_time"],
                        "contract_end": prediction["contract_end"],
                        "capital": str(capital),
                        "model": model,
                        "side": side,
                        "probability": str(p),
                        "ask": str(ask),
                        "simulated_price": str(price),
                        "gross_edge": str(p - price),
                        "available_depth": str(depth),
                        "quantity": str(quantity),
                        "estimated_cost": str(
                            sizing.get("estimated_cost", 0)
                        ),
                        "estimated_fee": str(
                            sizing.get("estimated_fee", 0)
                        ),
                        "expected_profit": str(
                            sizing.get("expected_profit", 0)
                        ),
                        "net_edge": str(
                            sizing.get("net_edge", 0)
                        ),
                        "approved": approved,
                        "reason": reason,
                    })

        candidates = [
            row for row in results
            if row["approved"]
        ]

        candidates.sort(
            key=lambda row: self.decimal(
                row["expected_profit"]
            ),
            reverse=True,
        )

        return {
            "timestamp": self.now().isoformat(),
            "ticker": prediction["ticker"],
            "decision_time": prediction["decision_time"],
            "status": "READY",
            "evaluations": len(results),
            "qualified_opportunities": len(candidates),
            "best_candidate": (
                candidates[0] if candidates else None
            ),
            "results": results,
            "mode": "research_only",
            "live_trading_enabled": False,
            "execution_authorized": False,
            "order_placed": False,
        }

    def publish(self, result):

        target = self.ROOT / "latest_opportunities.json"
        atomic_json(target, result)

        if result["status"] == "READY":

            with (
                self.ROOT / "opportunity_history.jsonl"
            ).open("a", encoding="utf-8") as file:

                file.write(
                    json.dumps(result) + "\n"
                )

    def cycle(self):

        prediction = self.load_prediction()

        key = (
            prediction["ticker"],
            prediction["decision_time"],
        )

        if key == self.last_key:
            return None

        result = self.evaluate(prediction)

        self.publish(result)

        self.last_key = key

        print(
            f"{result['ticker']} | "
            f"Evaluations: {result['evaluations']} | "
            f"Qualified: "
            f"{result['qualified_opportunities']}"
        )

        best = result["best_candidate"]

        if best:

            print(
                f"  Research candidate: "
                f"{best['model']} {best['side']} | "
                f"Capital ${best['capital']} | "
                f"Net edge {best['net_edge']} | "
                f"Expected profit "
                f"${best['expected_profit']}"
            )

        return result

    def run(self, seconds=0):

        started = time.monotonic()

        observations = 0
        evaluations = 0
        opportunities = 0

        print("=" * 60)
        print("REALTIME OPPORTUNITY RESEARCH")
        print("Real-money trading: DISABLED")
        print("=" * 60)

        try:

            while (
                seconds == 0
                or time.monotonic() - started < seconds
            ):

                try:

                    result = self.cycle()

                    if result:

                        observations += 1
                        evaluations += result["evaluations"]
                        opportunities += result[
                            "qualified_opportunities"
                        ]

                except Exception as error:

                    print("WAIT:", error)

                    self.publish({
                        "timestamp": self.now().isoformat(),
                        "status": "WAIT",
                        "reason": str(error),
                        "mode": "research_only",
                        "live_trading_enabled": False,
                        "execution_authorized": False,
                        "order_placed": False,
                    })

                time.sleep(self.INTERVAL)

        except KeyboardInterrupt:
            pass

        finally:

            self.publish({
                "timestamp": self.now().isoformat(),
                "status": "STOPPED",
                "mode": "research_only",
                "live_trading_enabled": False,
                "execution_authorized": False,
                "order_placed": False,
            })

            print("\n=== RESEARCH SUMMARY ===")
            print("Observations:", observations)
            print("Evaluations:", evaluations)
            print("Qualified opportunities:", opportunities)
            print("Real orders placed: 0")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--seconds",
        type=int,
        default=0,
    )

    args = parser.parse_args()

    with worker_lock(
        RealtimeOpportunities.ROOT / "opportunities.lock"
    ):
        RealtimeOpportunities().run(args.seconds)
