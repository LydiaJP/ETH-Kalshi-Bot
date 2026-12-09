import math
from decimal import Decimal, ROUND_CEILING


class OpportunityEngine:
    SLIPPAGE = 0.01
    MINIMUM_EDGE = 0.075

    MODEL_COLUMNS = (
        "probability_eth_only",
        "probability_kalshi_only",
        "probability_combined",
        "probability_market_correction",
    )

    @staticmethod
    def clamp(value):
        return max(0.0, min(1.0, value))

    @staticmethod
    def fee(price, quantity=1):

        p = Decimal(str(price))
        q = Decimal(str(quantity))

        fee = Decimal("0.07") * q * p * (1 - p)

        return float(fee.quantize(Decimal("0.01"), rounding=ROUND_CEILING))

    @staticmethod
    def probability(value):

        value = float(value)

        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("Invalid probability")

        return value

    def evaluate(self, prediction, book, account, risk):

        try:
            if prediction.get("ready") is not True:
                raise ValueError("Prediction unavailable")

            if prediction.get("prediction_parity_passed") is not True:
                raise ValueError("Prediction parity unavailable")

            if prediction.get("mode") != "paper":
                raise ValueError("Invalid trading mode")

            if prediction.get("live_trading_enabled") is not False:
                raise ValueError("Live trading blocked")

            if prediction["ticker"] != book["ticker"]:
                raise ValueError("Contract mismatch")

            now = risk.utc_now()

            prediction_age = (
                now - risk.parse_time(prediction["decision_time"])
            ).total_seconds()

            book_age = (now - risk.parse_time(book["received_at"])).total_seconds()

            remaining = (
                risk.parse_time(prediction["contract_end"]) - now
            ).total_seconds()

            if not 0 <= prediction_age <= 30:
                raise ValueError("Stale prediction")

            if not 0 <= book_age <= 2:
                raise ValueError("Stale order book")

            if remaining <= 60:
                raise ValueError("Insufficient entry time")

            account_check = risk.check_account(account)

            if not account_check["approved"]:
                raise ValueError("Account risk restriction")

            combined = self.probability(prediction["probability_combined"])

            models = [
                self.probability(prediction[column]) for column in self.MODEL_COLUMNS
            ]

            opportunities = []

            for side in ("YES", "NO"):
                probability = combined if side == "YES" else 1 - combined

                probabilities = [p if side == "YES" else 1 - p for p in models]

                ask = max(
                    float(book[side.lower() + "_ask"]),
                    float(prediction[side.lower() + "_ask"]),
                )

                price = round(ask + self.SLIPPAGE, 8)

                if not math.isfinite(price) or not 0 < price < 1:
                    continue

                balance = float(account["available_cash"])

                daily_remaining = min(
                    risk.max_daily_loss,
                    max(0, risk.max_daily_loss + float(account["daily_pnl"])),
                )

                budget = risk.get_budget(
                    balance, probability, price, "adaptive", daily_remaining
                )

                quantity = math.floor(budget / price)

                depth = sum(
                    float(q)
                    for p, q in book[side.lower() + "_asks"]
                    if float(p) <= price
                )

                quantity = min(quantity, math.floor(depth))

                while quantity > 0:
                    cost = quantity * price + self.fee(price, quantity)

                    if cost <= budget + 1e-9:
                        break

                    quantity -= 1

                fee = self.fee(price, quantity) if quantity > 0 else 0

                cost = quantity * price + fee

                expected_profit = quantity * probability - cost

                net_edge = (
                    expected_profit / quantity
                    if quantity > 0
                    else probability - price - self.fee(price)
                )

                agreement = sum(p >= 0.5 for p in probabilities) / len(probabilities)

                disagreement = max(probabilities) - min(probabilities)

                spread = float(book["spread"])

                if not math.isfinite(spread) or spread < 0:
                    raise ValueError("Invalid spread")

                edge_score = self.clamp(net_edge / 0.20)

                probability_score = self.clamp((probability - 0.5) / 0.5)

                liquidity_score = self.clamp(depth / max(quantity * 5, 1))

                spread_score = self.clamp(1 - spread / 0.10)

                certainty_score = self.clamp(1 - disagreement / 0.40)

                score = 100 * (
                    0.40 * edge_score
                    + 0.15 * probability_score
                    + 0.15 * agreement
                    + 0.10 * liquidity_score
                    + 0.10 * spread_score
                    + 0.10 * certainty_score
                )

                if probability < 0.50:
                    action = "SKIP"
                    reason = "LOW_PROBABILITY"

                elif net_edge < self.MINIMUM_EDGE:
                    action = "WAIT"
                    reason = "INSUFFICIENT_NET_EDGE"

                elif quantity < 1:
                    action = "WAIT"
                    reason = "CAPITAL_OR_LIQUIDITY_LIMIT"

                else:
                    action = "ENTRY_CANDIDATE"
                    reason = "POSITIVE_NET_EDGE"

                opportunities.append(
                    {
                        "ticker": prediction["ticker"],
                        "side": side,
                        "action": action,
                        "reason": reason,
                        "score": round(score, 2),
                        "probability": probability,
                        "entry_price": price,
                        "quantity": quantity,
                        "budget": budget,
                        "cost": cost,
                        "fee": fee,
                        "expected_profit": expected_profit,
                        "net_edge": net_edge,
                        "expected_roi": (expected_profit / cost if cost > 0 else 0),
                        "model_agreement": agreement,
                        "model_disagreement": disagreement,
                        "available_depth": depth,
                        "spread": spread,
                        "seconds_remaining": remaining,
                        "prediction_age_seconds": prediction_age,
                        "book_age_seconds": book_age,
                    }
                )

            opportunities.sort(
                key=lambda x: (x["action"] == "ENTRY_CANDIDATE", x["score"]),
                reverse=True,
            )

            return {
                "timestamp": now.isoformat(),
                "ticker": prediction["ticker"],
                "status": "READY",
                "best_opportunity": (opportunities[0] if opportunities else None),
                "opportunities": opportunities,
                "mode": "shadow",
                "live_trading_enabled": False,
                "order_placed": False,
            }

        except (ValueError, TypeError, KeyError, ArithmeticError) as exc:
            return {
                "status": "BLOCKED",
                "reason": str(exc),
                "best_opportunity": None,
                "opportunities": [],
                "mode": "shadow",
                "live_trading_enabled": False,
                "order_placed": False,
            }


if __name__ == "__main__":
    engine = OpportunityEngine()

    assert engine.fee(0.50, 1) == 0.02
    print("PASS: Single-contract fee")

    assert engine.fee(0.50, 3) == 0.06
    print("PASS: Multi-contract fee")

    assert engine.clamp(-1) == 0
    assert engine.clamp(2) == 1
    print("PASS: Score boundaries")

    assert engine.probability(0.75) == 0.75
    print("PASS: Probability validation")

    for invalid in (-0.1, 1.1, float("nan")):
        try:
            engine.probability(invalid)
        except ValueError:
            continue

        raise AssertionError("Invalid probability accepted")

    print("PASS: Invalid probabilities rejected")

    print("\nOpportunity engine basic tests: 5/5 passed")
    print("Real orders placed: 0")
