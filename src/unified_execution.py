
from decimal import Decimal
from pathlib import Path

from src.portfolio_recovery import PortfolioRecovery
from src.exchange_simulator_v2 import ExchangeSimulatorV2
from src.exchange_response import ExchangeResponse
from src.reliable_io import worker_lock


class UnifiedExecution:

    def __init__(
        self,
        journal_path,
        portfolio_path,
        account_id,
        scenario="filled",
    ):
        self.recovery = PortfolioRecovery(
            journal_path,
            portfolio_path,
        )

        self.journal = self.recovery.journal
        self.portfolio = self.recovery.portfolio
        self.account_id = account_id

        self.exchange = ExchangeSimulatorV2(scenario)

        self.lock_path = Path(
            str(Path(journal_path).resolve()) + ".lock"
        )

    @staticmethod
    def result(status, **details):
        return {
            "status": status,
            **details,
            "mode": "isolated_simulation",
            "live_trading_enabled": False,
            "order_placed": False,
        }

    def execute(
        self,
        request,
        market,
        probability,
        daily_remaining,
        total_remaining,
    ):
        with worker_lock(self.lock_path):

            readiness = self.recovery.recover(
                self.account_id
            )

            if not readiness["ready"]:
                return self.result(
                    "BLOCKED",
                    readiness=readiness,
                )

            cash = readiness["available_cash"]

            reserved = self.journal.reserve(
                request,
                market,
                cash,
                probability,
                daily_remaining,
                total_remaining,
            )

            if not reserved["approved"]:
                return self.result(
                    "BLOCKED",
                    authorization=reserved,
                )

            client_id = reserved["client_order_id"]

            self.journal.transition(
                client_id, "SUBMITTING"
            )

            try:
                response = self.exchange.submit(
                    request, market
                )

                if response.get("rejected"):
                    raise RuntimeError(
                        "SIMULATED_REJECTION"
                    )

                parsed = ExchangeResponse.parse(
                    request, response
                )

                quantity = Decimal(
                    parsed["filled_quantity"]
                )

                price = Decimal(
                    parsed["average_fill_price"]
                )

                fees = Decimal(
                    parsed["estimated_total_fee"]
                )

                order = {
                    "order_id": parsed["order_id"],
                    "client_order_id": client_id,
                    "ticker": parsed["ticker"],
                    "outcome_side": parsed["side"].lower(),
                    "action": "buy",
                    "book_side": request["payload"]["side"],
                    "exchange_index": 2,
                    "status": (
                        "executed"
                        if quantity else "canceled"
                    ),
                    "initial_count_fp":
                        parsed["requested_quantity"],
                    "fill_count_fp": str(quantity),
                    "remaining_count_fp": "0",
                    "maker_fees_dollars": "0",
                    "taker_fees_dollars": str(fees),
                }

                fills = []

                if quantity:
                    fills.append({
                        "fill_id":
                            parsed["order_id"] + "-fill",
                        "order_id": parsed["order_id"],
                        "ticker": parsed["ticker"],
                        "outcome_side":
                            parsed["side"].lower(),
                        "action": "buy",
                        "book_side": order["book_side"],
                        "exchange_index": 2,
                        "count_fp": str(quantity),
                        parsed["side"].lower()
                            + "_price_dollars": str(price),
                        "fee_cost": str(fees),
                    })

                reconciliation = (
                    self.journal.reconcile_simulated(
                        client_id,
                        order,
                        fills,
                    )
                )

                accounting = (
                    self.recovery.apply_purchase(
                        client_id,
                        self.account_id,
                    )
                )

                return self.result(
                    "COMPLETED",
                    client_order_id=client_id,
                    reconciliation=reconciliation,
                    accounting=accounting,
                )

            except Exception as error:

                current = self.journal.get(client_id)

                if current["state"] == "SUBMITTING":
                    self.journal.transition(
                        client_id,
                        "UNCERTAIN",
                        {"error": str(error)},
                    )

                self.journal.halt(
                    "EXECUTION_RECOVERY_REQUIRED"
                )

                return self.result(
                    "HALTED",
                    client_order_id=client_id,
                    reason=str(error),
                )
