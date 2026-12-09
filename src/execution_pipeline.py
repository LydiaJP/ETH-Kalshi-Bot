from src.financial_authorization import FinancialAuthorization
from src.order_requests import OrderRequestBuilder
from src.order_executor import OrderExecutor, SimulatedExchange


class ExecutionPipeline:
    def __init__(self, journal, risk, exchange):

        if type(exchange) is not SimulatedExchange:
            raise TypeError("Simulation transport required.")

        self.journal = journal
        self.financial = FinancialAuthorization(risk)
        self.executor = OrderExecutor(journal, exchange)

    @staticmethod
    def reject(reason, **details):

        return {
            "approved": False,
            "reason": reason,
            **details,
            "mode": "simulation",
            "live_trading_enabled": False,
            "order_placed": False,
        }

    def execute(self, candidate, account, now=None):

        # Check emergency authorization.

        safety = self.journal.safety.authorize()

        if not safety["approved"]:
            return self.reject("SAFETY_HALTED", safety=safety)

        # Independently verify financial calculations.

        financial = self.financial.evaluate(candidate, account, now)

        if not financial["approved"]:
            return self.reject(financial["reason"], financial=financial)

        # Construct an order from verified values.

        try:
            ticker = candidate["ticker"]
            intent_id = candidate["signal_id"]

            if not isinstance(ticker, str) or not ticker:
                return self.reject("INVALID_TICKER")

            if not isinstance(intent_id, str) or not intent_id:
                return self.reject("INVALID_INTENT")

            request = OrderRequestBuilder.build(
                ticker,
                candidate["side"],
                "BUY",
                financial["quantity"],
                str(financial["entry_price"]),
                intent_id,
            )

        except (KeyError, TypeError, ValueError):
            return self.reject("ORDER_CONSTRUCTION_FAILED")

        # Atomic safety and duplicate checks are
        # repeated inside the order journal.

        result = self.executor.execute(request)

        return {
            **result,
            "financial": financial,
            "request": request,
            "mode": "simulation",
            "live_trading_enabled": False,
            "order_placed": False,
        }
