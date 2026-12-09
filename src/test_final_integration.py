from pathlib import Path
from tempfile import TemporaryDirectory
from decimal import Decimal
from uuid import uuid4

from src.fractional_transactions import FractionalTransactions
from src.fractional_capital_sizer import FractionalCapitalSizer
from src.fractional_order_builder import FractionalOrderBuilder
from src.exchange_simulator_v2 import ExchangeSimulatorV2
from src.exchange_response import ExchangeResponse
from src.trading_control import TradingControl


def main():
    with TemporaryDirectory() as folder:
        root = Path(folder)

        accounting = FractionalTransactions(root / "accounting.db")
        control = TradingControl(root / "control.db")

        account_id = "B5-INTEGRATION"
        ticker = "KXETH15M-INTEGRATION"
        position_id = uuid4().hex

        accounting.initialize_account(account_id, "2.533")

        market = {
            "ticker": ticker,
            "exchange_index": 2,
            "status": "active",
            "price_ranges": [
                {"start": "0", "end": "0.10", "step": "0.001"},
                {"start": "0.10", "end": "0.90", "step": "0.01"},
                {"start": "0.90", "end": "1", "step": "0.001"},
            ],
        }

        assert not control.authorize_entry()[0]
        print("PASS: Default authorization lock")

        control.update("START")

        with control.entry_guard():
            account = accounting.get_account(account_id)

            sizing = FractionalCapitalSizer.calculate(
                account["available_cash"],
                "0.75",
                "0.40",
                "0.5066",
                "0.8443",
            )

            assert sizing["approved"], sizing

            print("PASS: Fractional capital authorization")

            request = FractionalOrderBuilder.build(
                ticker,
                "YES",
                "BUY",
                sizing["quantity"],
                sizing["price"],
                uuid4().hex,
                market,
            )

            exchange = ExchangeSimulatorV2("timeout")

            try:
                exchange.submit(request, market=market)
            except TimeoutError:
                response = exchange.lookup(
                    request["payload"]["client_order_id"]
                )
            else:
                raise AssertionError("Expected timeout")

            assert response is not None
            assert exchange.calls == 1

            print("PASS: Timeout recovery without resubmission")

            fill = ExchangeResponse.parse(request, response)

            assert fill["status"] == "FILLED"

            cost = -Decimal(fill["estimated_cash_change"])

            assert cost <= Decimal(sizing["budget"])

            accounting.purchase(
                fill["order_id"],
                account_id,
                position_id,
                ticker,
                "YES",
                fill["filled_quantity"],
                fill["average_fill_price"],
                fill["estimated_total_fee"],
            )

            assert accounting.reconcile(account_id)["reconciled"]

            print("PASS: Fractional fill and cash reconciliation")

            try:
                accounting.purchase(
                    fill["order_id"],
                    account_id,
                    position_id,
                    ticker,
                    "YES",
                    fill["filled_quantity"],
                    fill["average_fill_price"],
                    fill["estimated_total_fee"],
                )
            except ValueError:
                print("PASS: Duplicate fill prevented")
            else:
                raise AssertionError("Duplicate fill accepted")

        position = accounting.get_position(position_id)

        request = FractionalOrderBuilder.build(
            ticker,
            "YES",
            "SELL",
            position["quantity"],
            "0.70",
            uuid4().hex,
            market,
        )

        exchange = ExchangeSimulatorV2("partial")

        response = exchange.submit(request, market=market)
        fill = ExchangeResponse.parse(request, response)

        assert fill["status"] == "PARTIALLY_FILLED"

        accounting.sell(
            fill["order_id"],
            position_id,
            fill["filled_quantity"],
            fill["average_fill_price"],
            fill["estimated_total_fee"],
        )

        assert accounting.reconcile(account_id)["reconciled"]

        print("PASS: Partial early exit reconciliation")

        control.update("EMERGENCY_STOP")

        assert not control.authorize_entry()[0]

        print("PASS: Emergency entry lock")

        accounting.settle(
            "settlement:" + ticker,
            position_id,
            "YES",
        )

        assert accounting.get_position(position_id)["status"] == "CLOSED"

        print("PASS: Settlement while new entries are locked")

        restarted = FractionalTransactions(root / "accounting.db")
        result = restarted.reconcile(account_id)

        assert result["reconciled"]
        assert Decimal(result["remaining_cost_basis"]) == 0

        print("PASS: Persistent financial reconciliation")

        restarted_control = TradingControl(root / "control.db")

        assert restarted_control.status()["emergency_stop"]

        print("PASS: Persistent emergency protection")

        assert restarted.audit()["audit_passed"]

        print("PASS: Database integrity")

        print("\nStarting simulated cash:", result["starting_cash"])
        print("Ending simulated cash:", result["available_cash"])
        print("Simulated profit:", result["realized_profit"])

        print("\nCONSOLIDATED INTEGRATION: 11/11 PASSED")
        print("Production databases modified: False")
        print("Network requests made: 0")
        print("Real orders placed: 0")


if __name__ == "__main__":
    main()
