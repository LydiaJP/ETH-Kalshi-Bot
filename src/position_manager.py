"""
Autonomous paper position management.

B4: Hold until official settlement.
B5: Intelligent early exits or official settlement.

No real-money execution.
"""

import argparse
import json

from src.exit_database import ExitDatabase
from src.exit_engine import ExitEngine

from src.stream_execution import read_book, StreamUnavailable


class PositionManager:
    def __init__(self):

        self.engine = ExitEngine()

    def monitor(self, db, prediction):

        results = []

        if not isinstance(db, ExitDatabase):
            return results

        if prediction is None:
            return results

        for trade in db.get_open_trades():
            if trade["account_id"] != "B5":
                continue

            now = db.risk.utc_now()

            if now >= db.risk.parse_time(trade["contract_end"]):
                continue

            if prediction.get("ticker") != trade["ticker"]:
                continue

            try:
                book = read_book(trade["ticker"], trade["contract_end"])

            except StreamUnavailable:
                continue

            decision = self.engine.evaluate(trade, prediction, book)

            if not decision["approved"]:
                continue

            # The database independently revalidates
            # the decision inside its transaction.

            result = db.sell_position(trade["trade_id"], prediction, book)

            results.append(result)

            if result["approved"]:
                print(
                    json.dumps(
                        {
                            "event": "INTELLIGENT_EARLY_EXIT",
                            "portfolio": "B5",
                            "result": result,
                            "mode": "paper",
                            "live_trading_enabled": False,
                        },
                        default=str,
                        allow_nan=False,
                    ),
                    flush=True,
                )

        return results


def test():

    from pathlib import Path
    from tempfile import TemporaryDirectory
    from unittest.mock import patch

    from src.exit_database import create_test_position, create_exit_inputs

    with TemporaryDirectory() as folder:
        db = ExitDatabase(Path(folder) / "test.db", starting_balance=17.0232)

        trade = create_test_position(db)

        prediction, book, now = create_exit_inputs(trade)

        manager = PositionManager()

        with (
            patch(__name__ + ".read_book", return_value=book),
            patch.object(ExitEngine, "utc_now", return_value=now),
            patch.object(db, "utc_now", return_value=now),
            patch.object(db.risk, "utc_now", return_value=now),
        ):
            results = manager.monitor(db, prediction)

            assert len(results) == 1, f"Expected one exit result, received: {results}"

            assert results[0]["approved"], results

            print("PASS: Autonomous exit execution")

            assert not db.get_open_trades()

            print("PASS: Position closed")

            assert db.audit()["passed"]

            print("PASS: Financial reconciliation")

            assert results[0]["realized_profit"] > 0

            print("PASS: Profit returned to capital")

            assert manager.monitor(db, prediction) == []

            print("PASS: Duplicate exit prevented")

            assert results[0]["order_placed"] is False

            assert results[0]["live_trading_enabled"] is False

            print("PASS: Paper-only execution")

    print("\nPosition manager tests: 6/6 passed")
    print("Production databases modified: False")
    print("Real orders placed: 0")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--test", action="store_true")

    args = parser.parse_args()

    if args.test:
        test()

    else:
        print("Position manager ready.")


if __name__ == "__main__":
    main()
