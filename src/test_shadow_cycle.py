"""Offline execution-cycle tests. No production database or network access."""

import unittest, tempfile, json
from contextlib import nullcontext
from pathlib import Path
from datetime import datetime, timezone, timedelta
from decimal import Decimal
from unittest.mock import Mock, patch
from src import shadow_execution as shadow
from src.paper_execution import PaperExecution
from src.trading_database import TradingDatabase
from src.stream_execution import StreamUnavailable


class CycleTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.now = datetime(2026, 12, 3, 20, 49, 15, tzinfo=timezone.utc)
        self.db = TradingDatabase(self.root / "test.db")
        self.bot = PaperExecution.__new__(PaperExecution)
        self.bot.db = self.db
        self.bot.entry_guard = nullcontext
        self.bot.shadow_research = True
        self.bot.risk = self.db.risk
        self.bot.client = Mock()
        self.bot.logger = Mock()
        self.bot.positions_opened = 0
        self.bot.display_trade = Mock()
        self.bot.utc_now = lambda: self.now
        self.pred = dict(
            ready=True,
            prediction_parity_passed=True,
            mode="paper",
            live_trading_enabled=False,
            research_model=self.db.risk.MODEL,
            ticker="KXETH15M-TEST",
            decision_time="2026-12-03T20:48:00Z",
            timestamp="2026-12-03T20:48:13Z",
            contract_start="2026-12-03T20:45:00Z",
            contract_end="2026-12-03T21:00:00Z",
            probability_market_correction=0.75,
            yes_ask=0.50,
            no_ask=0.51,
        )
        earlier = self.now - timedelta(minutes=1)
        self.signal = self.db.risk.create_signal(self.pred, earlier)
        self.assertTrue(self.signal["approved"])
        self.assertTrue(self.db.save_signal(self.signal, earlier))
        self.pred["decision_time"] = self.signal["execution_time"]
        self.pred["timestamp"] = self.now.isoformat()
        self.book = self.make_book(0.50, 0.51)
        self.bot.fetch_orderbook = Mock(return_value=self.book)
        for obj, name, value in [
            (self.db, "utc_now", lambda: self.now),
            (shadow, "OUTPUT", self.root / "decisions.jsonl"),
        ]:
            p = patch.object(obj, name, value)
            p.start()
            self.addCleanup(p.stop)
        p = patch.object(shadow, "datetime", wraps=datetime)
        p.start().now.return_value = self.now
        self.addCleanup(p.stop)

    def make_book(self, yes, no):
        return dict(
            received_at=self.now.isoformat(),
            sequence=1,
            book_age_seconds=0.0,
            yes_ask=yes,
            no_ask=no,
            yes_asks=[(Decimal(str(yes)), Decimal("100"))],
            no_asks=[(Decimal(str(no)), Decimal("100"))],
        )

    def run_cycle(self, reader=None, expected=3):
        original = shadow.evaluate
        with patch.object(
            shadow,
            "evaluate",
            side_effect=lambda *a: original(
                *a, reader=reader or (lambda *x: self.book)
            ),
        ):
            results = self.bot.execute_pending(self.pred)
        self.assertEqual(len(results), 3)
        self.assertEqual(self.bot.positions_opened, expected)
        with self.db.reader() as conn:
            self.assertEqual(
                conn.execute("SELECT COUNT(*) FROM trades").fetchone()[0], expected
            )
            self.assertEqual(
                conn.execute("SELECT COUNT(*) FROM execution_attempts").fetchone()[0], 3
            )
            self.assertEqual(
                conn.execute("SELECT status FROM signals").fetchone()[0], "PROCESSED"
            )
            for account in conn.execute(
                "SELECT account_id,starting_units,cash_units FROM accounts"
            ):
                cost = conn.execute(
                    "SELECT COALESCE(SUM(cost_units),0) FROM trades WHERE account_id=?",
                    (account["account_id"],),
                ).fetchone()[0]
                self.assertEqual(
                    account["starting_units"] - account["cash_units"], cost
                )
        self.assertEqual(self.bot.execute_pending(self.pred), [])
        self.assertEqual(self.bot.positions_opened, expected)
        self.bot.client.assert_not_called()
        self.assertEqual(self.bot.client.mock_calls, [])
        return results

    def rows(self):
        return [
            json.loads(x)
            for x in (self.root / "decisions.jsonl").read_text().splitlines()
        ]

    def test_matching_and_no_duplicates(self):
        self.run_cycle()
        self.assertEqual(len(self.rows()), 3)
        self.assertTrue(
            all(r["approval_agreement"] and r["stream_approved"] for r in self.rows())
        )
        self.assertTrue(all(r["account"]["balance"] == 15 for r in self.rows()))

    def test_evaluator_exception(self):
        self.run_cycle(Mock(side_effect=RuntimeError("synthetic evaluator failure")))
        self.assertEqual(self.bot.logger.exception.call_count, 3)

    def test_logging_exception(self):
        with patch.object(
            shadow, "record", side_effect=OSError("synthetic disk failure")
        ):
            self.run_cycle()
        self.assertEqual(self.bot.logger.exception.call_count, 3)

    def test_stream_unavailable(self):
        self.run_cycle(Mock(side_effect=StreamUnavailable("STALE_BOOK")))
        self.assertTrue(
            all(
                r["status"] == "BLOCKED" and not r["stream_approved"]
                for r in self.rows()
            )
        )

    def test_rest_approves_stream_rejects(self):
        self.run_cycle(lambda *a: self.make_book(0.70, 0.31))
        self.assertTrue(
            all(r["rest_approved"] and not r["stream_approved"] for r in self.rows())
        )

    def test_rest_rejects_stream_approves(self):
        self.bot.fetch_orderbook.return_value = self.make_book(0.70, 0.31)
        self.run_cycle(expected=0)
        self.assertTrue(
            all(not r["rest_approved"] and r["stream_approved"] for r in self.rows())
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
