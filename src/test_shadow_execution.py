"""Offline shadow tests; no client or database instantiated."""

import unittest
import tempfile
import json
from copy import deepcopy
from datetime import datetime, timezone, timedelta
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch, Mock
from src import shadow_execution as shadow
from src.risk_engine import RiskEngine
from src.paper_execution import PaperExecution
from src.stream_execution import StreamUnavailable


class ShadowTests(unittest.TestCase):
    def setUp(self):
        self.now = datetime(2026, 12, 3, 20, 49, 15, tzinfo=timezone.utc)
        self.risk = RiskEngine()
        self.pred = dict(
            ready=True,
            prediction_parity_passed=True,
            mode="paper",
            live_trading_enabled=False,
            research_model=self.risk.MODEL,
            ticker="KXETH15M-TEST",
            decision_time="2026-12-03T20:48:00Z",
            timestamp="2026-12-03T20:48:13Z",
            contract_start="2026-12-03T20:45:00Z",
            contract_end="2026-12-03T21:00:00Z",
            probability_market_correction=0.75,
            yes_ask=0.50,
            no_ask=0.51,
        )
        self.signal = self.risk.create_signal(
            self.pred, self.now - timedelta(minutes=1)
        )
        self.assertTrue(self.signal["approved"])
        self.account = dict(
            balance=15.0, daily_pnl=0.0, open_positions=0, pnl_date="2026-12-03"
        )
        self.quote = dict(
            ticker=self.signal["ticker"],
            timestamp=self.signal["execution_time"],
            received_at=self.now.isoformat(),
            yes_ask=0.50,
            no_ask=0.51,
            valid_quote=True,
        )
        self.book = dict(
            received_at=self.now.isoformat(),
            sequence=1,
            book_age_seconds=0.0,
            yes_ask=0.50,
            no_ask=0.51,
            yes_asks=[(Decimal(".50"), Decimal("100"))],
            no_asks=[(Decimal(".51"), Decimal("100"))],
        )
        self.liquidity = PaperExecution.__new__(PaperExecution).check_liquidity
        self.clock = patch.object(shadow, "datetime", wraps=datetime)
        self.clock.start().now.return_value = self.now
        self.addCleanup(self.clock.stop)

    def run_case(self, reader=None, strategy="B2"):
        candidate = self.risk.evaluate_execution(
            self.signal, self.quote, self.account, strategy, self.now
        )
        self.assertTrue(candidate["approved"], candidate)
        return shadow.evaluate(
            self.risk,
            self.liquidity,
            self.signal,
            self.pred,
            self.account,
            strategy,
            self.quote,
            self.book,
            candidate,
            reader=reader or (lambda *a: deepcopy(self.book)),
        )

    def test_matching_all_strategies(self):
        for strategy in ("B1", "B2", "B3"):
            with self.subTest(strategy=strategy):
                row = self.run_case(strategy=strategy)
                self.assertTrue(row["approval_agreement"])
                self.assertTrue(row["stream_approved"])
                for key in ("quantity", "probability", "cost", "entry_price"):
                    self.assertEqual(
                        row["rest_candidate"][key], row["stream_candidate"][key]
                    )

    def test_frozen_probability_and_isolation(self):
        before = deepcopy((self.signal, self.account))
        self.pred["probability_market_correction"] = 0.01
        row = self.run_case()
        self.assertEqual(
            row["stream_candidate"]["probability"], self.signal["signal_probability"]
        )
        self.assertEqual(before, (self.signal, self.account))

    def test_expensive_quote(self):
        row = self.run_case(lambda *a: dict(self.book, yes_ask=0.70, no_ask=0.31))
        self.assertFalse(row["stream_approved"])
        self.assertTrue(row["rest_approved"])

    def test_insufficient_depth(self):
        row = self.run_case(
            lambda *a: dict(self.book, yes_asks=[(Decimal(".50"), Decimal(".1"))])
        )
        self.assertFalse(row["stream_approved"])
        self.assertEqual(row["stream_reason"], "INSUFFICIENT_ORDERBOOK_LIQUIDITY")

    def test_blocked_reasons(self):
        for reason in ("STALE_BOOK", "CONTRACT_MISMATCH", "NOT_READY"):
            reader = Mock(side_effect=StreamUnavailable(reason))
            row = self.run_case(reader)
            self.assertEqual(row["status"], "BLOCKED")
            self.assertFalse(row["stream_approved"])
            self.assertEqual(row["stream_reason"], reason)
            self.assertEqual(reader.call_count, 1)

    def test_retry_success(self):
        reader = Mock(
            side_effect=[StreamUnavailable("FILES_UNAVAILABLE"), deepcopy(self.book)]
        )
        with patch.object(shadow.time, "sleep") as sleep:
            row = self.run_case(reader)
        self.assertTrue(row["stream_approved"])
        self.assertEqual(row["read_retries"], 1)
        sleep.assert_called_once_with(0.02)

    def test_retry_exhausted(self):
        reader = Mock(side_effect=StreamUnavailable("FILES_UNAVAILABLE"))
        with patch.object(shadow.time, "sleep") as sleep:
            row = self.run_case(reader)
        self.assertEqual(reader.call_count, 3)
        self.assertEqual(sleep.call_count, 2)
        self.assertFalse(row["stream_approved"])

    def test_temporary_log(self):
        row = self.run_case()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "shadow" / "decisions.jsonl"
            with patch.object(shadow, "OUTPUT", path):
                shadow.record(row)
                shadow.record(row)
            records = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual(len(records), 2)
            self.assertEqual(records[0]["signal_id"], self.signal["signal_id"])
            self.assertIs(records[0]["live_trading_enabled"], False)

    def test_candle_price_floor(self):
        row = self.run_case(lambda *a: dict(self.book, yes_ask=0.45, no_ask=0.56))
        self.assertEqual(row["stream_quote"]["yes_ask"], 0.50)

    def test_unexpected_exception_propagates_to_hook(self):
        with self.assertRaises(RuntimeError):
            self.run_case(Mock(side_effect=RuntimeError("synthetic failure")))


if __name__ == "__main__":
    unittest.main(verbosity=2)
