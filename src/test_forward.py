import json, time, unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from contextlib import chdir
from unittest.mock import patch, Mock
import numpy as np
import pandas as pd
from src import team, btc_live as btc
from src.forward_report import report, main, open_ledger
import sqlite3
from contextlib import closing
from src.live_candle_buffer import LiveCandleBuffer


class Evidence(unittest.TestCase):
    def setUp(self):
        self.k = team.read("team.json")
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.enterContext(chdir(d.name))
        Path("team.json").write_text(json.dumps(self.k))
        self.db = team.connect()
        self.addCleanup(self.db.close)

    def test_train_reload_shadow_and_gap(self):
        raw = pd.DataFrame(dict(t=np.arange(8000) * 60, volume=10.0))
        raw["close"] = raw["open"] = 100 + np.sin(raw.t / 600)
        raw["low"] = raw.close - 1
        raw["high"] = raw.close + 1
        m = pd.DataFrame(
            [
                dict(
                    ticker=f"KXBTC15M-{n}",
                    decision=n * 900 + 300,
                    known=n * 900 + 905,
                    target=n % 2,
                )
                for n in range(6, 260)
            ]
        )
        r = btc.fit(m, raw, btc.ROOT / "1")
        self.assertFalse(r["eligible"])
        with self.assertRaises(ValueError):
            btc.activate("1", True)
        btc.activate("1")
        start = 300 * 900
        now = start + 305
        x = dict(
            ticker="KXBTC15M-X", start=start, end=start + 900, bar=now - 65, quoted=now
        )
        with self.db:
            self.db.executemany(
                "insert into candles values('BTC',?,?,?,?,?,?)",
                raw[["t", "low", "high", "open", "close", "volume"]].itertuples(
                    index=False, name=None
                ),
            )
        with self.assertRaisesRegex(ValueError, "promotion"):
            team.forecast("BTC", self.k["assets"]["BTC"], x, now, self.k, db=self.db)
        self.assertTrue(0 < x["prob"] < 1 and x["shadow"])
        self.assertNotIn("chief", x)
        self.db.execute("delete from candles where t=?", (x["bar"],))
        with self.assertRaisesRegex(ValueError, "61 consecutive"):
            btc.predict(self.db, x, now)
        with self.assertRaisesRegex(ValueError, "aligned"):
            btc.predict(self.db, dict(x, ticker="KXETH15M-X"), now)

    def test_cache_repair(self):
        b = LiveCandleBuffer()
        self.addCleanup(b.collector.session.close)
        end = pd.Timestamp("2026-12-18T10:45Z")
        t = end - pd.Timedelta(minutes=5)
        b.buffer = pd.DataFrame(
            [[2.0, 2.0, 2.0, 2.0, 3.0], [2.0, 4.0, 1.0, 2.0, 3.0]],
            columns=b.COLUMNS,
            index=[t, t + pd.Timedelta(minutes=1)],
        )
        r = Mock()
        with patch.object(b.collector.session, "get", return_value=r):
            r.json.return_value = [[t.timestamp(), 2, 2, 2, 2, 3]]
            b.recheck_flat(end)
            self.assertEqual(b.buffer.high.iloc[0], 2)
            r.json.return_value = [
                [t.timestamp(), 1, 3, 2, 2, 6],
                [end.timestamp(), 1, 4, 3, 2, 5],
            ]
            b.recheck_flat(end)
        self.assertEqual(list(b.buffer.high), [3, 4])
        self.assertEqual(
            json.loads((b.directory / "revisions.jsonl").read_text())["old"]["high"], 2
        )

    def test_feeds(self):
        atom = Mock(
            content=b'<feed xmlns="http://www.w3.org/2005/Atom"><entry><title>CPI</title><updated>2025-02-01T08:00:00-05:00</updated></entry></feed>'
        )
        rss = Mock(
            content=b"<rss><item><title>BTC - CoinDesk</title><pubDate>Tue, 07 Jan 2025 09:00:00 GMT</pubDate></item></rss>"
        )
        with patch.object(team.requests, "get", return_value=atom):
            self.assertEqual(team.headlines("BLS jobs", "a")[0][0][0], "CPI")
        with patch.object(
            team.requests,
            "get",
            side_effect=[team.requests.Timeout(), team.requests.Timeout(), rss],
        ):
            self.assertEqual(team.headlines("CoinDesk", "a")[1], "Google News index")

    def test_forward(self):
        t = int(time.time())
        x = dict(
            account=1,
            start=t - 300,
            end=t + 600,
            ticker="KXETH15M-T",
            error="flat 1m candle",
            UP=0.55,
            DOWN=0.47,
            spread=0.02,
            quoted=t,
            decision="NO TRADE",
        )
        for i in range(2):
            self.db.execute(
                "insert into journal values(?,?,?)", (t, "ETH", json.dumps(x))
            )
        self.db.execute("insert into outcomes values(?,?,?)", (x["ticker"], 1, t + 610))
        self.assertFalse(report(self.db, t)["models"])
        r = report(self.db, t + 620)
        self.assertEqual(r["eth_pressure_only_blocked_minutes"], 1)
        self.assertEqual(r["models"][0]["contracts"], 1)
        self.assertEqual(r["realized_usd"], 0)

    def test_skipped_is_not_income(self):
        t = int(time.time())
        x = dict(
            account=1,
            ticker="KXBTC15M-TEST",
            model="paper",
            prob=0.85,
            predicted=t,
            quoted=t,
            start=t - 120,
            end=t + 780,
            UP=0.5,
            DOWN=0.52,
            UPDepth=2,
            side="UP",
            spread=0.02,
            max_spread=0.04,
            fee_rate=0.07,
            slippage=0.01,
            chief=True,
            risk="Position limit",
            decision="NO TRADE",
        )
        for _ in range(2):
            self.db.execute(
                "insert into journal values(?,?,?)", (t, "BTC", json.dumps(x))
            )
        self.db.execute("insert into outcomes values(?,?,?)", (x["ticker"], 1, t + 800))
        r = report(self.db, t + 810)
        self.assertEqual(r["skipped_proposals"], 1)
        self.assertEqual(r["hypothetical_one_unit_usd"], 0.47)
        self.assertEqual(r["realized_usd"], 0)
        self.assertEqual(r["models"][0]["accuracy"], 1)

    def test_report_cli_and_read_only_uri(self):
        path = Path("data/team/team.db")
        with patch("builtins.print") as output:
            main()
        self.assertEqual(json.loads(output.call_args.args[0])["closed"], 0)
        folder = Path("paper #1 %")
        folder.mkdir()
        copy = folder / "ledger.db"
        with closing(sqlite3.connect(copy)) as target:
            self.db.backup(target)
        with closing(open_ledger(copy)) as db:
            self.assertEqual(
                db.execute("select count(*) from accounts").fetchone()[0], 1
            )
            with self.assertRaises(sqlite3.OperationalError):
                db.execute("delete from accounts")
        missing = path.with_name("missing.db")
        with self.assertRaises(sqlite3.OperationalError):
            open_ledger(missing)
        self.assertFalse(missing.exists())

    def test_contract_breakdown(self):
        t = int(time.time())
        for edge in (-0.06, -0.03):
            x = dict(
                account=1,
                ticker="KXETH15M-X",
                start=t - 90,
                end=t + 810,
                model="Raw Market",
                prob=0.84,
                side="UP",
                edge=edge,
                quoted=t,
                predicted=t,
                decision="NO TRADE",
            )
            self.db.execute(
                "insert into journal values(?,?,?)", (t, "ETH", json.dumps(x))
            )
        data = report(self.db, t)["since_last_entry"]["ETH"]
        self.assertEqual(data["furthest_stage"], {"Below current net edge": 1})
        self.assertEqual(data["best_recorded_edge_at_current_confidence_cents"], -3)
