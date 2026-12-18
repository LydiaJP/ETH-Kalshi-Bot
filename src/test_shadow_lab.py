import json, unittest, tempfile
from pathlib import Path
from unittest.mock import patch
from contextlib import closing
import pandas as pd
from src import team, shadow_lab as lab, btc_live as btc
from src.live_candle_buffer import LiveCandleBuffer


class Lab(unittest.TestCase):
    def setUp(self):
        self.k = team.read("team.json")
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def tape(self, n=1):
        for i in range(n):
            start = i * 900
            for delay in (120, 132, 145):
                x = dict(
                    ticker=f"KXETH15M-{i}",
                    start=start,
                    end=start + 900,
                    UP=0.70,
                    DOWN=0.32,
                    UPDepth=2,
                    DOWNDepth=2,
                    spread=0.02,
                )
                yield start + delay, "ETH", x, 1, start + 905, dict.fromkeys(
                    lab.METHODS, 0.77
                )

    def test_replay(self):
        rows = lab.replay(self.tape(), self.k)
        self.assertEqual(len(rows), 30)
        for r in rows:
            self.assertEqual(r["contracts"], 1)
            self.assertEqual(r["fills"], int(r["profile"] != "Current"))
            self.assertEqual(r["net_usd"], 0.27 * r["fills"])

    def test_no_peeking(self):
        # The 30th result arrives five seconds into contract 31.
        self.assertEqual(len(lab.replay(self.tape(31), self.k)), 30)
        rows = lab.replay(self.tape(32), self.k)
        self.assertEqual(len(rows), 40)
        self.assertEqual(rows[-1]["contracts"], 1)

    def test_changed_forecast_cancels_pending(self):
        tape = list(self.tape())[:2]
        tape[1][-1].update(dict.fromkeys(lab.METHODS, 0.05))
        self.assertFalse(any(r["fills"] for r in lab.replay(tape, self.k)))

    def test_btc_profiles(self):
        tape = []
        for t, _, x, y, known, _ in self.tape():
            x["ticker"] = "KXBTC15M-1"
            tape.append((t, "BTC", x, y, known, {"BTC minute test": 0.79}))
        rows = lab.replay(tape, self.k)
        self.assertEqual(len(rows), 5)
        self.assertEqual(rows[0]["fills"], 0)
        self.assertEqual(rows[1]["fills"], 1)

    def test_lost_edge_or_depth(self):
        for change in [
            dict(UPDepth=0),
            dict(UP=0.8, DOWN=0.22),
            dict(risk="Emergency stop"),
        ]:
            tape = list(self.tape())[:2]
            tape[1][2].update(change)
            self.assertFalse(any(r["fills"] for r in lab.replay(tape, self.k)))

    def test_ledger_unchanged(self):
        with closing(team.connect(self.root)) as db:
            with db:
                db.execute("update accounts set created=0")
                for t, a, x, y, known, p in self.tape():
                    x.update(
                        account=1,
                        retry_version=1,
                        methods=p,
                        complete=True,
                        quoted=t,
                        predicted=t,
                        received=t,
                        observation=(t - 10) // 60 * 60,
                        source="live_v4",
                    )
                    db.execute(
                        "insert into journal values(?,?,?)", (t, a, json.dumps(x))
                    )
                db.execute(
                    "insert into outcomes values(?,?,?)", (x["ticker"], y, known)
                )
            db.execute("pragma query_only=on")
            self.assertFalse(lab.study(db, 900)["shadow_results"])
            r = lab.study(db, 910)
            self.assertEqual(len(r["shadow_results"]), 30)
            self.assertEqual(r["remaining_to_100"], 100)
            self.assertEqual(r["eth_minutes"]["since_retry_update"]["usable"], 1)

    def test_explicit_activation(self):
        pointer = self.root / "current.json"
        pointer.write_text('{"run":"7","paper":false}')
        with patch.object(btc, "ROOT", self.root), patch.object(
            btc, "load", return_value=(None, dict(sha256="abc", eligible=True))
        ), patch.dict(btc.os.environ, KALSHI_LIVE_TRADING_ENABLED="false"):
            for run, sha in [("8", "abc"), ("7", "xyz")]:
                with self.assertRaises(ValueError):
                    btc.activate(run, True, sha)
                self.assertFalse(json.loads(pointer.read_text())["paper"])
            btc.activate("7", True, "abc")
            self.assertTrue(json.loads(pointer.read_text())["paper"])
            btc.activate("7")
            self.assertFalse(json.loads(pointer.read_text())["paper"])

    def test_retry(self):
        b = LiveCandleBuffer.__new__(LiveCandleBuffer)
        end = b.last_refresh = pd.Timestamp("2026-01-01T00:00Z")
        b.buffer = pd.DataFrame(
            dict(high=[1.0], low=[1.0]), index=[end - pd.Timedelta(minutes=1)]
        )
        b.utc_now = lambda: end + pd.Timedelta(seconds=12)
        b.schedule_flat_retry(end)
        self.assertFalse(b.retry_due(end))
        b.utc_now = lambda: end + pd.Timedelta(seconds=32)
        self.assertTrue(b.retry_due(end))
        b.buffer["high"] = 2.0
        b.schedule_flat_retry(end)
        self.assertFalse(b.retry_due(end))
