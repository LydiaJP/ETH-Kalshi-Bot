import tempfile, sqlite3, time, unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from src import team, wallet


class WalletTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.db = team.connect(self.root)
        self.addCleanup(self.db.close)
        self.k = team.read("team.json")
        self.k["exposure"] = 2  # Regression coverage for saved legacy dollar limits
        self.t = int(time.time())
        self.ticker = "KXETH15M-X"

    def state(self):
        return wallet.state(self.db, self.k, self.t + 10)

    def order(self, db=None, a="ETH", **kw):
        x = dict(
            ticker=f"KX{a}15M-X",
            start=self.t - 300,
            end=self.t + 600,
            bar=self.t - 70,
            quoted=self.t,
            predicted=self.t,
            chief=True,
            price=0.5,
            fee=0.02,
            n=1,
            edge=0.3,
            side="UP",
            UPDepth=200,
            DOWNDepth=200,
            spread=0.02,
            regime="Sideways",
            prob=0.8,
            RSI=60,
        )
        x.update(kw)
        team.decide(db or self.db, {a: x}, self.k, self.t)
        return x

    def mark(self, p, n, dt=1):
        wallet.mark(
            self.db,
            self.ticker,
            {"yes_dollars": [[p, n]], "no_dollars": [[0.74, 200]]},
            self.t + dt,
            self.t + dt,
            self.k,
        )

    def settle(self, up):
        with self.db:
            wallet.settle(self.db, self.ticker, up, self.t + 601, self.k)

    def test_saved_numeric_settings(self):
        settings = dict(
            loss_streak=3.0, exposure="2.00", mode="paper", live_trading_enabled=False
        )
        wallet.configure(self.db, settings, 5000, True)
        raw = wallet.config(self.db, self.k, raw=True)
        self.assertEqual(set(team.paper_config.legacy_rejections(raw)), set(settings))
        self.assertEqual(self.order()["decision"], "Paper UP")
        self.assertLessEqual(self.state()["exposure"], 200)
        self.assertEqual(wallet.config(self.db, self.k, raw=True), raw)

    def test_invalid_settings_block_both_assets(self):
        for key, value in [
            ("loss_streak", 2.5),
            ("exposure", True),
            ("size_pct", "bad"),
            ("fee_rate", float("nan")),
            ("stop_pct", 0),
            ("max_age", -1),
            ("live_trading_enabled", True),
        ]:
            old = self.k.copy()
            self.k[key] = value
            for a in ("ETH", "BTC"):
                x = self.order(a=a)
                self.assertEqual(x["decision"], "NO TRADE")
                self.assertIn(
                    key if key != "live_trading_enabled" else "paper mode", x["risk"]
                )
            self.k = old
        self.assertFalse(self.state()["rows"])
        self.k.update(mode="paper", loss_streak="3")
        self.assertEqual(self.order(a="BTC")["decision"], "Paper UP")

    def test_default_and_persistence(self):
        self.assertEqual(self.state()["cash"], 5000)
        self.assertEqual(self.state()["budget"], 500)
        self.assertEqual(self.order()["n"], 3)
        self.assertEqual(self.order()["risk"], "Duplicate")
        self.assertEqual(self.state()["cash"], 4844)
        with closing(team.connect(self.root)) as other:
            self.assertEqual(wallet.state(other, self.k, self.t)["cash"], 4844)
        self.settle(True)
        self.settle(True)
        self.assertEqual(self.state()["budget"], 514)
        self.assertEqual(self.state()["cash"], 5144)
        self.assertEqual(self.state()["realized"], 144)

    def test_size(self):
        self.k.update(exposure=25, daily_loss=20, total_loss=20, drawdown_pct=50)
        x = self.order()
        self.assertEqual(x["n"], 9)
        self.assertEqual(self.state()["exposure"], 466)
        self.settle(False)
        self.assertEqual(self.state()["budget"], 453)
        self.assertEqual(self.state()["fees"], 16)
        self.assertEqual(wallet.fee(1, 50, self.k), 2)
        self.assertEqual(
            self.order(UPDepth=0, ticker="KXETH15M-Y")["risk"], "Size or depth"
        )

    def test_partial_gap(self):
        self.order()
        self.mark(0.26, 5)
        self.assertEqual(self.state()["value"], 78)
        self.mark(0.25, 1, 2)
        self.assertEqual(self.state()["opened"][0]["qty"], 2)
        self.mark(0.25, 1, 3)
        self.assertEqual(self.state()["opened"][0]["qty"], 2)
        self.mark(0.12, 2, 4)
        s = self.state()
        self.assertEqual(s["cash"], 4886)
        self.assertEqual(s["realized"], -114)
        self.assertEqual(s["fees"], 10)
        self.assertAlmostEqual(s["worst"], 0.0228)
        self.assertFalse(s["opened"])
        self.settle(True)
        self.assertEqual(self.state()["cash"], 4886)

    def test_down_and_halt(self):
        self.order(side="DOWN", prob=0.2)
        self.db.execute("update control set halt=1")
        self.db.commit()
        self.mark(0.1, 5)
        self.assertEqual(self.state()["value"], 222)
        wallet.mark(
            self.db,
            self.ticker,
            {"no_dollars": [[0.25, 1]]},
            self.t + 2,
            self.t + 2,
            self.k,
        )
        self.assertEqual(self.state()["opened"][0]["qty"], 2)
        self.settle(False)
        self.assertEqual(self.state()["cash"], 5066)
        self.assertEqual(self.order()["risk"], "Emergency stop")

    def test_unfilled_stale(self):
        self.order()
        self.mark(0.01, 50)
        self.assertEqual(self.state()["opened"][0]["qty"], 3)
        wallet.mark(
            self.db,
            self.ticker,
            {"yes_dollars": [[0.2, 3]]},
            self.t + 2,
            self.t + 12,
            self.k,
        )
        self.assertIsNone(self.state()["equity"])
        self.mark(0.2, 0, 13)
        self.assertEqual(self.state()["opened"][0]["qty"], 3)
        self.mark(0.3, 3, 14)
        self.assertFalse(self.state()["opened"])

    def test_concurrency(self):
        def run(a):
            with closing(team.connect(self.root, initialize=False)) as db:
                return self.order(db, a)

        with ThreadPoolExecutor(2) as pool:
            orders = list(pool.map(run, ["ETH", "BTC"]))
        self.assertEqual(sum(x["risk"] == "Approved" for x in orders), 1)
        self.assertLessEqual(self.state()["exposure"], 200)
        self.assertEqual(self.db.execute("pragma integrity_check").fetchone()[0], "ok")

    def test_limits(self):
        self.k["exposure"] = 0.5
        self.assertEqual(self.order()["risk"], "Budget")
        self.k.update(exposure=2, daily_loss=0.51)
        self.assertEqual(self.order()["risk"], "Loss budget")
        self.k.update(daily_loss=3)
        self.order()
        self.settle(False)
        self.k.update(drawdown_pct=2)
        self.assertEqual(self.order(ticker="KXETH15M-Y")["risk"], "Drawdown")

    def test_settings_cash(self):
        with self.assertRaises(ValueError):
            wallet.configure(self.db, {}, 6000, False)
        with self.assertRaises(ValueError):
            wallet.configure(self.db, {}, 6000, True)
        wallet.configure(self.db, {"size_pct": 5}, 5000, True)
        with closing(team.connect(self.root)) as other:
            self.assertEqual(wallet.config(other, self.k)["size_pct"], 5)
        wallet.adjust(self.db, self.k, 1000, "Deposit", True)
        self.assertEqual(self.state()["adjusted"], 5000)
        self.assertEqual(self.state()["budget"], 600)
        wallet.adjust(self.db, self.k, -500, "Withdrawal", True)
        self.assertEqual(self.state()["realized"], 0)
        self.order()
        with self.assertRaises(ValueError):
            wallet.configure(self.db, {}, 6000, True, True)
        self.settle(True)
        wallet.configure(self.db, {}, 6000, True, True)
        self.assertEqual(self.state()["cash"], 6000)
        self.assertEqual(
            self.db.execute("select count(*) from archived_trades_1").fetchone()[0], 1
        )

    def test_archive(self):
        old = self.root / "old"
        old.mkdir()
        with closing(sqlite3.connect(old / "team.db")) as db, db:
            db.execute("create table trades(ticker text)")
            db.execute("insert into trades values('prior')")
        with closing(team.connect(old)) as db:
            self.assertEqual(
                db.execute("select ticker from archived_trades_0").fetchone()[0],
                "prior",
            )
            self.assertEqual(wallet.state(db, self.k, self.t)["cash"], 5000)

    def test_additional_exit_and_same_price_depth(self):
        self.order()
        wallet.request_exit(self.db, self.ticker, "Emergency exit")
        self.mark(0.49, 1)
        self.mark(0.49, 1, 2)
        self.assertEqual(self.state()["opened"][0]["qty"], 2)
        self.mark(0.49, 3, 3)
        self.assertEqual(self.state()["rows"][0]["exit_reason"], "Emergency exit")
        self.assertEqual(self.db.execute("select sum(n) from exits").fetchone()[0], 3)

    def test_risk_and_fixed_base(self):
        self.k.update(compound=False, max_positions=1)
        self.order(UPDepth=1)
        self.mark(0.49, 100, 0)
        self.assertEqual(self.order(a="BTC")["risk"], "Position limit")
        self.settle(True)
        self.assertEqual(self.state()["budget"], 500)
        self.assertEqual(self.order(prob=float("nan"))["risk"], "Invalid probability")

    def test_monitor_get_only(self):
        from unittest.mock import patch, Mock
        from email.utils import formatdate

        self.order()
        monitor = wallet.Monitor(
            lambda **kw: team.connect(self.root, **kw), lambda: self.k
        )
        response = Mock(status_code=200, headers={"Date": formatdate(usegmt=True)})
        response.json.return_value = {
            "orderbook_fp": {"yes_dollars": [["0.20", "6.00"]]}
        }
        with patch("requests.Session") as client, patch.object(
            monitor.stop, "wait", side_effect=lambda _: monitor.stop.set()
        ):
            session = client.return_value.__enter__.return_value
            session.get.return_value = response
            monitor.thread.start()
            monitor.thread.join(5)
            session.get.assert_called_once()
            session.post.assert_not_called()
            self.assertIsNotNone(monitor.last_scan)
        self.assertFalse(self.state()["opened"])
