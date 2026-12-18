import os, time, unittest, tempfile
from pathlib import Path
from unittest.mock import patch
from contextlib import closing
import cloud
from src import team, wallet
from src.paper_compare import proposal, compare


class Concurrent(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        self.db = team.connect(self.root)
        self.addCleanup(self.db.close)
        self.k = team.read("team.json")
        self.t = int(time.time())

    def submit(self, i, *assets, **changes):
        items = {a: dict(proposal(a, i, self.t), **changes) for a in assets}
        team.decide(self.db, items, self.k, self.t)
        return [x["risk"] for x in items.values()]

    def state(self):
        return wallet.state(self.db, self.k, self.t + 1)

    def test_paired(self):
        self.assertEqual(self.submit(0, "BTC", "ETH"), ["Approved"] * 2)
        self.assertLessEqual(self.state()["exposure"], 300)
        self.assertEqual(self.submit(0, "BTC", "ETH"), ["Duplicate"] * 2)
        self.assertEqual(self.state()["cash"] + self.state()["exposure"], 5000)

    def test_four_reopen_and_independent_exit(self):
        for i in range(2):
            self.assertEqual(self.submit(i, "BTC", "ETH", UPDepth=1), ["Approved"] * 2)
        self.assertEqual(self.submit(2, "ETH"), ["Position limit"])
        with closing(team.connect(self.root)) as db:
            self.assertEqual(len(wallet.state(db, self.k, self.t + 1)["opened"]), 4)
            wallet.mark(
                db,
                "KXETH15M-SIM0",
                {"yes_dollars": [[0.15, 2]]},
                self.t + 1,
                self.t + 1,
                self.k,
            )
        self.assertEqual(len(self.state()["opened"]), 3)
        self.assertEqual(self.submit(3, "BTC"), ["Asset position limit"])

    def test_correlation(self):
        self.k.update(correlated_pct=2)
        self.assertEqual(self.submit(0, "ETH"), ["Approved"])
        self.assertEqual(self.submit(1, "BTC"), ["Correlated exposure"])
        self.assertEqual(self.submit(1, "BTC", cross={}), ["Correlated exposure"])
        self.assertEqual(
            self.submit(1, "BTC", cross=dict(recent=0.2, correlation=0.3)), ["Approved"]
        )

    def test_thresholds(self):
        self.assertEqual(self.submit(0, "ETH", prob=0.74), ["Insufficient net edge"])
        self.k.update(asset_pct=1)
        self.assertEqual(self.submit(0, "ETH"), ["Budget"])
        self.k.update(asset_pct=20, portfolio_pct=1)
        self.assertEqual(self.submit(0, "ETH"), ["Budget"])
        self.k.update(portfolio_pct=35)
        self.assertEqual(self.submit(0, "BTC", UPDepth=1), ["Approved"])
        self.assertEqual(
            self.submit(1, "BTC", side="DOWN", prob=0.1), ["Conflicting position"]
        )

    def test_cloud(self):
        for enabled in ("true", "1", ""):
            with patch.dict(
                os.environ, KALSHI_LIVE_TRADING_ENABLED=enabled
            ), self.assertRaises(SystemExit):
                cloud.main(["worker"])
        with patch.dict(
            os.environ, KALSHI_LIVE_TRADING_ENABLED="false"
        ), self.assertRaises(SystemExit):
            cloud.main(["live"])

    def test_paired_comparison(self):
        one, many = compare(1), compare(4)
        self.assertEqual(one["joint_loss_windows"], 0)
        self.assertGreater(many["joint_loss_windows"], 0)
        for m in (one, many):
            self.assertEqual(m["skipped"] + m["trades"], 24)
            self.assertGreater(m["fees_usd"], 0)
