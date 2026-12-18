import tempfile, unittest, time
from unittest.mock import Mock, patch
from pathlib import Path
from src import team


class TeamTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = team.connect(Path(tmp.name))
        self.addCleanup(self.db.close)
        self.k = team.read("team.json")
        self.t = int(time.time())
        self.x = dict(
            ticker="KXETH15M-TEST",
            start=self.t - 300,
            end=self.t + 600,
            bar=self.t - 70,
            quoted=self.t,
            predicted=self.t,
            chief=True,
            price=0.5,
            fee=0.02,
            n=1,
            edge=0.2,
            side="UP",
            UPDepth=1,
            spread=0.02,
            regime="Sideways",
            prob=0.72,
            RSI=50,
        )

    def run_order(self, **changes):
        x = {**self.x, **changes}
        team.decide(self.db, {"ETH": x}, self.k, self.t)
        return x["risk"]

    def test_veto(self):
        for change in [
            dict(chief=False),
            dict(price=1),
            dict(n=2),
            dict(quoted=self.t - 60),
            dict(bar=self.t - 140),
            dict(spread=-0.1),
            dict(end=self.t + 20),
        ]:
            self.assertNotEqual(self.run_order(**change), "Approved")
        self.db.execute("update control set halt=1")
        self.db.commit()
        self.assertEqual(self.run_order(), "Emergency stop")
        self.assertEqual(
            self.db.execute("select count(*) from trades").fetchone()[0], 0
        )

    def test_accounting(self):
        self.assertEqual(self.run_order(), "Approved")
        self.assertEqual(self.run_order(), "Duplicate")
        self.k["exposure"] = 1
        self.assertEqual(self.run_order(ticker="other"), "Budget")
        self.db.execute("update journal set payload=json_set(payload,'$.end',0)")
        self.db.commit()
        client = Mock()
        client.get_market.return_value = dict(
            ticker=self.x["ticker"], status="finalized", result="no"
        )
        team.settle(self.db, client)
        team.settle(self.db, client)
        self.assertEqual(self.db.execute("select pnl from trades").fetchone()[0], -0.52)
        self.k["loss_streak"] = 1
        self.assertEqual(self.run_order(ticker="another"), "Loss streak")

    def test_rank(self):
        team.decide(
            self.db,
            {"ETH": self.x, "BTC": dict(self.x, ticker="BTC", edge=0.3)},
            self.k,
            self.t,
        )
        self.assertEqual(
            self.db.execute("select a from trades").fetchall()[0][0], "BTC"
        )
        self.assertEqual(
            self.db.execute("select count(*) from journal").fetchone()[0], 2
        )

    def test_news_cutoff(self):
        self.db.executemany(
            "insert into candles(a,t,c) values('BTC',?,?)", [(0, 100), (120, 150)]
        )
        self.assertFalse(team.reactions(self.db, "BTC", {"published": 60}, 179))
        self.assertEqual(
            team.reactions(self.db, "BTC", {"published": 60}, 180), {"1": 0.5}
        )

    def test_no_eth_transfer(self):
        with patch.object(
            team,
            "read",
            return_value=dict(
                ticker=self.x["ticker"],
                ready=True,
                prediction_parity_passed=True,
                mode="paper",
                live_trading_enabled=False,
                asset="ETH",
            ),
        ):
            with self.assertRaises(ValueError):
                team.forecast("BTC", self.k["assets"]["BTC"], self.x, self.t, self.k)
