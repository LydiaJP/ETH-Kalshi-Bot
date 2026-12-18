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
            prob=0.82,
            RSI=50,
        )

    def run_order(self, **changes):
        x = {**self.x, **changes}
        team.decide(self.db, {"ETH": x}, self.k, self.t)
        return x["risk"]

    def test_empty_book(self):
        from datetime import datetime, timezone

        client = Mock()

        def stamp(t):
            return datetime.fromtimestamp(t, timezone.utc).isoformat()

        client.get_open_markets.return_value = [
            dict(
                ticker=self.x["ticker"],
                status="active",
                market_type="binary",
                open_time=stamp(self.x["start"]),
                close_time=stamp(self.x["end"]),
            )
        ]
        for empty in ("no_dollars", "yes_dollars"):
            book = dict(no_dollars=[[0.5, 2]], yes_dollars=[[0.49, 1]])
            book[empty] = []
            client.get.return_value = {"orderbook_fp": book}
            out = {}
            with self.assertRaisesRegex(ValueError, "empty order book side"):
                team.inspect_market(client, "ETH", self.k["assets"]["ETH"], out)
            self.assertNotIn("quoted", out)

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
        team.wallet.mark(
            self.db,
            self.x["ticker"],
            {"yes_dollars": [[0.49, 1]]},
            self.t,
            self.t,
            self.k,
        )
        self.k["exposure"] = 1
        self.assertEqual(self.run_order(ticker="KXETH15M-other"), "Budget")
        self.db.execute("update trades set expiry=0")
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
        self.assertEqual(self.run_order(ticker="KXETH15M-another"), "Loss streak")

    def test_rank(self):
        team.decide(
            self.db,
            {"ETH": self.x, "BTC": dict(self.x, ticker="KXBTC15M-TEST", edge=0.3)},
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

    def test_recent_candle_window_and_gap(self):
        end = self.t // 60 * 60
        rows = [[t, 1, 2, 1, 2, 3] for t in range(end - 3600, end, 60)]
        with patch.object(team.time, "time", return_value=self.t), patch.object(
            team.requests, "get"
        ) as get:
            get.return_value.json.return_value = rows
            self.assertEqual(len(team.candles(self.db, "BTC")), 60)
            self.assertEqual(get.call_args.kwargs["params"]["end"], end)
            rows.pop(15)
            with self.assertRaisesRegex(ValueError, "stale"):
                team.candles(self.db, "BTC")

    def test_cli(self):
        import os

        path = Path(self.db.execute("pragma database_list").fetchone()[2]).parent
        connect = team.connect
        with patch.object(
            team, "connect", side_effect=lambda: connect(path)
        ), patch.dict(
            os.environ, {"KALSHI_LIVE_TRADING_ENABLED": "false"}
        ), patch.object(
            team, "news", return_value=[]
        ), patch.object(
            team, "inspect_market", side_effect=ValueError("Offline")
        ), patch(
            "builtins.print"
        ), patch.object(
            team, "EthProducer"
        ) as producer:

            self.assertEqual(team.main(["--status"]), 1)
            self.assertEqual(team.main(["--once"]), 0)
            producer.return_value.run.assert_called_once_with(once=True)
            self.assertEqual(team.main(["--status"]), 0)
            self.assertEqual(team.main(["--halt"]), 0)
            self.assertEqual(self.run_order(), "Emergency stop")
            os.environ["KALSHI_LIVE_TRADING_ENABLED"] = "true"
            with patch("sys.stderr"), self.assertRaises(SystemExit):
                team.main(["--once"])
