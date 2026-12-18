import base64, json, tempfile, unittest
from unittest.mock import patch, Mock
from pathlib import Path
import numpy as np
import pandas as pd
from cryptography.hazmat.primitives.asymmetric import rsa, padding
from cryptography.hazmat.primitives import hashes
from src import team, intelligence as mi, btc_research as btc, event_study as events
from src.kalshi_account import KalshiAccount
from src import account_sync


def fixture(n=40):
    rows = []
    for i in range(n):
        start = 1700000100 + 900 * i
        for j in (1, 2, 3):
            row = dict(
                start=start,
                t=start + j * 60,
                end=start + 900,
                known=start + 910,
                ticker=f"KXETH15M-TEST{i}",
                target=int(i % 2 == 0),
                spot=100 + j * 0.001,
                UP=0.5,
                DOWN=0.52,
                spread=0.02,
                eligible=True,
                liquid=True,
            )
            row.update(dict.fromkeys(mi.METHODS, 0.8))
            row["Raw Market"] = 0.49
            row["ETH Only"] = 0.9 if i % 2 == 0 else 0.1
            rows.append(row)
    return pd.DataFrame(rows)


def to_holdout(f):
    d = f.rename(
        columns={
            "spot": "reference_price",
            "spread": "kalshi_spread",
            "UP": "kalshi_yes_ask",
            "DOWN": "kalshi_no_ask",
            "start": "contract_start",
            "end": "contract_end",
            "t": "timestamp",
            "known": "settlement_ts",
            **{m: "probability_" + m.lower().replace(" ", "_") for m in mi.METHODS},
        }
    )
    for c in ("timestamp", "contract_start", "contract_end", "settlement_ts"):
        d[c] = pd.to_datetime(d[c], unit="s", utc=True)
    d["kalshi_log_volume"] = 2
    return d


class IntelligenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.db = team.connect(self.root)
        self.addCleanup(self.db.close)
        self.k = team.read("team.json")

    def test_metrics(self):
        p = self.root / "sample.csv"
        to_holdout(fixture(2)).to_csv(p, index=False)
        scores = mi.evaluate(mi.historical(p), self.k)
        json.dumps(scores, allow_nan=False)
        self.assertEqual({r["Method"] for r in scores["regimes"]}, set(mi.METHODS))
        raw, cal = scores["scores"][:2]
        self.assertEqual(raw["Trades"], 0)
        self.assertEqual(cal["Trades"], 2)
        self.assertAlmostEqual(cal["Net USD"], -0.06)
        self.assertAlmostEqual(cal["Max drawdown"], 0.53)
        self.assertAlmostEqual(cal["EV / trade"], 0.27)
        self.assertAlmostEqual(cal["Profit factor"], 0.47 / 0.53)
        self.assertAlmostEqual(cal["Precision UP"], 0.5)
        self.assertAlmostEqual(cal["Brier"], 0.34)
        self.assertAlmostEqual(cal["Calibration error"], 0.3)
        self.assertAlmostEqual(cal["Log loss"], -np.log(0.8 * 0.2) / 2)

    def test_no_lookahead(self):
        f = fixture()
        p, choice, _ = mi.contextual(f)
        self.assertEqual(choice[-1], "ETH Only")
        f.loc[100:, "target"] = 0
        self.assertEqual(mi.contextual(f)[0][:102], p[:102])
        f.known = f.end.max() + 100
        self.assertEqual(set(mi.contextual(f)[1]), {"Raw Market"})
        f.loc[0, "known"] = 0
        with self.assertRaises(ValueError):
            mi.evaluate(f, self.k)

    def test_delay_depth_and_costs(self):
        f = fixture(2)
        f.loc[f.index % 3 == 1, "liquid"] = False
        self.assertEqual(mi.evaluate(f, self.k)["eligible_pairs"], 0)
        f.liquid = True
        f.loc[f.index % 3 != 0, ["UP", "DOWN"]] = [0.8, 0.22]
        self.assertEqual(mi.evaluate(f, self.k)["scores"][1]["Trades"], 0)

    def test_forward(self):
        f = fixture(1)
        for x in f.to_dict("records"):
            x.update(
                observation=x["t"],
                quoted=x["t"],
                max_quote_age=20,
                complete=True,
                UPDepth=1,
                DOWNDepth=1,
                methods={m: x[m] for m in mi.METHODS},
            )
            for i in range(2):
                self.db.execute(
                    "insert into journal values(?,'ETH',?)", (x["t"] + i, json.dumps(x))
                )
        self.assertTrue(mi.forward(self.db).empty)
        self.db.execute(
            "insert into outcomes values(?,?,?)", (x["ticker"], 1, x["known"])
        )
        r = mi.evaluate(mi.forward(self.db), self.k, live=True)
        self.assertEqual(r["rows"], 3)
        self.assertEqual(r["scores"][1]["Trades"], 1)

    def test_btc(self):
        t = np.arange(4000) * 60
        price = 100 + np.sin(t)
        raw = pd.DataFrame(
            dict(t=t, open=price, close=price, high=price + 1, low=price - 1, volume=10)
        )
        m = pd.DataFrame(
            [
                dict(
                    ticker=f"KXBTC15M-{i}",
                    decision=i * 900,
                    known=i * 900 + 610,
                    target=i % 2,
                )
                for i in range(5, 255)
            ]
        )
        d = btc.dataset(m, raw)
        raw.loc[raw.t >= m.decision.min(), "close"] += 0.1
        pd.testing.assert_series_equal(d.iloc[0], btc.dataset(m, raw).iloc[0])
        report = btc.train(d, self.root / "study")
        self.assertEqual(report["holdout"], 50)
        self.assertEqual(len(report["development_folds"]), 3)
        self.assertFalse(report["deployed"])

    def test_event_cutoff(self):
        self.db.executemany(
            "insert into candles(a,t,c) values('BTC',?,?)",
            [(0, 100), (60, 110), (120, 130)],
        )
        e = dict(published=60, seen=61, category="ETF", sentiment="Neutral")
        self.assertFalse(events.windows(self.db, "BTC", e, 119))
        self.assertAlmostEqual(events.windows(self.db, "BTC", e, 120)[1]["Move %"], 10)
        self.assertEqual(len(events.study(self.db, e, 180)), 8)

    def test_readonly(self):
        c = KalshiAccount.__new__(KalshiAccount)
        c.key_id = "test"
        c.private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        c.session = Mock()
        c.session.get.return_value.status_code = 200
        c.session.get.return_value.json.return_value = {
            "balance": 100,
            "portfolio_value": 120,
        }
        with patch.object(account_sync, "KalshiAccount", return_value=c), patch.object(
            account_sync, "SNAPSHOT_FILE", self.root / "snapshot"
        ), patch.object(account_sync, "STATUS_FILE", self.root / "status"):
            self.assertTrue(account_sync.AccountSync(balance_only=True).refresh())
            self.assertEqual(
                team.read(self.root / "snapshot")["balance"]["balance"], 100
            )
        h = c.session.get.call_args.kwargs["headers"]
        c.private_key.public_key().verify(
            base64.b64decode(h["KALSHI-ACCESS-SIGNATURE"]),
            (
                h["KALSHI-ACCESS-TIMESTAMP"] + "GET/trade-api/v2/portfolio/balance"
            ).encode(),
            padding.PSS(
                mgf=padding.MGF1(hashes.SHA256()), salt_length=padding.PSS.DIGEST_LENGTH
            ),
            hashes.SHA256(),
        )
        with self.assertRaises(ValueError):
            c.get("/portfolio/other")
        c.session.get.assert_called_once()
        c.session.post.assert_not_called()

    def test_atom_and_fallback(self):
        def get(url, **kwargs):
            if "coindesk" in url:
                raise ValueError("offline")
            if "cointelegraph" in url:
                return Mock(
                    content=b"<rss><channel><item><title>Bitcoin ETF</title><pubDate>Tue, 07 Jan 2025 09:00:00 GMT</pubDate></item></channel></rss>"
                )
            return Mock(
                content=b'<feed xmlns="http://www.w3.org/2005/Atom"><entry><title>CPI release</title><published>2025-01-01T08:00:00-05:00</published></entry></feed>'
            )

        with patch.object(team.requests, "get", side_effect=get):
            self.assertEqual(team.news(self.db), ["CoinDesk"])
            team.news(self.db)
        rows = self.db.execute("select * from news order by published").fetchall()
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["published"], team.stamp("2025-01-01T13:00:00Z"))
        self.assertEqual(rows[1]["source"], "Cointelegraph")
