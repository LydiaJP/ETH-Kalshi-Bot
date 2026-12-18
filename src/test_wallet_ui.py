"""Exercise the real Streamlit script in a disposable project directory."""

from pathlib import Path
from contextlib import chdir, closing
from tempfile import TemporaryDirectory
import shutil
import time
import unittest


class PaperViews(unittest.TestCase):
    def test_refresh_and_settings(self):
        from streamlit.testing.v1 import AppTest
        from src import team, wallet

        root = Path(__file__).resolve().parents[1]
        with TemporaryDirectory() as tmp, chdir(tmp):
            shutil.copy(root / "team.json", ".")
            k = team.read("team.json")
            with closing(team.connect()) as db:
                t = int(time.time())
                x = dict(
                    ticker="KXETH15M-FIXTURE",
                    start=t - 300,
                    end=t + 600,
                    bar=t - 70,
                    quoted=t,
                    predicted=t,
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
                    model="Combined",
                )
                team.decide(db, {"ETH": x}, k, t)
                app = AppTest.from_file(
                    str(root / "team_app.py"), default_timeout=20
                ).run()
                self.assertFalse(app.exception)
                wallet.mark(db, x["ticker"], {"yes_dollars": [[0.2, 50]]}, t, t, k)
                for name in [
                    "Overview",
                    "Performance Analytics",
                    "News Intelligence",
                    "Strategy Lab",
                    "ETH Trading",
                    "Overview",
                    "Settings",
                ]:
                    app.sidebar.radio[0].set_value(name).run()
                    self.assertFalse(app.exception)
                    if name == "Strategy Lab":
                        next(
                            b
                            for b in app.button
                            if b.label == "Compare settled contracts"
                        ).click().run()
                        self.assertFalse(app.exception)
                app.number_input[1].set_value(15.0)
                app.button[1].click().run()
                self.assertEqual(wallet.config(db, k)["size_pct"], 10)
                app.number_input[1].set_value(8.0)
                app.text_input[0].set_value("SAVE")
                app.button[1].click().run()
                self.assertFalse(app.exception)
                saved = wallet.config(db, k)
                self.assertEqual(saved["size_pct"], 8)
                self.assertEqual(team.veto(db, {}, saved, t), "No approval")
                self.assertEqual(
                    db.execute("pragma integrity_check").fetchone()[0], "ok"
                )
