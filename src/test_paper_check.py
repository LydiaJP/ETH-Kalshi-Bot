import json
import unittest
import tempfile
from contextlib import closing
from pathlib import Path
from unittest.mock import patch
from src import team, paper_check


class ForwardEvidence(unittest.TestCase):
    @patch("builtins.print")
    def test_read_only(self, output):
        base = team.read("team.json")
        with tempfile.TemporaryDirectory() as d, closing(team.connect(Path(d))) as db:
            now = int(team.time.time()) // 900 * 900 + 142
            for i in range(3):
                t = now - (2 - i) * 900
                row = dict(
                    account=1,
                    source="live_v4",
                    complete=True,
                    methods=dict.fromkeys("abcdef", 0.7),
                    ticker=f"KXETH15M-{i}",
                    start=t - 142,
                    end=t + 758,
                    observation=t - 22,
                    received=t - 10,
                    predicted=t - 5,
                    stop_scan=t - 1,
                    risk="Insufficient probability or net edge",
                    decision="NO TRADE",
                )
                with db:
                    db.execute(
                        "insert into journal values(?,?,?)", (t, "ETH", json.dumps(row))
                    )
                    db.execute(
                        "insert into journal values(?,?,?)",
                        (
                            t,
                            "BTC",
                            json.dumps(dict(row, risk="No matching model output")),
                        ),
                    )
                db.execute("pragma query_only=ON")
                with db, patch.object(team.time, "time", return_value=t):
                    self.assertEqual(
                        paper_check.inspect(db, base, t), 0 if i == 2 else 2
                    )
                db.execute("pragma query_only=OFF")
            with db:
                db.execute(
                    "update journal set payload=json_set(payload,'$.stop_scan',?) where t=? and a='ETH'",
                    (now + 0.25, now),
                )
            with db, patch.object(team.time, "time", return_value=now + 0.5):
                self.assertEqual(paper_check.inspect(db, base, now + 0.5), 0)
            with patch.object(team.time, "time", return_value=now + 60):
                self.assertEqual(paper_check.inspect(db, base, now + 60), 1)
            self.assertEqual(db.execute("select count(*) from trades").fetchone()[0], 0)
