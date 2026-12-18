"""Regression tests for Streamlit's cross-thread fragment dispatch."""

import runpy
import sqlite3
import sys
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from unittest.mock import MagicMock, patch

from src import team


class DashboardDatabaseTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.worker = team.connect(self.root)
        self.addCleanup(self.worker.close)

    def test_retained_fragments_run_on_other_threads(self):
        # Keep the initial script thread alive to avoid OS thread-ID reuse.
        st = MagicMock()
        st.fragment.side_effect = lambda **kw: lambda fn: fn
        st.sidebar.radio.return_value = "AI Team"
        st.radio.return_value = "ETH"

        def columns(spec):
            result = [
                MagicMock() for _ in range(spec if isinstance(spec, int) else len(spec))
            ]
            for col in result:
                col.button.return_value = False
            return result

        st.columns.side_effect = columns
        connect = team.connect

        def local(**kwargs):
            return connect(self.root, **kwargs)

        with patch("dashboard.paper.st", st), patch(
            "dashboard.team_views.st", st
        ), patch.dict(sys.modules, streamlit=st), patch.object(team, "connect", local):
            app = runpy.run_path(
                str(Path(__file__).resolve().parents[1] / "team_app.py")
            )
            with ThreadPoolExecutor(max_workers=2) as pool:
                for _ in range(3):
                    futures = [pool.submit(app[name]) for name in ("timers", "show")]
                    team.decide(
                        self.worker,
                        {"BTC": {"error": "Offline"}},
                        team.read("team.json"),
                        int(time.time()),
                    )
                    for future in futures:
                        future.result(timeout=15)
        self.assertEqual(
            self.worker.execute("select count(*) from journal").fetchone()[0], 3
        )

    def test_reader_during_write_and_rollback(self):
        with self.worker:
            self.worker.execute("update control set halt=1")
        with self.assertRaisesRegex(RuntimeError, "abort"):
            with self.worker:
                self.worker.execute("update control set halt=0")
                with closing(team.connect(self.root, initialize=False)) as reader:
                    self.assertEqual(
                        reader.execute("pragma journal_mode").fetchone()[0], "wal"
                    )
                    self.assertEqual(
                        reader.execute("select halt from control").fetchone()[0], 1
                    )
                raise RuntimeError("abort")
        with closing(team.connect(self.root)) as reopened:
            self.assertEqual(
                reopened.execute("select halt from control").fetchone()[0], 1
            )
            self.assertEqual(
                reopened.execute("pragma integrity_check").fetchone()[0], "ok"
            )

    def test_existing_records_survive_wal_upgrade(self):
        path = self.root / "legacy"
        path.mkdir()
        with closing(sqlite3.connect(path / "team.db")) as db, db:
            db.execute("create table journal(t integer,a text,payload text)")
            db.execute("insert into journal values(?,?,?)", (1, "ETH", "original"))
            db.execute("create table control(id integer primary key,halt integer)")
            db.execute("insert into control values(1,1)")
        with closing(team.connect(path)) as db:
            self.assertEqual(
                tuple(db.execute("select * from journal").fetchone()),
                (1, "ETH", "original"),
            )
            self.assertEqual(db.execute("select halt from control").fetchone()[0], 1)
            self.assertEqual(db.execute("pragma integrity_check").fetchone()[0], "ok")
