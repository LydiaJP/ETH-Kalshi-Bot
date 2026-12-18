"""Fixed paper-only container commands. No account keys required."""

import json
import os
from pathlib import Path
import sqlite3
import sys
import time
from contextlib import closing


def check():
    if os.getenv("KALSHI_LIVE_TRADING_ENABLED", "").strip().lower() != "false":
        raise SystemExit("Container requires live trading disabled")
    if (
        any(os.getenv(k) for k in ("KALSHI_API_KEY_ID", "KALSHI_PRIVATE_KEY_PATH"))
        or Path(".env").exists()
    ):
        raise SystemExit("Do not mount credentials in the paper container")
    k = json.loads(Path("team.json").read_text(encoding="utf-8-sig"))
    if (
        k.get("mode", "paper") != "paper"
        or k.get("live_trading_enabled", False) is not False
    ):
        raise SystemExit("Paper mode required")


def healthy():
    with closing(
        sqlite3.connect("file:data/team/team.db?mode=ro", uri=True, timeout=5)
    ) as db:
        now = time.time()
        for a in ("BTC", "ETH"):
            row = db.execute(
                "select t,payload from journal where a=? order by rowid desc limit 1",
                (a,),
            ).fetchone()
            if (
                not row
                or not 0 <= now - row[0] < 180
                or not 0 <= now - (json.loads(row[1]).get("stop_scan") or 0) < 180
            ):
                return False
    return True


def main(args):
    check()
    if args == ["health"]:
        return int(not healthy())
    if args == ["dashboard"]:
        os.execv(
            sys.executable,
            [
                sys.executable,
                "-m",
                "streamlit",
                "run",
                "team_app.py",
                "--server.address=0.0.0.0",
                "--server.port=8501",
                "--server.headless=true",
                "--browser.gatherUsageStats=false",
            ],
        )
    if args != ["worker"]:
        raise SystemExit("Unknown service")
    import fcntl
    from src import team
    from src.team_eth import FILES

    with open("data/worker.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not all(Path(p).is_file() for p in FILES):
            print(
                "Missing private ETH bundle. Market monitoring only for ETH.",
                flush=True,
            )
        return team.main([])


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
