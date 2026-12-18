"""Read-only forward evidence plus isolated paper pipeline tests."""

from contextlib import closing
import json
import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from src import team, wallet, paper_config


def inspect(db, base, now):
    db.execute("begin")
    if db.execute("pragma quick_check").fetchone()[0] != "ok":
        print("SQLite check failed")
        return 1
    raw = wallet.config(db, base, raw=True)
    saved = json.loads(wallet.account(db)["settings"])
    old = list(paper_config.legacy_rejections(raw))
    if not old:
        print("Previous veto not reproduced with current settings")
    for key in old:
        print(
            "Previous veto field",
            key,
            type(raw[key]).__name__,
            "saved settings" if key in saved else "team.json",
        )
    k = wallet.config(db, base)
    if problems := list(paper_config.errors(k)):
        print("BLOCKED", *problems)
        return 1
    print(
        "Risk configuration valid | portfolio %",
        k["portfolio_pct"],
        "asset %",
        k["asset_pct"],
        "optional USD cap",
        k.get("exposure", "off"),
    )
    fresh = team.report(db, k)
    s = wallet.state(db, k, now)
    print(
        "Paper entries",
        len(s["rows"]),
        "open",
        len(s["opened"]),
        "realized USD",
        s["realized"] / 100,
    )
    if db.execute("select halt from control").fetchone()[0]:
        print("BLOCKED | Emergency stop is set. Check the dashboard before resuming.")
        return 1
    if s["equity"] is None:
        print(
            "BLOCKED | Missing executable mark for",
            [ticker for ticker, value in s["marks"].items() if value is None],
        )
        return 1
    windows = {}
    scan = None
    current = int(now) // 900 * 900
    latest = {}
    for t, payload in db.execute(
        "select t,payload from journal where a='ETH' and t>=? order by t desc,rowid desc",
        (current - 1800,),
    ):
        x = json.loads(payload)
        if x.get("account") != s["id"] or t > now:
            continue
        if not latest:
            latest = x
            scan = x.get("stop_scan")
        if (
            x.get("source") == "live_v4"
            and x.get("complete")
            and len(x.get("methods", {})) == 6
            and x.get("ticker", "").startswith("KXETH15M-")
            and x["start"]
            < x["observation"]
            <= x["received"]
            <= x["predicted"]
            <= t
            < x["end"]
            == x["start"] + 900
            and x["observation"] == (t - 10) // 60 * 60
            and t - x["received"] <= k["prediction_age"]
        ):
            windows.setdefault(x["start"], (x["ticker"], t))
    for start, (ticker, t) in sorted(windows.items()):
        print("Aligned ETH V4", ticker, round(now - t, 1), "seconds ago")
    blockers = []
    if not fresh:
        blockers.append(
            "Journal missing or older than 30s. Check both worker timestamps above."
        )
    if scan is None:
        blockers.append(
            "No stop scan in latest ETH cycle. Check continuous worker version and startup."
        )
    else:
        print(f"Stop monitor scan age {now-scan:.1f}s")
        if not 0 <= now - scan <= 45:
            blockers.append(
                "Stop scan stale or clock mismatch. Check worker terminal for monitor errors."
            )
    if latest.get("risk", "").startswith("Invalid risk configuration"):
        blockers.append(latest["risk"])
    if "Settlement" in latest.get("warnings", []):
        blockers.append("Settlement sync unavailable. Check exchange connectivity.")
    if blockers:
        for reason in blockers:
            print("BLOCKED |", reason)
        return 1
    print("Recent stop monitor scan True")
    if (
        len(
            {
                windows[start][0]
                for start in (current - 1800, current - 900, current)
                if start in windows
            }
        )
        != 3
        or now - windows[current][1] > k["prediction_age"]
    ):
        print(
            "WAIT | need three consecutive ETH contracts including a fresh current observation"
        )
        return 2
    print(
        "Forward evidence OK | recent worker, stop scan and two ETH transitions. BTC model readiness and actual fills are separate."
    )
    return 0


def main():
    if os.getenv("KALSHI_LIVE_TRADING_ENABLED", "false").strip().lower() != "false":
        print("Set KALSHI_LIVE_TRADING_ENABLED=false")
        return 1
    print("Running isolated simulated execution, rollover and stop tests", flush=True)
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "unittest",
            "src.test_team_eth",
            "src.test_wallet",
            "src.test_team",
            "src.test_concurrent",
        ]
    )
    if result.returncode:
        print("Isolated checks failed. Inspecting local settings anyway.")
    uri = (team.ROOT / "team.db").resolve().as_uri() + "?mode=ro"
    try:
        with closing(sqlite3.connect(uri, uri=True, timeout=10)) as db:
            db.row_factory = sqlite3.Row
            status = inspect(
                db,
                json.loads(Path("team.json").read_text(encoding="utf-8-sig")),
                time.time(),
            )
        if result.returncode:
            print("BLOCKED | Isolated tests failed. See first FAIL or ERROR above.")
            return 1
        return status
    except (sqlite3.Error, ValueError, KeyError, TypeError) as exc:
        print("Check team.json and existing worker database", type(exc).__name__)
        return 1


if __name__ == "__main__":
    sys.exit(main())
