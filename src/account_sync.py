
import argparse
import json
import os
import time
import uuid
from pathlib import Path
from datetime import datetime, timezone

from src.kalshi_account import KalshiAccount


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data" / "live" / "account"

SNAPSHOT_FILE = OUTPUT / "account_snapshot.json"
STATUS_FILE = OUTPUT / "account_status.json"


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def atomic_write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary = path.with_name(
        f".{path.name}.{uuid.uuid4().hex}.tmp"
    )

    try:
        temporary.write_text(
            json.dumps(data, indent=2, allow_nan=False),
            encoding="utf-8",
        )

        for attempt in range(6):
            try:
                os.replace(temporary, path)
                return
            except PermissionError:
                if attempt == 5:
                    raise
                time.sleep(0.1 * (attempt + 1))
    finally:
        temporary.unlink(missing_ok=True)


class AccountSync:

    def __init__(self, balance_only=False):
        self.balance_only = balance_only
        self.client = KalshiAccount()
        self.successful_cycles = 0
        self.failed_cycles = 0
        self.last_success = None

    def save_status(self, status, error=None):
        atomic_write(
            STATUS_FILE,
            {
                "timestamp": utc_now(),
                "status": status,
                "connected": status == "CONNECTED",
                "mode": "read_only",
                "live_trading_enabled": False,
                "successful_cycles": self.successful_cycles,
                "failed_cycles": self.failed_cycles,
                "last_success": self.last_success,
                "error": error,
            },
        )

    def refresh(self):
        try:
            if self.balance_only:
                balance = self.client.get_balance()
                if any(type(balance.get(key)) is not int for key in ("balance", "portfolio_value")):
                    raise ValueError("Expected balances in cents")
                snapshot = dict(
                    timestamp=utc_now(), mode="read_only", environment="production",
                    live_trading_enabled=False, balance=balance,
                    positions={"complete": False, "market_positions": []},
                )
            else:
                snapshot = self.client.snapshot()

            atomic_write(SNAPSHOT_FILE, snapshot)

            self.successful_cycles += 1
            self.last_success = snapshot["timestamp"]

            self.save_status("CONNECTED")

            balance = snapshot["balance"]

            print(
                f"[{utc_now()}] "
                f"CONNECTED | "
                f"Cash: ${balance['balance'] / 100:.2f} | "
                f"Portfolio: "
                f"${balance['portfolio_value'] / 100:.2f}",
                flush=True,
            )

            return True

        except Exception as error:
            self.failed_cycles += 1

            self.save_status(
                "ERROR",
                error=type(error).__name__,
            )

            print(
                f"[{utc_now()}] "
                f"SYNC ERROR: {error}",
                flush=True,
            )

            return False

    def run(self, interval=5, once=False):
        print("=" * 60)
        print("KALSHI PERSONAL ACCOUNT MONITOR")
        print("Mode: READ ONLY")
        print("Live trading: DISABLED")
        print(f"Refresh interval: {interval} seconds")
        print("=" * 60)

        failures = 0

        try:
            while True:
                started = time.monotonic()

                success = self.refresh()

                if once:
                    return success

                failures = 0 if success else failures + 1

                delay = min(
                    60,
                    interval * (2 ** min(failures, 4)),
                )

                elapsed = time.monotonic() - started

                time.sleep(max(0.5, delay - elapsed))

        except KeyboardInterrupt:
            print("\nAccount synchronization stopped.")
            self.save_status("STOPPED")
            return True

        finally:
            self.client.session.close()


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--once",
        action="store_true",
    )

    parser.add_argument(
        "--interval",
        type=int,
        default=5,
    )

    parser.add_argument("--balance-only", action="store_true",
                        help="Fetch only the signed portfolio balance")
    args = parser.parse_args()

    if args.interval < 5:
        parser.error("Minimum refresh interval is 5 seconds.")

    sync = AccountSync(balance_only=args.balance_only)

    success = sync.run(
        interval=args.interval,
        once=args.once,
    )

    if not success:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
