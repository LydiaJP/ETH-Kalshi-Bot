import json
from pathlib import Path
from decimal import Decimal

import pandas as pd

from src.capital_manager import CapitalManager


class LiveCapitalVerifier:
    ROOT = Path(__file__).resolve().parents[1]

    def __init__(self):
        self.manager = CapitalManager()
        self.path = self.ROOT / "data/live/account/account_snapshot.json"

    def verify(self, snapshot=None):
        if snapshot is None:
            snapshot = json.loads(self.path.read_text(encoding="utf-8"))

        if snapshot.get("environment") != "production":
            raise RuntimeError("INVALID_ENVIRONMENT")

        if snapshot.get("connected") is not True:
            raise RuntimeError("ACCOUNT_DISCONNECTED")

        if snapshot.get("mode") != "read_only":
            raise RuntimeError("INVALID_ACCOUNT_MODE")

        if snapshot.get("live_trading_enabled") is not False:
            raise RuntimeError("UNEXPECTED_LIVE_STATE")

        now = pd.Timestamp.now(tz="UTC")
        timestamp = pd.Timestamp(snapshot["timestamp"])

        age = (now - timestamp).total_seconds()

        if not 0 <= age <= 10:
            raise RuntimeError("STALE_ACCOUNT_SNAPSHOT")

        balance = snapshot["balance"]

        total = self.manager.money(balance["balance_dollars"])

        balances = {}

        for item in balance["balance_breakdown"]:
            index = int(item["exchange_index"])

            if index in balances:
                raise RuntimeError("DUPLICATE_EXCHANGE")

            balances[index] = self.manager.money(item["balance"])

        if abs(sum(balances.values()) - total) > Decimal("0.01"):
            raise RuntimeError("BALANCE_MISMATCH")

        exchange_index = int(self.manager.settings["exchange_index"])

        if exchange_index != 2:
            raise RuntimeError("UNEXPECTED_EXCHANGE")

        if exchange_index not in balances:
            raise RuntimeError("MISSING_EXCHANGE_BALANCE")

        cash = balances[exchange_index]

        if cash <= 0:
            raise RuntimeError("NO_EXCHANGE_CAPITAL")

        limits = self.manager.calculate_limits(cash)

        return {
            "verified": True,
            "timestamp": now.isoformat(),
            "snapshot_age_seconds": age,
            "environment": "production",
            "exchange_index": exchange_index,
            "total_account_cash": str(total),
            "exchange_available_cash": str(cash),
            "capital_basis": str(cash),
            "cross_exchange_access_verified": False,
            "risk_limits": limits,
            "paper_balance_used": False,
            "live_submission_authorized": False,
            "mode": "read_only",
            "order_placed": False,
        }


def main():
    verifier = LiveCapitalVerifier()

    result = verifier.verify()

    print(json.dumps(result, indent=4))

    print("\nPASS: Production capital verified")
    print("PASS: Paper capital excluded")
    print("PASS: Exchange-specific limits calculated")
    print("Real orders placed: 0")


if __name__ == "__main__":
    main()
