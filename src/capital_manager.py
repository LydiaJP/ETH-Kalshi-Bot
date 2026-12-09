"""Read-only Kalshi capital verification."""

import json
from decimal import Decimal
from pathlib import Path

import pandas as pd
import yaml


class CapitalManager:
    def __init__(self):

        self.config = yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))

        self.settings = self.config["capital_management"]

        self.snapshot_path = Path("data/live/account/account_snapshot.json")

        if self.config["bot"]["mode"] != "paper":
            raise RuntimeError("Paper mode required.")

        if self.config["bot"]["live_trading_enabled"] is not False:
            raise RuntimeError("Live trading disabled.")

    @staticmethod
    def money(value):

        amount = Decimal(str(value))

        if not amount.is_finite() or amount < 0:
            raise ValueError("Invalid balance.")

        return amount

    def read_balance(self):

        snapshot = json.loads(self.snapshot_path.read_text(encoding="utf-8"))

        if snapshot.get("connected") is not True:
            raise RuntimeError("Account disconnected.")

        if snapshot.get("mode") != "read_only":
            raise RuntimeError("Read-only mode required.")

        if snapshot.get("live_trading_enabled") is not False:
            raise RuntimeError("Unsafe account mode.")

        now = pd.Timestamp.now(tz="UTC")
        timestamp = pd.Timestamp(snapshot["timestamp"])

        age = (now - timestamp).total_seconds()

        maximum_age = self.settings["maximum_balance_age_seconds"]

        if not 0 <= age <= maximum_age:
            raise RuntimeError("Stale account snapshot.")

        balance = snapshot["balance"]

        total = self.money(balance["balance_dollars"])

        exchange_index = int(self.settings["exchange_index"])

        breakdown = {}

        for item in balance["balance_breakdown"]:
            index = int(item["exchange_index"])

            if index in breakdown:
                raise RuntimeError("Duplicate exchange balance.")

            breakdown[index] = self.money(item["balance"])

        if exchange_index not in breakdown:
            raise RuntimeError("Required exchange balance missing.")

        if abs(sum(breakdown.values()) - total) > Decimal("0.01"):
            raise RuntimeError("Account balance reconciliation failed.")

        exchange_balance = breakdown[exchange_index]

        return {
            "timestamp": now.isoformat(),
            "snapshot_age_seconds": age,
            "total_cash": float(total),
            "exchange_index": exchange_index,
            "exchange_cash": float(exchange_balance),
            "exchange_balances": {str(k): float(v) for k, v in breakdown.items()},
            "portfolio_value": float(self.money(balance["portfolio_value_dollars"])),
            "balance_reconciled": True,
            "cross_exchange_access_verified": False,
            "mode": "paper",
            "live_trading_enabled": False,
        }

    def calculate_limits(self, starting_balance):

        capital = self.money(starting_balance)

        if capital <= 0:
            raise ValueError("No starting capital.")

        daily_loss = min(Decimal("3"), capital * Decimal("0.20"))

        total_loss = min(Decimal("5"), capital / Decimal("3"))

        allocation = Decimal(str(self.settings["maximum_allocation_fraction"]))

        if not 0 < allocation <= Decimal("0.10"):
            raise ValueError("Invalid allocation limit.")

        return {
            "starting_balance": float(capital),
            "maximum_initial_trade": float(capital * allocation),
            "maximum_allocation_fraction": float(allocation),
            "maximum_daily_loss": float(daily_loss),
            "maximum_total_loss": float(total_loss),
            "minimum_balance": float(capital - total_loss),
            "profit_milestone": 100.0,
            "stop_at_milestone": False,
            "live_trading_enabled": False,
        }


def main():

    manager = CapitalManager()
    balance = manager.read_balance()

    print("=" * 60)
    print("CAPITAL MANAGEMENT VERIFICATION")
    print("=" * 60)

    print(json.dumps(balance, indent=4))

    print("\nEXCHANGE-SPECIFIC RISK LIMITS")

    print(json.dumps(manager.calculate_limits(balance["exchange_cash"]), indent=4))

    print("\nTOTAL ACCOUNT RISK LIMITS - HYPOTHETICAL")

    print(json.dumps(manager.calculate_limits(balance["total_cash"]), indent=4))

    print("\nPASS: Read-only capital verification")
    print("Database balances modified: False")
    print("Real orders placed: 0")


if __name__ == "__main__":
    main()
