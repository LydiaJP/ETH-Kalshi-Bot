import json
from decimal import Decimal

import pandas as pd

from src.live_capital import LiveCapitalVerifier
from src.live_order_journal import LiveOrderJournal


class AccountExposureAudit:
    def __init__(self):
        self.capital = LiveCapitalVerifier()
        self.journal = LiveOrderJournal()

    def run(self):
        snapshot = json.loads(self.capital.path.read_text(encoding="utf-8"))
        capital = self.capital.verify(snapshot)

        now = pd.Timestamp.now(tz="UTC")
        started = pd.Timestamp(snapshot["started_at"])
        completed = pd.Timestamp(snapshot["timestamp"])

        age = (now - started).total_seconds()
        duration = (completed - started).total_seconds()

        blockers = []

        if not 0 <= age <= 15:
            blockers.append("ACCOUNT_DATA_STALE")

        if not 0 <= duration <= 10:
            blockers.append("SNAPSHOT_DURATION_INVALID")

        completeness = {}

        for section in (
            "positions",
            "orders",
            "fills",
            "settlements",
        ):
            complete = snapshot.get(section, {}).get("complete") is True

            completeness[section] = complete

            if not complete:
                blockers.append(f"INCOMPLETE_{section.upper()}")

        positions = snapshot["positions"]["market_positions"]
        orders = snapshot["orders"]["orders"]
        fills = snapshot["fills"]["fills"]
        settlements = snapshot["settlements"]["settlements"]

        active_positions = []

        for position in positions:
            value = position.get("position_fp", position.get("position"))

            if value is None:
                blockers.append("UNKNOWN_POSITION_QUANTITY")
                continue

            quantity = Decimal(str(value))

            if not quantity.is_finite():
                blockers.append("INVALID_POSITION_QUANTITY")
                continue

            if quantity != 0:
                active_positions.append(
                    {
                        "ticker": position.get("ticker"),
                        "quantity": str(quantity),
                    }
                )

        active_orders = []

        terminal_states = {
            "executed",
            "canceled",
            "cancelled",
            "rejected",
        }

        for order in orders:
            status = str(order.get("status", "")).lower()

            if status not in terminal_states:
                active_orders.append(
                    {
                        "ticker": order.get("ticker"),
                        "status": status,
                    }
                )

        if active_positions:
            blockers.append("EXISTING_ACCOUNT_POSITIONS")

        if active_orders:
            blockers.append("EXISTING_ACCOUNT_ORDERS")

        journal = self.journal.status()

        if journal["unresolved_orders"]:
            blockers.append("UNRESOLVED_LOCAL_ORDERS")

        return {
            "timestamp": now.isoformat(),
            "snapshot_age_seconds": age,
            "snapshot_duration_seconds": duration,
            "pagination_complete": completeness,
            "total_cash": capital["total_account_cash"],
            "exchange_cash": capital["exchange_available_cash"],
            "active_positions": active_positions,
            "active_orders": active_orders,
            "historical_fills": len(fills),
            "historical_settlements": len(settlements),
            "unresolved_local_orders": journal["unresolved_orders"],
            "safety_halted": journal["halted"],
            "audit_passed": not blockers,
            "blockers": sorted(set(blockers)),
            "mode": "read_only",
            "live_submission_authorized": False,
            "order_placed": False,
        }


def main():
    result = AccountExposureAudit().run()

    print(json.dumps(result, indent=4))

    if result["audit_passed"]:
        print("\nPASS: Account exposure audit")
    else:
        print("\nBLOCKED: Account exposure audit")

    print("Live trading: DISABLED")
    print("Real orders placed: 0")


if __name__ == "__main__":
    main()
