
import json
from decimal import Decimal
from pathlib import Path
from datetime import datetime, timezone

from src.demo_reconciliation import DemoReconciliation
from src.reliable_io import atomic_json, worker_lock

ROOT = Path("data/demo_execution")

def verify(record, engine, *, legacy_first_buy=False):
    if record["environment"] != "demo":
        raise PermissionError("DEMO_ONLY")

    payload = record["request"]
    ticker = payload["ticker"]
    client_id = payload["client_order_id"]

    number = engine.number

    matches = [
        order for order in engine.fetch(
            "/portfolio/orders", "orders", ticker
        )
        if order["client_order_id"] == client_id
    ]

    if len(matches) != 1:
        return {
            "state": "RECOVERY_BLOCKED",
            "matching_orders": len(matches),
            "retry_allowed": False
        }

    order = matches[0]

    if not order.get("order_id"):
        raise ValueError("MISSING_ORDER_ID")
    intent = record.get("intent")

    if intent is None:
        if not legacy_first_buy:
            raise ValueError("MISSING_ORIGINAL_INTENT")

        intent = {
            "side": "YES",
            "action": "BUY",
            "price": payload["price"]
        }

    side = intent["side"]
    action = intent["action"]

    if side not in ("YES", "NO"):
        raise ValueError("INVALID_SIDE")

    if action not in ("BUY", "SELL"):
        raise ValueError("INVALID_ACTION")

    expected_side = (
        "bid" if (side, action) in (
            ("YES", "BUY"), ("NO", "SELL")
        ) else "ask"
    )

    outcome = "yes" if expected_side == "bid" else "no"
    limit = number(intent["price"])
    expected_price = (
        limit if side == "YES"
        else Decimal(1) - limit
    )

    if (
        payload["side"] != expected_side
        or number(payload["price"]) != expected_price
        or order["ticker"] != ticker
        or order["exchange_index"] != 2
        or order["book_side"] != expected_side
        or order["outcome_side"] != outcome
    ):
        raise ValueError("ORDER_IDENTITY_MISMATCH")

    requested = number(payload["count"])
    filled = number(order["fill_count_fp"])
    remaining = number(order["remaining_count_fp"])

    if (
        requested <= 0
        or requested % Decimal("0.01")
        or filled % Decimal("0.01")
        or number(order["initial_count_fp"]) != requested
        or filled > requested
        or remaining % Decimal("0.01")
        or filled + remaining > requested
    ):
        raise ValueError("INVALID_ORDER_QUANTITY")

    if order["status"] == "resting":
        return {
            "state": "ORDER_RESTING", "ticker": ticker,
            "order_id": order["order_id"], "client_order_id": client_id,
            "retry_allowed": False,
        }
    if order["status"] not in ("executed", "canceled", "cancelled") or remaining != 0:
        return {"state": "ORDER_UNRESOLVED", "retry_allowed": False}

    fills = [
        fill for fill in engine.fetch(
            "/portfolio/fills", "fills", ticker
        )
        if fill["order_id"] == order["order_id"]
    ]

    quantity = Decimal(0)
    gross = Decimal(0)
    fees = Decimal(0)
    seen = set()

    for fill in fills:
        if not fill["fill_id"] or fill["fill_id"] in seen:
            raise ValueError("DUPLICATE_FILL")

        seen.add(fill["fill_id"])

        if (
            fill["ticker"] != ticker
            or fill["exchange_index"] != 2
            or fill["book_side"] != expected_side
            or fill["outcome_side"] != outcome
        ):
            raise ValueError("FILL_IDENTITY_MISMATCH")

        qty = number(fill["count_fp"])
        price = number(
            fill[side.lower() + "_price_dollars"]
        )

        if (
            qty <= 0
            or qty % Decimal("0.01")
            or not 0 < price < 1
        ):
            raise ValueError("INVALID_FILL")

        if action == "BUY" and price > limit:
            raise ValueError("BUY_LIMIT_VIOLATION")

        if action == "SELL" and price < limit:
            raise ValueError("SELL_LIMIT_VIOLATION")

        quantity += qty
        gross += qty * price
        fees += number(fill["fee_cost"])

    official_fees = (
        number(order["maker_fees_dollars"])
        + number(order["taker_fees_dollars"])
    )

    if quantity != filled or fees != official_fees:
        raise ValueError("FILL_RECONCILIATION_FAILED")

    if action == "BUY":
        official_cost = (
            number(order["maker_fill_cost_dollars"])
            + number(order["taker_fill_cost_dollars"])
        )

        if gross != official_cost:
            raise ValueError("COST_MISMATCH")

    cash_change = (
        -gross - fees if action == "BUY"
        else gross - fees
    )

    timestamps = [
        datetime.fromisoformat(fill["created_time"]) for fill in fills
        if fill.get("created_time")
    ]
    if fills and len(timestamps) != len(fills):
        if record.get("automated"):
            raise ValueError("MISSING_FILL_TIME")
        timestamps = []
    if any(item.tzinfo is None for item in timestamps):
        raise ValueError("NAIVE_FILL_TIME")
    executed_at = max(timestamps).astimezone(timezone.utc).isoformat() if timestamps else None

    result = {
        "state": "FILLS_VERIFIED",
        "executed_at": executed_at,
        "fill_ids": sorted(seen),
        "environment": "demo",
        "order_id": order["order_id"],
        "client_order_id": client_id,
        "ticker": ticker,
        "side": side,
        "action": action,
        "quantity": str(quantity),
        "gross": str(gross),
        "fees": str(fees),
        "cash_change": str(cash_change),
        "original_response_required": False,
        "recovery_verified": True,
        "retry_allowed": False,
        "balance_reconciled": False,
        "production_orders_placed": 0
    }

    return result


def recover(path, engine=None):
    path = Path(path)
    record = json.loads(path.read_text(encoding="utf-8"))
    engine = engine if engine is not None else DemoReconciliation()
    result = verify(record, engine, legacy_first_buy=path.name == "first_buy.json")
    if result["state"] == "FILLS_VERIFIED":
        atomic_json(path.with_name(path.stem + "_recovered.json"), result)
    return result


if __name__ == "__main__":
    with worker_lock(ROOT / "recovery.lock"):
        print(json.dumps(
            recover(ROOT / "first_buy.json"),
            indent=2
        ))

    print("Additional orders placed: 0")
    print("Production trading: DISABLED")
