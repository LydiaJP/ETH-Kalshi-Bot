
import json
from decimal import Decimal
from collections import defaultdict
from pathlib import Path


def decimal(value):
    result = Decimal(str(value))
    if not result.is_finite() or result < 0:
        raise ValueError("Invalid financial value")
    return result


def audit(snapshot):
    orders = snapshot["orders"]["orders"]
    fills = snapshot["fills"]["fills"]

    grouped = defaultdict(list)
    seen = set()
    errors = []
    results = []

    for fill in fills:
        fill_id = fill["fill_id"]

        if fill_id in seen:
            errors.append("DUPLICATE_FILL_ID")
            continue

        seen.add(fill_id)
        grouped[fill["order_id"]].append(fill)

    for order in orders:

        ticker = order["ticker"]

        if not ticker.startswith("KXETH15M-"):
            continue

        order_id = order["order_id"]
        records = grouped.get(order_id, [])
        expected = decimal(order["fill_count_fp"])
        quantity = Decimal(0)
        gross = Decimal(0)
        fees = Decimal(0)

        side = order["outcome_side"].lower()
        action = order["action"].lower()

        if side not in ("yes", "no"):
            errors.append("INVALID_ORDER_SIDE")
            continue

        if action not in ("buy", "sell"):
            errors.append("INVALID_ORDER_ACTION")
            continue

        for fill in records:

            if (
                fill["ticker"] != ticker
                or fill["exchange_index"] != order["exchange_index"]
                or fill["outcome_side"].lower() != side
                or fill["book_side"] != order["book_side"]
                or fill["action"].lower() != action
            ):
                errors.append("FILL_IDENTITY_MISMATCH")
                continue

            qty = decimal(fill["count_fp"])
            price = decimal(fill[side + "_price_dollars"])
            fee = decimal(fill["fee_cost"])

            if qty <= 0 or price > 1:
                errors.append("INVALID_FILL")
                continue

            quantity += qty
            gross += qty * price
            fees += fee

        expected_fees = (
            decimal(order["maker_fees_dollars"])
            + decimal(order["taker_fees_dollars"])
        )

        quantity_match = quantity == expected
        fee_match = fees == expected_fees

        cash_change = (
            -gross - fees
            if action == "buy"
            else gross - fees
        )

        results.append({
            "ticker": ticker,
            "exchange_index": order["exchange_index"],
            "side": side,
            "action": action,
            "expected_quantity": str(expected),
            "actual_quantity": str(quantity),
            "actual_fees": str(fees),
            "gross_amount": str(gross),
            "cash_change": str(cash_change),
            "quantity_match": quantity_match,
            "fee_match": fee_match,
        })

    matched = sum(
        row["quantity_match"] and row["fee_match"]
        for row in results
    )

    complete = all(
        snapshot[section].get("complete") is True
        for section in ("orders", "fills")
    )

    return {
        "eth_orders": len(results),
        "matched_orders": matched,
        "unmatched_orders": len(results) - matched,
        "snapshot_complete": complete,
        "errors": errors,
        "results": results,
        "audit_passed": (
            bool(results)
            and matched == len(results)
            and not errors
            and complete
        ),
        "mode": "read_only",
        "live_submission_authorized": False,
        "order_placed": False,
    }


if __name__ == "__main__":

    snapshot = json.loads(
        Path(
            "data/live/account/account_snapshot.json"
        ).read_text(encoding="utf-8-sig")
    )

    result = audit(snapshot)

    print(json.dumps(result, indent=2))
    print("Production databases modified: False")
    print("Network requests made: 0")
    print("Real orders placed: 0")
