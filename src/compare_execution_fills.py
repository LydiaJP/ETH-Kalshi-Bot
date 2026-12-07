
"""Read-only hypothetical fill comparison. No orders or database writes."""

import argparse
import csv
import json
import time

from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal, ROUND_CEILING
from pathlib import Path

from src.compare_execution import rest_asks, compare
from src.stream_execution import (
    read_book,
    StreamUnavailable,
    ROOT,
)
from src.kalshi_client import KalshiClient
from src.validate_stream import stats


OUTPUT = ROOT.parents[1] / "execution_comparison"

D = Decimal
ONE = D("1")
CENT = D("0.01")
FEE_RATE = D("0.07")

BUDGETS = [
    D("0.25"),
    D("0.50"),
    D("0.75"),
    D("1.00"),
]

SLIPPAGES = [
    D("0.00"),
    D("0.01"),
    D("0.02"),
    D("0.03"),
]


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def calculate_fee(quantity, price):
    raw = FEE_RATE * quantity * price * (ONE - price)

    return (
        raw / CENT
    ).to_integral_value(rounding=ROUND_CEILING) * CENT


def affordable_quantity(budget, price):
    if price <= 0 or price >= 1:
        return 0

    quantity = int(budget / price)

    while quantity > 0:
        fee = calculate_fee(quantity, price)

        if quantity * price + fee <= budget:
            return quantity

        quantity -= 1

    return 0


def serialize_levels(book):
    return json.dumps([
        [str(price), str(quantity)]
        for price, quantity in book[:10]
    ])


def hypothetical_fill(book, budget, slippage):
    result = {
        "approved": False,
        "reason": "EMPTY_BOOK",
        "quantity": 0,
        "requested_quantity": 0,
        "best_ask": None,
        "price_limit": None,
        "available_quantity": 0.0,
        "fee": 0.0,
        "cost": 0.0,
    }

    if not book:
        return result

    best_ask = D(str(book[0][0]))
    price_limit = best_ask + slippage

    result["best_ask"] = float(best_ask)
    result["price_limit"] = float(price_limit)

    if price_limit >= ONE:
        result["reason"] = "INVALID_PRICE_LIMIT"
        return result

    quantity = affordable_quantity(
        budget,
        price_limit,
    )

    result["requested_quantity"] = quantity

    if quantity < 1:
        result["reason"] = "INSUFFICIENT_BUDGET"
        return result

    available = sum(
        (
            D(str(q))
            for p, q in book[:10]
            if D(str(p)) <= price_limit
        ),
        D("0"),
    )

    result["available_quantity"] = float(available)

    if available < quantity:
        result["reason"] = "INSUFFICIENT_LIQUIDITY"
        return result

    fee = calculate_fee(quantity, price_limit)
    cost = quantity * price_limit + fee

    result.update(
        approved=True,
        reason="APPROVED",
        quantity=quantity,
        fee=float(fee),
        cost=float(cost),
    )

    return result


def compare_fills(
    websocket_book,
    rest_book,
    budget,
    slippage,
):
    ws = hypothetical_fill(
        websocket_book,
        budget,
        slippage,
    )

    rest = hypothetical_fill(
        rest_book,
        budget,
        slippage,
    )

    both_approved = (
        ws["approved"] and rest["approved"]
    )

    return {
        "budget": float(budget),
        "slippage": float(slippage),

        "ws_approved": ws["approved"],
        "rest_approved": rest["approved"],

        "ws_reason": ws["reason"],
        "rest_reason": rest["reason"],

        "ws_quantity": ws["quantity"],
        "rest_quantity": rest["quantity"],

        "ws_requested_quantity":
            ws["requested_quantity"],

        "rest_requested_quantity":
            rest["requested_quantity"],

        "ws_available_quantity":
            ws["available_quantity"],

        "rest_available_quantity":
            rest["available_quantity"],

        "ws_cost": ws["cost"],
        "rest_cost": rest["cost"],

        "ws_fee": ws["fee"],
        "rest_fee": rest["fee"],

        "approval_agreement":
            ws["approved"] == rest["approved"],

        "quantity_agreement":
            ws["quantity"] == rest["quantity"],

        "both_approved": both_approved,

        "ws_only_approved":
            ws["approved"] and not rest["approved"],

        "rest_only_approved":
            rest["approved"] and not ws["approved"],

        "signed_cost_difference": (
            ws["cost"] - rest["cost"]
            if both_approved else None
        ),

        "signed_quantity_difference": (
            ws["quantity"] - rest["quantity"]
            if both_approved else None
        ),
    }


def enhanced_comparison(a, r, b):
    # Preserve original price and liquidity metrics.
    result = compare(a, r, b)

    fill_rows = []

    for side in ("yes", "no"):
        key = side + "_asks"

        reference = r[key][:10]

        ref_price = D(str(reference[0][0]))

        ref_levels = {
            D(str(p)): D(str(q))
            for p, q in reference
        }

        result[side + "_rest_levels_json"] = (
            serialize_levels(reference)
        )

        for label, snapshot in (
            ("before", a),
            ("after", b),
        ):
            book = snapshot[key][:10]
            prefix = f"{side}_{label}"

            ws_price = D(str(book[0][0]))

            ws_levels = {
                D(str(p)): D(str(q))
                for p, q in book
            }

            result[prefix + "_levels_json"] = (
                serialize_levels(book)
            )

            result[prefix + "_ask"] = float(ws_price)

            result[prefix + "_signed_price_cents"] = (
                float((ws_price - ref_price) * 100)
            )

            common = ref_levels.keys() & ws_levels.keys()

            differences = [
                ws_levels[p] - ref_levels[p]
                for p in common
            ]

            result[prefix + "_signed_quantity_mean"] = (
                float(sum(differences) / len(differences))
                if differences else None
            )

            result[prefix + "_best_quantity_signed"] = (
                float(
                    ws_levels[ref_price]
                    - ref_levels[ref_price]
                )
                if ref_price in ws_levels else None
            )

            result[prefix + "_quantity_overstatements"] = (
                sum(v > 0 for v in differences)
            )

            result[prefix + "_quantity_understatements"] = (
                sum(v < 0 for v in differences)
            )

            result[prefix + "_quantity_exact"] = (
                sum(v == 0 for v in differences)
            )

            for budget in BUDGETS:
                for slippage in SLIPPAGES:
                    fill = compare_fills(
                        book,
                        reference,
                        budget,
                        slippage,
                    )

                    fill.update(
                        side=side,
                        snapshot=label,
                    )

                    fill_rows.append(fill)

    return result, fill_rows


def percentage(count, total):
    return 100 * count / total if total else None


def summarize_fills(rows):
    total = len(rows)

    both = [
        r for r in rows
        if r["both_approved"]
    ]

    costs = [
        abs(r["signed_cost_difference"])
        for r in both
    ]

    return {
        "scenarios": total,

        "both_approved": len(both),

        "approval_agreement_pct": percentage(
            sum(r["approval_agreement"] for r in rows),
            total,
        ),

        "quantity_agreement_pct": percentage(
            sum(r["quantity_agreement"] for r in rows),
            total,
        ),

        "approved_quantity_agreement_pct": percentage(
            sum(r["quantity_agreement"] for r in both),
            len(both),
        ),

        "ws_only_approved": sum(
            r["ws_only_approved"] for r in rows
        ),

        "rest_only_approved": sum(
            r["rest_only_approved"] for r in rows
        ),

        "ws_only_approved_pct": percentage(
            sum(r["ws_only_approved"] for r in rows),
            total,
        ),

        "cost_difference_stats": (
            stats(costs) if costs else None
        ),
    }


def summarize_signed_errors(rows):
    output = {}

    for side in ("yes", "no"):
        for label in ("before", "after"):
            prefix = f"{side}_{label}"

            prices = [
                r[prefix + "_signed_price_cents"]
                for r in rows
            ]

            quantities = [
                r[prefix + "_best_quantity_signed"]
                for r in rows
                if r.get(
                    prefix + "_best_quantity_signed"
                ) is not None
            ]

            output[prefix] = {
                "signed_price_stats": (
                    stats(prices) if prices else None
                ),

                "price_overstatement_pct": percentage(
                    sum(v > 0 for v in prices),
                    len(prices),
                ),

                "price_understatement_pct": percentage(
                    sum(v < 0 for v in prices),
                    len(prices),
                ),

                "best_quantity_comparisons":
                    len(quantities),

                "signed_best_quantity_stats": (
                    stats(quantities)
                    if quantities else None
                ),

                "quantity_overstatement_pct": percentage(
                    sum(v > 0 for v in quantities),
                    len(quantities),
                ),

                "quantity_understatement_pct": percentage(
                    sum(v < 0 for v in quantities),
                    len(quantities),
                ),

                "quantity_exact_pct": percentage(
                    sum(v == 0 for v in quantities),
                    len(quantities),
                ),
            }

    return output


def write_csv(path, rows):
    if not rows:
        return

    fields = list(dict.fromkeys(
        key
        for row in rows
        for key in row
    ))

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=fields,
        )

        writer.writeheader()
        writer.writerows(rows)


def self_test():
    assert calculate_fee(1, D(".50")) == D(".02")
    assert calculate_fee(3, D(".25")) == D(".04")
    print("PASS quadratic fee rounding")

    assert affordable_quantity(
        D("1"), D(".25")
    ) == 3
    print("PASS budget and fee constraint")

    book = [
        (D(".24"), D("10")),
        (D(".25"), D("20")),
    ]

    fill = hypothetical_fill(
        book, D("1"), D(".01")
    )

    assert fill["approved"]
    assert fill["quantity"] == 3
    assert fill["cost"] == 0.79
    print("PASS hypothetical fill")

    fill = hypothetical_fill(
        [(D(".24"), D(".5"))],
        D("1"),
        D(".01"),
    )

    assert not fill["approved"]
    assert fill["reason"] == "INSUFFICIENT_LIQUIDITY"
    print("PASS insufficient fractional liquidity")

    fill = hypothetical_fill(
        [(D(".99"), D("100"))],
        D("1"),
        D(".01"),
    )

    assert not fill["approved"]
    print("PASS invalid price limit")

    fill = hypothetical_fill(
        [
            (D(".24"), D("1")),
            (D(".26"), D("100")),
        ],
        D("1"),
        D(".01"),
    )

    assert not fill["approved"]
    print("PASS liquidity outside price limit rejected")

    result = compare_fills(
        book,
        book,
        D("1"),
        D(".01"),
    )

    assert result["approval_agreement"]
    assert result["quantity_agreement"]
    assert result["signed_cost_difference"] == 0
    print("PASS identical fill agreement")

    result = compare_fills(
        book,
        [(D(".24"), D(".1"))],
        D("1"),
        D(".01"),
    )

    assert result["ws_only_approved"]
    print("PASS WebSocket-only fill detection")

    result = compare_fills(
        [(D(".24"), D(".1"))],
        book,
        D("1"),
        D(".01"),
    )

    assert result["rest_only_approved"]
    print("PASS REST-only fill detection")

    r = {
        "yes_asks": book,
        "no_asks": [
            (D(".77"), D("10")),
        ],
    }

    a = dict(
        r,
        ticker="TEST",
        sequence=1,
    )

    b = dict(
        a,
        sequence=2,
        yes_asks=[
            (D(".24"), D("12")),
            (D(".25"), D("20")),
        ],
    )

    comparison, fills = enhanced_comparison(a, r, b)

    assert comparison["yes_after_best_quantity_signed"] == 2
    assert len(fills) == 64

    print("PASS signed quantity and scenario generation")

    print("\n10/10 tests passed")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--test",
        action="store_true",
    )

    parser.add_argument(
        "--samples",
        type=int,
        default=300,
    )

    args = parser.parse_args()

    if args.test:
        self_test()
        return

    if args.samples < 1:
        parser.error("samples must be positive")

    client = KalshiClient()

    observations = []
    fill_rows = []

    try:
        for i in range(args.samples):
            started = time.monotonic()

            row = {
                "sample": i + 1,
                "timestamp": utc_now(),
            }

            try:
                status = json.loads(
                    (ROOT / "stream_status.json")
                    .read_text(encoding="utf-8")
                )

                ticker = status["ticker"]
                end = status["contract_end"]

                row["ticker"] = ticker

                a = read_book(ticker, end)

                row["before_age_ms"] = (
                    a["book_age_seconds"] * 1000
                )

                rest_started = time.monotonic()

                response = client.get_orderbook(ticker)

                row["rest_latency_ms"] = (
                    time.monotonic() - rest_started
                ) * 1000

                b = read_book(ticker, end)

                row["after_age_ms"] = (
                    b["book_age_seconds"] * 1000
                )

                reference = rest_asks(response)

                metrics, fills = enhanced_comparison(
                    a,
                    reference,
                    b,
                )

                row.update(metrics)
                row["result"] = "COMPARED"

                for fill in fills:
                    fill.update(
                        sample=i + 1,
                        timestamp=row["timestamp"],
                        ticker=ticker,
                    )

                fill_rows.extend(fills)

            except StreamUnavailable as exc:
                row.update(
                    result="BLOCKED",
                    reason=str(exc),
                )

            except Exception as exc:
                row.update(
                    result="ERROR",
                    reason=f"{type(exc).__name__}: {exc}",
                )

            observations.append(row)

            print(
                f"{i + 1}/{args.samples} "
                f"{row['result']} "
                f"{row.get('reason', '')}",
                flush=True,
            )

            time.sleep(
                max(
                    0,
                    1 - (time.monotonic() - started),
                )
            )

    finally:
        client.session.close()

    good = [
        r for r in observations
        if r["result"] == "COMPARED"
    ]

    baseline = [
        r for r in fill_rows
        if r["budget"] == 1.0
        and r["slippage"] == 0.01
    ]

    grouped = {}

    for budget in BUDGETS:
        for slippage in SLIPPAGES:
            group = [
                r for r in fill_rows
                if r["budget"] == float(budget)
                and r["slippage"] == float(slippage)
            ]

            key = f"budget_{budget}_slippage_{slippage}"

            grouped[key] = summarize_fills(group)

    summary = {
        "timestamp": utc_now(),

        "samples": len(observations),

        "counts": dict(Counter(
            r["result"] for r in observations
        )),

        "blocked_reasons": dict(Counter(
            r["reason"]
            for r in observations
            if "reason" in r
        )),

        "coverage_pct": percentage(
            len(good),
            len(observations),
        ),

        "unique_compared_contracts": len({
            r["ticker"] for r in good
        }),

        "hypothetical_fill_scenarios": len(fill_rows),

        "signed_errors": summarize_signed_errors(good),

        "overall_fills": summarize_fills(fill_rows),

        "baseline_one_dollar_one_cent": {
            "overall": summarize_fills(baseline),

            "before": summarize_fills([
                r for r in baseline
                if r["snapshot"] == "before"
            ]),

            "after": summarize_fills([
                r for r in baseline
                if r["snapshot"] == "after"
            ]),
        },

        "budget_slippage_breakdown": grouped,

        "orders_submitted": 0,
        "database_modified": False,
        "mode": "read_only_research",
    }

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    stamp = datetime.now(timezone.utc).strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    write_csv(
        OUTPUT / f"enhanced_comparison_{stamp}.csv",
        observations,
    )

    write_csv(
        OUTPUT / f"hypothetical_fills_{stamp}.csv",
        fill_rows,
    )

    summary_path = (
        OUTPUT / f"enhanced_summary_{stamp}.json"
    )

    summary_path.write_text(
        json.dumps(
            summary,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
