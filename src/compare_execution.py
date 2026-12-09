"""Read-only REST/stream comparison; no execution or database writes."""

import argparse, csv, json, time
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal
from src.stream_execution import read_book, levels, StreamUnavailable, ROOT
from src.kalshi_client import KalshiClient
from src.validate_stream import stats

OUTPUT = ROOT.parents[1] / "execution_comparison"


def rest_asks(response):
    b = response["orderbook_fp"]
    sides = {}
    for side in ("yes", "no"):
        raw = b[side + "_dollars"] or []
        sides[side] = levels(raw) if raw else []
    if not all(sides.values()):
        raise StreamUnavailable("REST_ONE_SIDED")
    if sides["yes"][0][0] + sides["no"][0][0] > 1:
        raise StreamUnavailable("REST_CROSSED")
    return {
        side + "_asks": [(1 - p, q) for p, q in sides[other]]
        for side, other in [("yes", "no"), ("no", "yes")]
    }


def compare(a, r, b):
    if a["ticker"] != b["ticker"] or b["sequence"] < a["sequence"]:
        raise StreamUnavailable("CONTRACT_OR_SEQUENCE_CHANGED")
    out = {}
    for side in ("yes", "no"):
        key = side + "_asks"
        ref = dict(r[key][:10])
        before = dict(a[key][:10])
        after = dict(b[key][:10])
        p = next(iter(ref))
        x = next(iter(before))
        y = next(iter(after))
        for label, book, price in [("before", before, x), ("after", after, y)]:
            prefix = side + "_" + label
            out[prefix + "_error_cents"] = float(abs(price - p) * 100)
            common = ref.keys() & book.keys()
            out[prefix + "_matched_levels"] = len(common)
            out[prefix + "_rest_levels"] = len(ref)
            out[prefix + "_quantity_mae"] = (
                float(sum(abs(ref[k] - book[k]) for k in common) / len(common))
                if common
                else None
            )
            out[prefix + "_best_price_quantity_error"] = (
                float(abs(ref[p] - book[p])) if p in book else None
            )
        out[side + "_nearest_error_cents"] = min(
            out[side + "_before_error_cents"], out[side + "_after_error_cents"]
        )
        out[side + "_rest_ask"] = float(p)
    return out


def self_test():
    r = rest_asks(
        {
            "orderbook_fp": {
                "yes_dollars": [[".23", "351.41"]],
                "no_dollars": [[".76", "501"]],
            }
        }
    )
    assert r["yes_asks"] == [(Decimal(".24"), Decimal("501"))]
    a = dict(r, ticker="TEST", sequence=1)
    b = dict(a, sequence=2)
    c = compare(a, r, b)
    assert c["yes_before_error_cents"] == 0 and c["no_after_quantity_mae"] == 0
    print("PASS complementary prices and exact depth")
    b["yes_asks"] = [(Decimal(".25"), Decimal("500"))]
    c = compare(a, r, b)
    assert (
        c["yes_after_error_cents"] == 1
        and c["yes_after_quantity_mae"] is None
        and c["yes_nearest_error_cents"] == 0
    )
    print("PASS moving prices and unmatched depth")
    for change in ({"ticker": "OTHER"}, {"sequence": 0}):
        try:
            compare(a, r, dict(b, **change))
        except StreamUnavailable:
            pass
        else:
            raise AssertionError(change)
    print("PASS rollover and sequence regression rejection")
    for raw in ([], [[".99", "1"]], [[".76", "-1"]], [[".76", "1"], [".76", "2"]]):
        try:
            rest_asks(
                {"orderbook_fp": {"yes_dollars": [[".23", "1"]], "no_dollars": raw}}
            )
        except StreamUnavailable:
            pass
        else:
            raise AssertionError(raw)
    print("PASS invalid REST liquidity rejection")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--test", action="store_true")
    p.add_argument("--samples", type=int, default=300)
    args = p.parse_args()
    if args.test:
        self_test()
        return
    if args.samples < 1:
        p.error("samples must be positive")
    client = KalshiClient()
    rows = []
    try:
        for i in range(args.samples):
            start = time.monotonic()
            row = {"sample": i + 1, "timestamp": datetime.now(timezone.utc).isoformat()}
            try:
                s = json.loads(
                    (ROOT / "stream_status.json").read_text(encoding="utf-8")
                )
                ticker = s["ticker"]
                end = s["contract_end"]
                row["ticker"] = ticker
                a = read_book(ticker, end)
                row["before_age_ms"] = a["book_age_seconds"] * 1000
                t = time.monotonic()
                response = client.get_orderbook(ticker)
                row["rest_latency_ms"] = (time.monotonic() - t) * 1000
                b = read_book(ticker, end)
                row["after_age_ms"] = b["book_age_seconds"] * 1000
                row.update(compare(a, rest_asks(response), b))
                row["result"] = "COMPARED"
            except StreamUnavailable as e:
                row.update(result="BLOCKED", reason=str(e))
            except Exception as e:
                row.update(result="ERROR", reason=f"{type(e).__name__}: {e}")
            rows.append(row)
            print(
                f"{i + 1}/{args.samples} {row['result']} {row.get('reason', '')}",
                flush=True,
            )
            time.sleep(max(0, 1 - (time.monotonic() - start)))
    finally:
        client.session.close()
    good = [r for r in rows if r["result"] == "COMPARED"]
    summary = dict(
        samples=len(rows),
        counts=dict(Counter(r["result"] for r in rows)),
        blocked_reasons=dict(Counter(r["reason"] for r in rows if "reason" in r)),
        coverage_pct=100 * len(good) / len(rows),
        metrics={},
        orders_submitted=0,
    )
    for key in sorted(
        {
            k
            for r in good
            for k in r
            if k.endswith(
                (
                    "_error_cents",
                    "_quantity_mae",
                    "_quantity_error",
                    "_age_ms",
                    "_latency_ms",
                    "_matched_levels",
                    "_rest_levels",
                )
            )
        }
    ):
        vals = [r[key] for r in good if r.get(key) is not None]
        summary["metrics"][key] = {"count": len(vals), "stats": stats(vals)}
        if key.endswith("_error_cents"):
            summary["metrics"][key]["within_one_cent_pct"] = (
                100 * sum(v <= 1 for v in vals) / len(vals) if vals else None
            )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    with (OUTPUT / f"comparison_{stamp}.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        w = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for r in rows for k in r))
        )
        w.writeheader()
        w.writerows(rows)
    (OUTPUT / f"summary_{stamp}.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
