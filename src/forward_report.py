"""Read-only paper evidence. Count contracts separately from repeated polls."""

import json, math, sqlite3, time
from contextlib import closing
from collections import Counter, defaultdict
from src import wallet, team


def report(db, now):
    k = wallet.config(db, team.read("team.json"))
    state = wallet.state(db, k, now)
    traded = {r["ticker"] for r in state["rows"]}
    forecasts = defaultdict(dict)
    reasons = Counter()
    blocked = set()
    minutes = set()
    usable = set()
    skipped = {}
    last_entry = max((r["t"] for r in state["rows"]), default=state["created"] - 1)
    progress = {a: {} for a in k["assets"]}
    best = {}
    latest = {}
    for t, a, payload, y, known in db.execute(
        """select j.t,j.a,j.payload,o.result,o.known from journal j
        left join outcomes o on o.ticker=json_extract(j.payload,'$.ticker')
        where j.t>=? and j.t<=? order by j.t,j.rowid""",
        (state["created"], now),
    ):
        x = json.loads(payload)
        if x.get("account") != state["id"]:
            continue
        tick = x.get("ticker")
        recent = t > last_entry and a in progress and tick not in traded
        if recent:
            latest[a] = dict(
                age_seconds=int(now - t), reason=x.get("risk"), model=x.get("model")
            )
            if tick:
                progress[a].setdefault(tick, (0, "No fresh forecast"))
        key = (tick, t // 60)
        flat = "flat 1m candle" in x.get(
            "error", ""
        ) or "tf_1m_structure_volume_pressure" in x.get("error", "")
        if a == "ETH" and tick:
            minutes.add(key)
            if flat:
                blocked.add(key)
        if x.get("decision") == "NO TRADE":
            reason = x.get("risk", "Unknown")
            reasons[
                a
                + " · "
                + (
                    "Flat / incomplete pressure"
                    if flat and reason == x.get("error")
                    else reason.split(":")[0][:80]
                )
            ] += 1
        if not tick or not x.get("start", now + 1) <= t < x.get("end", 0):
            continue
        if not 0 <= t - x.get("quoted", 0) <= x.get("max_quote_age", 20):
            continue
        valid = (
            x.get("complete", True)
            and 0 < x.get("prob", 0) < 1
            and 0 <= t - x.get("predicted", 0) <= x.get("forecast_age", 90)
        )
        if x.get("source") == "live_v4":
            valid &= x["observation"] == (t - 10) // 60 * 60 and 0 <= t - x[
                "received"
            ] <= x.get("forecast_age", 90)
        if x.get("source") == "btc_minute":
            valid &= x["observation"] == t // 60 * 60
        if recent and valid:
            stage = (1, "Forecast without a scored side")
            if x.get("shadow"):
                stage = (2, "Shadow only")
            elif x.get("side") in ("UP", "DOWN") and "edge" in x:
                q = x["prob"] if x["side"] == "UP" else 1 - x["prob"]
                stage = (3, "Below current confidence")
                if q >= k["assets"][a]["probability"]:
                    best[a] = max(best.get(a, float("-inf")), x["edge"])
                    stage = (4, "Below current net edge")
                    if x["edge"] >= k["assets"][a]["edge"]:
                        stage = (5, "Cleared current thresholds, no Chief approval")
            if x.get("chief") is True:
                stage = (6, "Chief approved, no fill")
            if x.get("risk") == "Emergency stop":
                stage = (1, "Emergency stop")
            if stage[0] >= progress[a][tick][0]:
                progress[a][tick] = stage
        if a == "ETH" and valid:
            usable.add(key)
        if y is None or not t < known <= now or known < x["end"]:
            continue
        if all(0 < x.get(side, 0) < 1 for side in ("UP", "DOWN")) and 0 <= x.get(
            "spread", -1
        ) <= x.get("max_spread", 0.04):
            mid = (1 + x["UP"] - x["DOWN"]) / 2
            if flat and a == "ETH":
                forecasts["ETH pressure gaps · midpoint only"].setdefault(
                    tick, (mid, y)
                )
            if valid:
                name = a + " · " + x["model"] + (" (shadow)" if x.get("shadow") else "")
                forecasts[name].setdefault(tick, (x["prob"], y))
                forecasts[name + " · paired midpoint"].setdefault(tick, (mid, y))
        if (
            valid
            and x.get("chief") is True
            and tick not in traded
            and tick not in skipped
            and x.get("risk")
            not in (
                "Emergency stop",
                "Stale or closing",
                "Market conditions",
                "Disabled",
            )
            and x.get("side") in ("UP", "DOWN")
            and t < x["end"] - x.get("min_seconds", 60)
            and "fee_rate" in x
            and x.get("spread", 1) <= x["max_spread"]
            and x.get(x["side"] + "Depth", 0) >= 1
        ):
            price = math.ceil(100 * (x[x["side"]] + x["slippage"]) - 1e-8)
            if 0 < price < 100:
                cost = price + wallet.fee(1, price, x)
                skipped[tick] = 100 * int((x["side"] == "UP") == bool(y)) - cost
    scores = []
    for name, samples in forecasts.items():
        n = len(samples)
        scores.append(
            dict(
                model=name,
                contracts=n,
                accuracy=sum((p >= 0.5) == y for p, y in samples.values()) / n,
                brier=sum((p - y) ** 2 for p, y in samples.values()) / n,
            )
        )
    closed = [r for r in state["rows"] if r["closed"]]
    losses = -sum(min(0, r["realized"]) for r in closed)
    return dict(
        realized_usd=state["realized"] / 100,
        fees_usd=state["fees"] / 100,
        closed=len(closed),
        win_rate=(
            sum(r["realized"] > 0 for r in closed) / len(closed) if closed else None
        ),
        profit_factor=(
            sum(max(0, r["realized"]) for r in closed) / losses if losses else None
        ),
        max_drawdown=state["worst"],
        eth_observed_minutes=len(minutes),
        eth_usable_minutes=len(usable),
        eth_pressure_only_blocked_minutes=len(blocked - usable),
        skipped_proposals=len(skipped),
        hypothetical_one_unit_usd=sum(skipped.values()) / 100,
        models=scores,
        since_last_entry={
            a: dict(
                latest=latest.get(a),
                distinct_untraded_contracts=len(stages),
                furthest_stage=dict(Counter(label for _, label in stages.values())),
                current_probability=k["assets"][a]["probability"],
                required_edge_cents=round(100 * k["assets"][a]["edge"], 2),
                best_recorded_edge_at_current_confidence_cents=(
                    round(100 * best[a], 2) if a in best else None
                ),
            )
            for a, stages in progress.items()
        },
        top_no_trade_polls=dict(reasons.most_common(10)),
    )


def open_ledger(path):
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=10)


def main():
    path = (team.ROOT / "team.db").resolve()
    if not path.is_file():
        raise SystemExit(f"Missing paper ledger at {path}. Check your project folder.")
    try:
        with closing(open_ledger(path)) as db:
            db.row_factory = sqlite3.Row
            db.execute("begin")
            print(json.dumps(report(db, time.time()), indent=2))
    except sqlite3.Error as exc:
        raise SystemExit(f"Cannot read paper ledger at {path} ({exc})") from exc


if __name__ == "__main__":
    main()
