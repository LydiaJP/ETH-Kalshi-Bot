"""Read-only, contract-level comparisons. No order submission or model changes."""

from collections import defaultdict, deque
import heapq, sqlite3
import json, math, time
from contextlib import closing
from src import team, wallet
from src.forward_report import open_ledger
from src.intelligence import METHODS


def profiles(cfg, book):
    # Adaptive rule uses only information visible on the signal tick.
    cautious = book["spread"] > 0.02 or book.get("regime") == "High volatility"
    return {
        "Current": (cfg["probability"], cfg["edge"]),
        "Conservative": (0.75, 0.03),
        "Balanced": (0.70, 0.02),
        "Higher activity": (0.65, 0.015),
        "Adaptive": (0.80, 0.05) if cautious else (0.70, 0.025),
    }


def price(x, side, k):
    p = math.ceil(100 * (x[side] + k["slippage"]) - 1e-8)
    if not 0 < p < 100:
        return 101, 0
    fee = wallet.fee(1, p, k)
    return p + fee, fee


def observations(db, account, k, now):
    rows = db.execute(
        """select j.t,j.a,j.payload,o.result,o.known from journal j
         left join outcomes o on o.ticker=json_extract(j.payload,'$.ticker')
         where j.t between ? and ? order by j.t,j.rowid""",
        (account["created"], now),
    )
    for t, a, s, y, known in rows:
        x = json.loads(s)
        if x.get("account") != account["id"] or a not in ("ETH", "BTC"):
            continue
        valid = (
            x.get("complete") is True
            and x.get("ticker", "").startswith("KX" + a + "15M-")
            and x.get("start", now + 1) < t < x.get("end", 0)
            and x["end"] - x["start"] == 900
            and 0 <= t - x.get("quoted", 0) <= k["max_age"]
            and 0 <= t - x.get("predicted", 0) <= k["prediction_age"]
        )
        if a == "ETH":
            probs = x.get("methods", {})
            valid = (
                valid
                and x.get("source") == "live_v4"
                and x.get("observation") == ((t - 10) // 60) * 60
                and 0 <= t - x.get("received", 0) <= k["prediction_age"]
                and set(probs) == set(METHODS)
            )
        else:
            probs = {x.get("model"): x.get("prob")}
            valid = (
                valid
                and x.get("source") == "btc_minute"
                and x.get("observation") == t // 60 * 60
                and bool(x.get("model"))
            )
        yield t, a, x, y, known, (
            probs
            if valid
            and all(isinstance(v, (int, float)) and 0 <= v <= 1 for v in probs.values())
            else {}
        )


def screen(x, k):
    return (
        x.get("risk") != "Emergency stop"
        and x.get("regime") != "Unusual"
        and "Settlement" not in x.get("warnings", [])
        and x.get("news", {}).get("category") != "Security"
        and 0 <= x.get("spread", -1) <= k["max_spread"]
        and all(
            0 < x.get(side, 0) < 1 and x.get(side + "Depth", 0) >= 1
            for side in ("UP", "DOWN")
        )
        and abs(x["UP"] + x["DOWN"] - 1 - x["spread"]) < 0.0001
    )


def replay(tape, k):
    """One pending signal at a time per model/profile. Cancel on failed recheck."""
    scores = defaultdict(list)
    trades = defaultdict(list)
    seen = set()
    fills = set()
    pending = {}
    outcomes = []
    history = defaultdict(lambda: deque(maxlen=100))
    leaders = {}
    for t, a, x, y, known, probs in tape:
        if not probs or y not in (0, 1) or not t < x["end"] <= known:
            continue
        tick = x["ticker"]
        if a == "ETH":
            if tick not in leaders:
                # Select using only prior contracts whose labels were known at open.
                while outcomes and outcomes[0][0] < x["start"]:
                    _, method, loss = heapq.heappop(outcomes)
                    history[method].append(loss)
                leaders[tick] = (
                    min(METHODS, key=lambda m: sum(history[m]))
                    if len(history[METHODS[0]]) >= 30
                    else None
                )
            chosen = leaders[tick]
            if chosen:
                probs = {
                    **probs,
                    "Prior Brier leader": probs[chosen],
                    "Paired Raw Market": probs["Raw Market"],
                }
        for name, p in probs.items():
            key = (a, name, tick)
            if key not in seen:
                seen.add(key)
                scores[a, name].append((p, y))
                if a == "ETH" and name in METHODS:
                    heapq.heappush(outcomes, (known, name, (p - y) ** 2))
            for label, (confidence, edge) in profiles(k["assets"][a], x).items():
                arm = (a, name, label)
                ident = (*arm, tick)
                if ident in fills:
                    continue
                if not screen(x, k) or t >= x["end"] - k["min_seconds"]:
                    pending.pop(ident, None)
                    continue
                if ident in pending:
                    sent, side, q, cut = pending[ident]
                    if t - sent < 10:
                        continue
                    del pending[ident]
                    cost, fee = price(x, side, k)
                    new_q = p if side == "UP" else 1 - p
                    if (
                        t - sent <= 100
                        and min(q, new_q) - cost / 100 >= max(edge, cut)
                        and new_q >= confidence
                        and cost < 100
                        and (
                            x.get("direction") in (None, "FLAT", side)
                            or x.get("strength", 0) <= 0.85
                        )
                    ):
                        fills.add(ident)
                        trades[arm].append(
                            (known, 100 * int((side == "UP") == bool(y)) - cost, fee)
                        )
                        continue
                side = "UP" if p >= 0.5 else "DOWN"
                q = max(p, 1 - p)
                if (
                    x.get("direction") not in (None, "FLAT", side)
                    and x.get("strength", 0) > 0.85
                ):
                    continue
                cost, _ = price(x, side, k)
                if q >= confidence and q - cost / 100 >= edge and cost < 100:
                    pending[ident] = (t, side, q, edge)
    rows = []
    for (a, name), sample in scores.items():
        for label in profiles(k["assets"][a], {"spread": 0}):
            events = sorted(trades[a, name, label])
            peak = net = dd = 0
            for _, gain, _ in events:
                net += gain
                peak = max(peak, net)
                dd = max(dd, peak - net)
            n = len(sample)
            rows.append(
                dict(
                    asset=a,
                    model=name,
                    profile=label,
                    last_choice=(
                        next(reversed(leaders.values()))
                        if name == "Prior Brier leader"
                        else None
                    ),
                    contracts=n,
                    accuracy=sum((p >= 0.5) == y for p, y in sample) / n,
                    brier=sum((p - y) ** 2 for p, y in sample) / n,
                    confidence_gap=sum(
                        max(p, 1 - p) - int((p >= 0.5) == y) for p, y in sample
                    )
                    / n,
                    fills=len(events),
                    net_usd=net / 100,
                    fees_usd=sum(e[2] for e in events) / 100,
                    drawdown_usd=dd / 100,
                    win_rate=(
                        sum(e[1] > 0 for e in events) / len(events) if events else None
                    ),
                )
            )
    return rows


def study(db, now):
    acct = wallet.account(db)
    k = wallet.config(db, team.read("team.json"))
    minutes = defaultdict(set)
    tape = []
    for t, a, x, y, known, probs in observations(db, acct, k, now):
        if a == "ETH" and x.get("ticker"):
            key = x["ticker"], t // 60
            for period in (
                ("all", "since_retry_update")
                if x.get("retry_version") == 1
                else ("all",)
            ):
                minutes[period].add(key)
                if probs:
                    minutes[period + "_usable"].add(key)
                if "flat 1m candle" in x.get("error", ""):
                    minutes[period + "_flat"].add(key)
        if probs and known is not None and known <= now:
            tape.append((t, a, x, y, known, probs))
    coverage = {}
    for period in ("all", "since_retry_update"):
        observed = minutes[period]
        usable = minutes[period + "_usable"]
        coverage[period] = dict(
            observed=len(observed),
            usable=len(usable),
            flat_unresolved=len(minutes[period + "_flat"] - usable),
            availability=len(usable) / len(observed) if observed else None,
        )
    closed = db.execute(
        "select count(*) from trades where closed is not null"
    ).fetchone()[0]
    return dict(
        closed_paper_trades=closed,
        remaining_to_100=max(0, 100 - closed),
        eth_minutes=coverage,
        shadow_results=replay(tape, k),
    )


if __name__ == "__main__":
    with closing(open_ledger(team.ROOT / "team.db")) as db:
        db.row_factory = sqlite3.Row
        db.execute("begin")
        print(json.dumps(study(db, time.time()), indent=2))
