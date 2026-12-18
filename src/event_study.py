"""Descriptive event returns. Compare only windows complete before first receipt."""

import numpy as np


def windows(db, asset, event, cutoff):
    base = event["published"] // 60 * 60
    prices = dict(
        db.execute(
            "select t,c from candles where a=? and t between ? and ? and t+60<=?",
            (asset, base - 16 * 60, base + 60 * 60, cutoff),
        )
    )
    before = prices.get(base - 60)
    if not before:
        return {}
    result = {}

    def vol(t):
        series = [prices.get(t - 60 * i) for i in range(16)]
        if None in series:
            return None
        return float(np.std(np.diff(np.log(series))) * 10000)

    for n in (1, 5, 15, 60):
        # First candle close at or after publication + n minutes.
        end = base + 60 * (n - 1 + int(event["published"] % 60 != 0))
        if end not in prices:
            continue
        pre, post = vol(base - 60), vol(end)
        result[n] = {
            "Before": before,
            "After": prices[end],
            "Move %": 100 * (prices[end] / before - 1),
            "Δ 15m vol (bp)": (
                post - pre if pre is not None and post is not None else None
            ),
        }
    return result


def study(db, event, now):
    rows = []
    for asset in ("BTC", "ETH"):
        current = windows(db, asset, event, now)
        peers = db.execute(
            """select * from news where category=? and sentiment=? and assets like ? and seen<? and published<? order by published desc limit 50""",
            (
                event["category"],
                event["sentiment"],
                "%" + asset + "%",
                event["seen"],
                event["published"],
            ),
        ).fetchall()
        history = [windows(db, asset, p, event["seen"]) for p in peers]
        for n in (1, 5, 15, 60):
            values = [h[n]["Move %"] for h in history if n in h]
            rows.append(
                dict(
                    Asset=asset,
                    Minutes=n,
                    **current.get(n, {}),
                    **{
                        "Prior events": len(values),
                        "Prior median %": float(np.median(values)) if values else None,
                    }
                )
            )
    return rows
