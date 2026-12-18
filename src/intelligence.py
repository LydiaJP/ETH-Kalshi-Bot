"""Read-only ETH research. No model fitting, selection changes or orders."""

from pathlib import Path
from collections import defaultdict
import json
import numpy as np
import pandas as pd

METHODS = [
    "Raw Market",
    "Calibrated Market",
    "ETH Only",
    "Kalshi Only",
    "Combined",
    "Market Correction",
]


def probabilities(record):
    values = {
        m: float(record["probability_" + m.lower().replace(" ", "_")]) for m in METHODS
    }
    if not all(0 <= v <= 1 for v in values.values()):
        raise ValueError("Invalid V4 probability")
    return values


def historical(path=Path("data/holdout_predictions_v4.csv")):
    data = pd.read_csv(path)
    f = (
        data[
            [
                "ticker",
                "target",
                "reference_price",
                "kalshi_yes_ask",
                "kalshi_no_ask",
                "kalshi_spread",
            ]
        ]
        .rename(
            columns={
                "reference_price": "spot",
                "kalshi_yes_ask": "UP",
                "kalshi_no_ask": "DOWN",
                "kalshi_spread": "spread",
            }
        )
        .copy()
    )
    for a, b in [
        ("timestamp", "t"),
        ("contract_start", "start"),
        ("contract_end", "end"),
        ("settlement_ts", "known"),
    ]:
        d = pd.to_datetime(data[a], utc=True, format="mixed")
        if d.isna().any():
            raise ValueError("Missing " + a)
        f[b] = d.astype("datetime64[ns, UTC]").astype("int64") / 1e9
    for m in METHODS:
        f[m] = data["probability_" + m.lower().replace(" ", "_")]
    f["eligible"] = True
    f["liquid"] = data.kalshi_log_volume > 0
    return f


def forward(db):
    rows = db.execute(
        """select t,payload,result,known from journal join outcomes on ticker=json_extract(payload,'$.ticker')
        where a='ETH' and json_type(payload,'$.methods')='object' order by t,journal.rowid"""
    )
    samples = []
    seen = set()
    for t, s, y, known in rows:
        x = json.loads(s)
        key = x["ticker"], x["observation"]
        if key in seen or t >= x["end"] or t >= known:
            continue
        seen.add(key)
        samples.append(
            dict(
                t=t,
                ticker=x["ticker"],
                target=y,
                known=known,
                start=x["start"],
                end=x["end"],
                spot=x["spot"],
                UP=x["UP"],
                DOWN=x["DOWN"],
                spread=x["spread"],
                eligible=x["complete"] and 0 <= t - x["quoted"] <= x["max_quote_age"],
                liquid=min(x["UPDepth"], x["DOWNDepth"]) >= 1,
                **x["methods"]
            )
        )
    return pd.DataFrame(samples)


def contextual(f):
    # Learn from earlier finalized contracts only. One observation per context per contract.
    g = f.groupby("ticker", sort=False)
    change = g.spot.pct_change(fill_method=None)
    trend = f.spot / g.spot.transform("first") - 1
    vol = change.groupby(f.ticker).transform(lambda r: r.expanding(2).std())
    keys = list(
        zip(
            np.select([trend > 0.001, trend < -0.001], ["up", "down"], "flat"),
            np.select([vol.isna(), vol > 0.001], ["unknown", "high"], "normal"),
            ((f.end - f.t) // 300).astype(int),
        )
    )
    probs = f[METHODS].to_numpy(float)
    losses = (probs - f.target.to_numpy()[:, None]) ** 2
    order = np.argsort(f.known.to_numpy(), kind="stable")
    seen = set()
    stats = defaultdict(lambda: np.zeros(7))
    j = 0
    predictions = []
    chosen = []
    valid = []
    for i, t in enumerate(f.t):
        while j < len(order) and f.known.iat[order[j]] < t:
            n = order[j]
            j += 1
            pair = f.ticker.iat[n], keys[n]
            if pair in seen:
                continue
            seen.add(pair)
            row = stats[keys[n]]
            row[:6] += losses[n]
            row[6] += 1
        row = stats[keys[i]]
        best = int(row[:6].argmin()) if row[6] >= 30 else 0
        predictions.append(probs[i, best])
        chosen.append(METHODS[best])
        valid.append(row[6] >= 30 and max(row[2], row[3]) < 0.25 * row[6])
    return predictions, chosen, np.array(valid)


def evaluate(frame, k, live=False):
    if frame.empty:
        return {}
    f = frame.sort_values(["t", "ticker"]).reset_index(drop=True)
    if (
        f.duplicated(["ticker", "t"]).any()
        or not f.ticker.str.startswith("KXETH15M-").all()
        or not f.target.isin([0, 1]).all()
        or not (
            (f.start < f.t)
            & (f.t < f.end)
            & (f.end <= f.known)
            & (f.end - f.start == 900)
        ).all()
        or (f.groupby("ticker")[["start", "end", "known", "target"]].nunique() > 1)
        .any()
        .any()
        or not ((f[METHODS] >= 0) & (f[METHODS] <= 1)).all().all()
        or not (np.isfinite(f.spot) & (f.spot > 0)).all()
    ):
        raise ValueError(
            "Inconsistent ETH targets, time windows, prices or probabilities"
        )
    f["Equal mean"] = f[METHODS].mean(axis=1)
    f["Adaptive"], chosen, qualified = contextual(f)
    same = (f["ETH Only"] >= 0.5) == (f["Kalshi Only"] >= 0.5)
    f["Two inputs"] = (f["ETH Only"] + f["Kalshi Only"]) / 2
    groups = {
        "Pair • agree": same,
        "Pair • disagree": ~same,
        "Pair • qualified agreement": same & qualified,
        "Pair • qualified disagreement": (~same) & qualified,
    }
    g = f.groupby("ticker", sort=False)
    nxt = g[["UP", "DOWN", "t", "eligible", "liquid", "spread"]].shift(-1)
    delay = nxt.t - f.t
    quotes = lambda d: (
        d.UP.between(0.001, 0.999)
        & d.DOWN.between(0.001, 0.999)
        & d.spread.between(0, k["max_spread"])
        & ((d.UP + d.DOWN - 1 - d.spread).abs() < 0.0001)
    )
    allowed = (
        quotes(f)
        & quotes(nxt)
        & f.eligible
        & nxt.eligible.eq(True)
        & f.liquid
        & nxt.liquid.eq(True)
        & (nxt.t < f.end - k["min_seconds"])
        & (delay.between(10, 100) if live else delay.eq(60))
    )
    cfg = k["assets"]["ETH"]
    results = []
    bins = []
    regimes = []
    change = f.spot / g.spot.transform("first") - 1
    volatility = (
        g.spot.pct_change(fill_method=None)
        .groupby(f.ticker)
        .transform(lambda v: v.expanding(2).std())
    )
    context = pd.Series(
        np.select(
            [volatility.isna(), volatility > 0.001, change > 0.001, change < -0.001],
            ["Warm-up", "High volatility", "Uptrend", "Downtrend"],
            "Sideways",
        ),
        index=f.index,
    )
    for name in METHODS + ["Equal mean", "Adaptive", "Two inputs"] + list(groups):
        mask = groups.get(name, pd.Series(True, index=f.index))
        p = f["Two inputs" if name in groups else name]
        up = p >= 0.5
        y = f.target
        q = p.where(up, 1 - p)

        def cost(d):
            price = d.UP.where(up, d.DOWN) + k["slippage"]
            fee = np.ceil(k["fee_rate"] * price * (1 - price) * 100 - 1e-10) / 100
            return price + fee, fee

        now, _ = cost(f)
        later, fees = cost(nxt)
        signal = (
            mask
            & allowed
            & (q >= cfg["probability"])
            & ((q - now) >= cfg["edge"])
            & ((q - later) >= cfg["edge"])
            & (later < 1)
        )
        idx = f[signal].drop_duplicates("ticker").sort_values("known").index
        net = ((up == y).astype(float) - later).loc[idx]
        curve = np.r_[0.0, net.cumsum().to_numpy()]
        loss = -net[net < 0].sum()
        a = p[mask].clip(1e-12, 1 - 1e-12)
        b = y[mask]
        cal = (
            pd.DataFrame(dict(prob=a, actual=b))
            .groupby((a * 10).astype(int))
            .agg({"prob": "mean", "actual": ["mean", "size"]})
        )
        cal.columns = ["Forecast", "Observed", "N"]
        for bucket, r in cal.iterrows():
            bins.append({"Method": name, "Decile": bucket, **r.to_dict()})
        if name in METHODS:
            for regime, subset in f.groupby(context):
                z = subset.index
                fills = net[net.index.isin(z)]
                regimes.append(
                    dict(
                        Method=name,
                        Regime=regime,
                        Rows=len(z),
                        Accuracy=float((up.loc[z] == y.loc[z]).mean()),
                        Brier=float(((p.loc[z] - y.loc[z]) ** 2).mean()),
                        Trades=len(fills),
                        Net=float(fills.sum()),
                    )
                )
        results.append(
            {
                "Method": name,
                "Rows": len(a),
                "Contracts": f.loc[mask, "ticker"].nunique(),
                "Accuracy": (up[mask] == b).mean(),
                "Precision UP": y[mask & up].mean(),
                "Brier": ((a - b) ** 2).mean(),
                "Log loss": -(b * np.log(a) + (1 - b) * np.log1p(-a)).mean(),
                "Calibration error": (
                    ((cal.Forecast - cal.Observed).abs() * cal.N).sum() / len(a)
                    if len(a)
                    else None
                ),
                "Trades": len(net),
                "EV / trade": (q - later).loc[idx].mean(),
                "Fees": fees.loc[idx].sum(),
                "Net USD": net.sum(),
                "Profit factor": net[net > 0].sum() / loss if loss else None,
                "Max drawdown": (np.maximum.accumulate(curve) - curve).max(),
            }
        )
    return dict(
        scores=json.loads(pd.DataFrame(results).to_json(orient="records")),
        bins=bins,
        regimes=regimes,
        choices=pd.Series(chosen).value_counts().to_dict(),
        rows=len(f),
        contracts=f.ticker.nunique(),
        eligible_pairs=int(allowed.sum()),
        first=float(f.t.min()),
        last=float(f.t.max()),
    )


if __name__ == "__main__":
    k = json.loads(Path("team.json").read_text(encoding="utf-8-sig"))
    if Path("data/team/team.db").exists():
        from src import wallet
        import sqlite3
        from contextlib import closing

        with closing(sqlite3.connect("file:data/team/team.db?mode=ro", uri=True)) as db:
            db.row_factory = sqlite3.Row
            if db.execute(
                "select 1 from sqlite_master where name='accounts'"
            ).fetchone():
                k = wallet.config(db, k)
    report = evaluate(historical(), k)
    if not report:
        raise SystemExit("No holdout observations")
    report["settings"] = k
    path = Path("data/team/eth_research.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, allow_nan=False), encoding="utf-8")
    tmp.replace(path)
    print(pd.DataFrame(report["scores"]).to_string(index=False))
    print(path)
