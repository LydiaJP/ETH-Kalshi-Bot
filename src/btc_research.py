"""Independent BTC-only experiment. No deployment path."""

import time, json
from pathlib import Path
import requests
import pandas as pd
import numpy as np
from src.kalshi_client import KalshiClient

FEATURES = ["r1", "r5", "r15", "r30", "vol15", "vol60", "volume_ratio", "range5"]


def download():
    client = KalshiClient()
    try:
        markets = client.get(
            "/markets", dict(series_ticker="KXBTC15M", status="settled", limit=500)
        )["markets"]
    finally:
        client.session.close()
    rows = []
    for x in markets:
        if not (
            x["ticker"].startswith("KXBTC15M-")
            and x["result"] in ("yes", "no")
            and x.get("strike_type") == "greater_or_equal"
            and x.get("settlement_ts")
        ):
            continue
        start, end, known = [
            pd.Timestamp(x[c]).timestamp()
            for c in ("open_time", "close_time", "settlement_ts")
        ]
        if end - start == 900 and start % 900 == 0 and end <= known <= time.time():
            rows.append(
                dict(
                    ticker=x["ticker"],
                    decision=int(start) + 300,
                    known=known,
                    target=int(x["result"] == "yes"),
                )
            )
    if not rows:
        raise ValueError("No finalized BTC labels")
    m = pd.DataFrame(rows).sort_values("decision").drop_duplicates("ticker")
    candles = []
    end = int(m.decision.max())
    with requests.Session() as session:
        for t in range(int(m.decision.min()) - 3660, end, 288 * 60):
            r = session.get(
                "https://api.exchange.coinbase.com/products/BTC-USD/candles",
                params=dict(start=t, end=min(t + 288 * 60, end), granularity=60),
                timeout=15,
            )
            r.raise_for_status()
            candles.extend(r.json())
            time.sleep(0.25)
    return m, pd.DataFrame(
        candles, columns=["t", "low", "high", "open", "close", "volume"]
    )


def dataset(markets, raw):
    if (
        markets.decision.duplicated().any()
        or not markets.ticker.str.startswith("KXBTC15M-").all()
    ):
        raise ValueError("Ambiguous BTC labels")
    f = raw.drop_duplicates("t").set_index("t").sort_index()
    f = f.reindex(range(int(f.index.min()), int(f.index.max()) + 1, 60))
    c = f.close
    valid = (
        np.isfinite(f).all(axis=1)
        & (f.low > 0)
        & (f.high >= f[["open", "close"]].max(axis=1))
        & (f.low <= f[["open", "close"]].min(axis=1))
        & (f.volume >= 0)
    )
    r = c.pct_change(fill_method=None)
    x = pd.DataFrame({f"r{i}": c / c.shift(i) - 1 for i in [1, 5, 15, 30]})
    x["vol15"] = r.rolling(15).std()
    x["vol60"] = r.rolling(60).std()
    x["volume_ratio"] = f.volume.rolling(5).mean() / f.volume.rolling(60).mean()
    x["range5"] = (f.high.rolling(5).max() - f.low.rolling(5).min()) / c
    x = x[valid.rolling(61).sum() == 61].replace([np.inf, -np.inf], np.nan).dropna()
    x.index = x.index + 60
    return (
        markets.merge(x, left_on="decision", right_index=True, validate="one_to_one")
        .sort_values("decision")
        .reset_index(drop=True)
    )


def train(frame, out):
    from sklearn.metrics import log_loss, brier_score_loss, accuracy_score
    from xgboost import XGBClassifier

    if len(frame) < 200:
        raise ValueError("Need 200 complete BTC intervals")
    test = frame.iloc[int(len(frame) * 0.8) :].copy()
    train = frame[
        (frame.known < test.decision.min()) & (frame.decision < test.decision.min())
    ]
    if train.target.nunique() != 2:
        raise ValueError("Need both directions")
    model = XGBClassifier(
        max_depth=2, n_estimators=40, learning_rate=0.05, random_state=7, n_jobs=1
    )
    from sklearn.base import clone

    folds = []
    for part in np.array_split(np.arange(len(train) // 2, len(train)), 3):
        check = train.iloc[part]
        past = train[train.known < check.decision.min()]
        if past.target.nunique() != 2:
            continue
        trial = clone(model).fit(past[FEATURES], past.target)
        p = trial.predict_proba(check[FEATURES])[:, 1]
        folds.append(
            dict(
                train=len(past),
                tested=len(check),
                accuracy=float(accuracy_score(check.target, p >= 0.5)),
                momentum=float(((check.r5 > 0) == check.target).mean()),
                brier=float(brier_score_loss(check.target, p)),
            )
        )
    model.fit(train[FEATURES], train.target)
    out.mkdir(parents=True, exist_ok=False)
    model.save_model(out / "candidate.json")
    frame.to_csv(out / "features.csv", index=False)
    scores = {}
    for name, p in [
        ("candidate", model.predict_proba(test[FEATURES])[:, 1]),
        ("constant", np.full(len(test), train.target.mean())),
    ]:
        test[name] = p
        scores[name] = dict(
            accuracy=float(accuracy_score(test.target, p >= 0.5)),
            brier=float(brier_score_loss(test.target, p)),
            log_loss=float(log_loss(test.target, p, labels=[0, 1])),
        )
    test.to_csv(out / "holdout.csv", index=False)
    report = dict(
        train=len(train),
        holdout=len(test),
        first=int(frame.decision.min()),
        last=int(frame.decision.max()),
        scores=scores,
        development_folds=folds,
        momentum_accuracy=float(((test.r5 > 0) == test.target).mean()),
        deployed=False,
    )
    (out / "report.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    markets, raw = download()
    out = Path("data/team/BTC/research") / str(time.time_ns())
    print(train(dataset(markets, raw), out))
    markets.to_csv(out / "markets.csv", index=False)
    raw.to_csv(out / "candles.csv", index=False)
    print(out)
