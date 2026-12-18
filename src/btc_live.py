"""Independent BTC minute model. Public data only, paper promotion is explicit."""

import argparse
import os
import hashlib
import json
import time
from pathlib import Path
from functools import lru_cache
import numpy as np
import pandas as pd
from src import btc_research as research

ROOT = Path("data/team/BTC/minute")
FEATURES = research.FEATURES + ["minute", "from_open"]


def rows(markets, raw, minutes=range(1, 15)):
    # The existing downloader labels decision = market open + 300 seconds.
    labels = pd.concat(
        [
            markets.assign(minute=i, decision=markets.decision - 300 + i * 60)
            for i in minutes
        ],
        ignore_index=True,
    )
    out = research.dataset(labels, raw)
    close = raw.drop_duplicates("t").set_index("t").close
    out["from_open"] = (
        close.reindex(out.decision - 60).to_numpy()
        / close.reindex(out.decision - out.minute * 60 - 60).to_numpy()
        - 1
    )
    return out.dropna(subset=FEATURES)


def scores(y, p):
    from sklearn.metrics import log_loss

    return dict(
        accuracy=float(((p >= 0.5) == y).mean()),
        brier=float(np.mean((p - y) ** 2)),
        log_loss=float(log_loss(y, p, labels=[0, 1])),
    )


def fit(markets, raw, out):
    from xgboost import XGBClassifier

    if (
        markets.ticker.duplicated().any()
        or not (
            (markets.decision % 900 == 300)
            & (markets.known >= markets.decision + 600)
            & (markets.known <= time.time())
            & markets.target.isin([0, 1])
        ).all()
    ):
        raise ValueError("Invalid settled BTC labels")
    f = rows(markets, raw)
    f = f[f.groupby("ticker").minute.transform("size") == 14]
    starts = f.decision - f.minute * 60
    times = sorted(starts.unique())
    if len(times) < 250:
        raise ValueError("Need 250 complete BTC contracts")
    cut = times[int(0.8 * len(times))]
    dev = f[(starts < cut) & (f.known < cut)]
    test = f[starts >= cut].copy()

    def model(d):
        if d.target.nunique() != 2:
            raise ValueError("Need both directions")
        return XGBClassifier(
            n_estimators=55, max_depth=3, learning_rate=0.06, random_state=7, n_jobs=1
        ).fit(d[FEATURES], d.target)

    folds = []
    for part in np.array_split(dev.ticker.unique()[dev.ticker.nunique() // 2 :], 3):
        check = dev[dev.ticker.isin(part)]
        past = dev[dev.known < check.decision.min()]
        folds.append(
            scores(
                check.target,
                model(past).predict_proba(check[FEATURES])[:, 1].astype(float),
            )
        )
    trained = model(dev)
    out.mkdir(parents=True, exist_ok=False)
    path = out / "btc.json"
    trained.save_model(path)
    loaded = XGBClassifier(n_jobs=1)
    loaded.load_model(path)
    p = trained.predict_proba(test[FEATURES])[:, 1].astype(float)
    if not np.allclose(
        p, loaded.predict_proba(test[FEATURES])[:, 1], rtol=0, atol=1e-7
    ):
        raise ValueError("BTC reload mismatch")
    test["prob"] = p
    metrics = scores(test.target, p)
    baseline = scores(test.target, np.full(len(test), dev.target.mean()))
    high = test[np.maximum(p, 1 - p) >= 0.75].drop_duplicates("ticker")
    accuracy = float(((high.prob >= 0.5) == high.target).mean()) if len(high) else None
    conf = float(np.maximum(high.prob, 1 - high.prob).mean()) if len(high) else None
    report = dict(
        asset="BTC",
        features=FEATURES,
        train=dev.ticker.nunique(),
        test=test.ticker.nunique(),
        last_known=float(f.known.max()),
        folds=folds,
        metrics=metrics,
        constant=baseline,
        high_count=len(high),
        high_accuracy=accuracy,
        high_confidence=conf,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        parity=True,
    )
    report["eligible"] = bool(
        report["test"] >= 100
        and len(high) >= 50
        and accuracy >= 0.75
        and abs(accuracy - conf) <= 0.10
        and all(a["brier"] < 0.25 for a in folds)
        and all(metrics[key] < baseline[key] for key in ("brier", "log_loss"))
    )
    test.to_csv(out / "holdout.csv", index=False)
    f.to_csv(out / "features.csv", index=False)
    (out / "report.json").write_text(json.dumps(report, indent=2))
    return report


def activate(run, paper=False, expected_sha=None):
    if (
        paper
        and os.environ.get("KALSHI_LIVE_TRADING_ENABLED", "false").strip().lower()
        != "false"
    ):
        raise ValueError("Live trading must be disabled")
    if expected_sha is not None:
        current = json.loads((ROOT / "current.json").read_text())
        if not paper or current.get("run") != run:
            raise ValueError("Expected current BTC run does not match")
    if not run.isdigit():
        raise ValueError("Expected numeric BTC run ID")
    _, r = load(ROOT / run)
    if expected_sha is not None and r["sha256"] != expected_sha:
        raise ValueError("Expected BTC checksum does not match")
    if paper and r["eligible"] is not True:
        raise ValueError("BTC validation gate failed. Shadow only.")
    tmp = ROOT / f"{time.time_ns()}.tmp"
    tmp.write_text(json.dumps(dict(run=run, paper=paper)))
    tmp.replace(ROOT / "current.json")


@lru_cache(maxsize=2)
def load(folder):
    from xgboost import XGBClassifier

    r = json.loads((folder / "report.json").read_text())
    path = folder / "btc.json"
    if (
        r["asset"] != "BTC"
        or r["features"] != FEATURES
        or r["parity"] is not True
        or hashlib.sha256(path.read_bytes()).hexdigest() != r["sha256"]
    ):
        raise ValueError("BTC bundle mismatch")
    m = XGBClassifier(n_jobs=1)
    m.load_model(path)
    if m.get_booster().feature_names != FEATURES:
        raise ValueError("BTC feature order mismatch")
    return m, r


def predict(db, x, now):
    cfg = json.loads((ROOT / "current.json").read_text())
    run = cfg["run"]
    if not run.isdigit():
        raise ValueError("Invalid BTC run")
    start = x["start"]
    decision = now // 60 * 60
    minute = (decision - start) // 60
    if (
        not x["ticker"].startswith("KXBTC15M-")
        or x["end"] != start + 900
        or start % 900
        or not 1 <= minute <= 14
        or x["bar"] != decision - 60
        or not start <= x["quoted"] <= now
    ):
        raise ValueError("BTC waiting for aligned completed minute")
    m, r = load(ROOT / run)
    if not r["last_known"] < start:
        raise ValueError("BTC research overlap")
    raw = pd.read_sql_query(
        "select t,l low,h high,o open,c close,v volume from candles where a='BTC' and t>=? and t<? order by t",
        db,
        params=(decision - 3660, decision),
    )
    if len(raw) != 61:
        raise ValueError("BTC needs 61 consecutive closed candles")
    frame = rows(
        pd.DataFrame([dict(ticker=x["ticker"], decision=start + 300)]), raw, [minute]
    )
    if len(frame) != 1:
        raise ValueError("Incomplete BTC features")
    p = float(m.predict_proba(frame[FEATURES])[0, 1])
    if not 0 < p < 1:
        raise ValueError("Invalid BTC probability")
    x.update(
        model="BTC minute " + run,
        source="btc_minute",
        run=run,
        observation=decision,
        prob=p,
        predicted=now,
        complete=True,
        shadow=not (cfg["paper"] is True and r["eligible"] is True),
    )
    if x["shadow"]:
        raise ValueError("BTC research forecast only • paper promotion required")
    return dict(
        probability_selected=p,
        selected_model=x["model"],
        timestamp=pd.Timestamp(now, unit="s", tz="UTC").isoformat(),
        missing_features=0,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--paper", metavar="RUN")
    modes.add_argument("--shadow", metavar="RUN")
    parser.add_argument("--expect-sha")
    args = parser.parse_args()
    if args.expect_sha is not None and not args.paper:
        parser.error("--expect-sha requires --paper")
    if args.paper or args.shadow:
        activate(args.paper or args.shadow, bool(args.paper), args.expect_sha)
        print("BTC paper" if args.paper else "BTC shadow", args.paper or args.shadow)
    else:
        markets, raw = research.download()
        run = str(time.time_ns())
        folder = ROOT / run
        print(json.dumps(fit(markets, raw, folder), indent=2))
        markets.to_csv(folder / "markets.csv", index=False)
        raw.to_csv(folder / "candles.csv", index=False)
        activate(run)
        print("BTC shadow run", run)
