"""Chronological experiments only. Never exports a production forecast."""

import json
import pandas as pd

FEATURES = [
    "RSI",
    "MACD",
    "momentum",
    "volatility",
    "volume",
    "spread",
    "UP",
    "DOWN",
    "strength",
]


def samples(db, a):
    rows = db.execute(
        """with obs as (
 select t,ticker,payload,result,known,row_number() over(partition by ticker order by t,journal.rowid) seq
 from journal join outcomes on ticker=json_extract(payload,'$.ticker')
 where a=? and json_extract(payload,'$.RSI') is not null and t<json_extract(payload,'$.end')-60 and t<known)
 select * from obs where seq=1 order by t""",
        (a,),
    )
    return pd.DataFrame(
        [
            {
                **json.loads(r["payload"]),
                "t": r["t"],
                "label": r["result"],
                "known": r["known"],
            }
            for r in rows
        ]
    )


def evaluate(frame, features, edge, k):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from xgboost import XGBClassifier

    if len(frame) < 150 or not features or not set(features) <= set(FEATURES):
        raise ValueError("Select features and collect at least 150 settled intervals.")
    reports = []
    for i in range(100, len(frame), 50):
        test = frame.iloc[i : i + 50]
        train = frame[frame.known < test.t.iloc[0]]
        if train.label.nunique() < 2:
            continue
        for name, model in [
            ("Logistic", make_pipeline(StandardScaler(), LogisticRegression())),
            (
                "XGBoost",
                XGBClassifier(n_estimators=40, max_depth=3, n_jobs=1, random_state=0),
            ),
        ]:
            model.fit(train[features], train.label)
            probs = model.predict_proba(test[features])[:, 1]
            for p, (_, r) in zip(probs, test.iterrows()):
                side = "UP" if p >= 0.5 else "DOWN"
                price = r[side] + k["slippage"]
                import math

                fee = math.ceil(100 * k["fee_rate"] * price * (1 - price)) / 100
                take = (
                    0 < price < 1
                    and r[side + "Depth"] >= 1
                    and max(p, 1 - p) - price - fee >= edge
                    and 0 <= r.spread <= k["max_spread"]
                )
                win = (p >= 0.5) == bool(r.label)
                reports.append(
                    dict(
                        model=name,
                        fold=i,
                        correct=int(win),
                        brier=(p - r.label) ** 2,
                        orders=int(take),
                        net=(float(win) - price - fee) if take else 0,
                    )
                )
    if not reports:
        raise ValueError("Insufficient known outcomes for two classes.")
    return (
        pd.DataFrame(reports)
        .groupby(["model", "fold"])
        .agg({"correct": "mean", "brier": "mean", "orders": "sum", "net": "sum"})
    )
