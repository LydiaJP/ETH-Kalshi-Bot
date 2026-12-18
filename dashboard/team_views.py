"""Presentation of read-only team research."""

import json
from pathlib import Path
import pandas as pd
import streamlit as st
from src.intelligence import METHODS, forward, evaluate
from src.event_study import study
from dashboard.paper import date


def eastern(t):
    return date(t)


def fresh(x, k, now):
    return bool(
        x.get("source") == "live_v4"
        and x.get("methods")
        and x["observation"] == (now - 10) // 60 * 60
        and now < x["end"]
        and 0 <= now - x["predicted"] <= k["prediction_age"]
        and 0 <= now - x["received"] <= k["prediction_age"]
        and 0 <= now - x["quoted"] <= k["max_age"]
    )


def report(data):
    if not data:
        st.info("Waiting for observations and confirmed settlements.")
        return
    st.caption(
        f"{data['contracts']:,} contracts  ·  {data['rows']:,} forecasts  ·  {data['eligible_pairs']:,} eligible quote pairs  ·  {eastern(data['first'])} – {eastern(data['last'])}"
    )
    f = pd.DataFrame(data["scores"]).set_index("Method")
    st.dataframe(
        f[
            [
                "Accuracy",
                "Precision UP",
                "Brier",
                "Log loss",
                "Calibration error",
                "Contracts",
                "Rows",
            ]
        ].round(4)
    )
    st.dataframe(
        f[
            ["Trades", "EV / trade", "Fees", "Net USD", "Profit factor", "Max drawdown"]
        ].round(4)
    )
    with st.expander("Calibration by UP probability decile"):
        st.dataframe(pd.DataFrame(data["bins"]).round(4), hide_index=True)
    if data.get("regimes"):
        with st.expander("Method results by observed regime"):
            st.caption(
                "Within-contract return and expanding volatility through the decision minute. Warm-up rows lack volatility history."
            )
            st.dataframe(pd.DataFrame(data["regimes"]).round(4), hide_index=True)
    with st.expander("Adaptive choices by observation"):
        st.bar_chart(pd.Series(data["choices"]), color="#efa6c0")


def models(db, latest, k, now, read):
    x = latest.get("ETH", {})
    training = read("models/training_report_v4.json")
    selected = x.get("model") or training.get("selected_model", "Awaiting V4")
    st.subheader("Model Intelligence  ·  ETH")
    st.caption(
        "V4 selects the lowest mean walk-forward log loss before the holdout. Profit was not the training criterion. Experiments cannot change the selected model."
    )
    cols = st.columns(3)
    cols[0].metric("Selected by V4", selected)
    current = fresh(x, k, now)
    values = x.get("methods", {}) if current else {}
    cols[1].metric(
        "UP votes", f"{sum(v>=.5 for v in values.values())} / 6" if values else "—"
    )
    cols[2].metric(
        "Probability range",
        f"{max(values.values())-min(values.values()):.1%}" if values else "—",
    )
    if current:
        st.caption(f"{x['ticker']}  ·  {eastern(x['predicted'])}  ·  {x['risk']}")
    else:
        st.info(x.get("error", "Waiting for a current six-method forecast."))
    scores = training.get("walk_forward_averages", {})
    rows = []
    for m in METHODS:
        p = values.get(m)
        rows.append(
            {
                "Method": m,
                "Role": "Selected" if m == selected else "Comparison",
                "UP": p,
                "DOWN": 1 - p if current else None,
                "Direction": ("UP" if p >= 0.5 else "DOWN") if current else "—",
                "Δ vs selected": p - values[selected] if current else None,
                "Walk-forward loss": scores.get(m, {}).get("log_loss"),
            }
        )
    st.dataframe(
        pd.DataFrame(rows),
        hide_index=True,
        column_config={
            c: st.column_config.ProgressColumn(
                c, min_value=0.0, max_value=1.0, format="percent"
            )
            for c in ("UP", "DOWN")
        },
    )
    st.caption(
        "Shadow results use one contract per ticker, the next recorded snapshot within the delay limit, ask prices, slippage and estimated fees. They exclude shared portfolio limits. Pair rows compare ETH Only and Kalshi Only. Shared inputs and training periods can correlate errors."
    )
    a, b = st.tabs(["Previously examined holdout", "Forward shadow results"])
    with a:
        h = read("data/team/eth_research.json")
        if not h:
            st.code("python -m src.intelligence")
        elif h.get("settings") != k:
            st.warning("Settings have changed. Run python -m src.intelligence again.")
        report(h)
    with b:
        st.caption(
            "Settled team snapshots replayed under current settings. No live orders or account P&L."
        )
        try:
            report(evaluate(forward(db), k, live=True))
        except ValueError as e:
            st.warning(str(e))
    st.caption(
        "Equal mean and Adaptive are experiments. Adaptive uses prior settled Brier scores by trend, volatility and remaining time. Qualified pair rows require both component scores below 0.25 across at least 30 previous contracts in that context."
    )


def agents(db, latest, k, now):
    st.subheader("AI Team")
    asset = st.radio("Review asset", list(k["assets"]), horizontal=True)
    x = latest.get(asset, {})
    tick = db.execute(
        "select t from journal where a=? order by rowid desc limit 1", (asset,)
    ).fetchone()
    st.caption(
        f"{asset}  ·  Last cycle {eastern(tick[0] if tick else None)}  ·  {x.get('ticker','No current contract')}"
    )
    if not x:
        st.info("No recent worker decision.")
    p = x.get("prob") if asset == "ETH" and fresh(x, k, now) else None
    if (
        asset == "BTC"
        and now < x.get("end", 0)
        and now - x.get("predicted", 0) <= k["prediction_age"]
    ):
        p = x.get("prob")

    def fmt(name, form=".2f"):
        return format(x[name], form) if name in x else "—"

    news = x.get("news", {})
    decision = x.get("decision", "NO TRADE")
    risk = x.get("risk", "Awaiting checks")
    reason = x.get("reason") or x.get("error") or risk
    votes = x.get("methods", {}) if p is not None else {}
    count = sum(v >= 0.5 for v in votes.values())
    roles = [
        (
            "Chief Trading",
            decision,
            f"{reason} · cash ${fmt('cash_before')} · budget ${fmt('budget')} · proposed side {x.get('side','—')} · edge {fmt('edge','.2%')}",
        ),
        (
            "Technical Analyst",
            x.get("direction", "Waiting"),
            f"RSI {fmt('RSI')} · MACD {fmt('MACD')} · strength {fmt('strength','.1%')}",
        ),
        (
            "Prediction",
            ("UP" if p >= 0.5 else "DOWN") if p is not None else "Unavailable",
            (
                f"{x.get('model','—')} · confidence {max(p,1-p):.1%} · {eastern(x.get('predicted'))}"
                if p is not None
                else x.get("error", "Waiting for fresh input")
            ),
        ),
        (
            "News Intelligence",
            news.get("sentiment", "No recent signal"),
            news.get("title", "Monitor feeds") + " · " + eastern(news.get("published")),
        ),
        (
            "Market Analyst",
            f"Spread {fmt('spread','.1%')}",
            f"UP ask {fmt('UP')} · DOWN ask {fmt('DOWN')} · top depth {x.get('UPDepth','—')} / {x.get('DOWNDepth','—')}",
        ),
        (
            "Market Regime",
            x.get("regime", "Waiting"),
            f"15m momentum {fmt('momentum','.2%')} · volatility {fmt('volatility','.2%')}",
        ),
        (
            "Risk Manager",
            "Approved" if risk == "Approved" else "No authorization",
            f"{risk} · open cost ${fmt('exposure')}",
        ),
        (
            "Execution",
            decision,
            f"Paper only · {x.get('n',0)} proposed · price {fmt('price')} · fee {fmt('fee')}",
        ),
        (
            "Performance & Research",
            f"{count} UP / {6-count} DOWN" if votes else "Collecting history",
            (
                "Models disagree"
                if votes and 0 < count < 6
                else "Compare settled observations in Model Intelligence"
            ),
        ),
    ]
    tasks = [
        "Rank proposals",
        "Read price action",
        "Check current odds",
        "Review events",
        "Check bid and ask depth",
        "Classify volatility",
        "Protect shared cash",
        "Simulate fills",
        "Compare outcomes",
    ]
    for i, (role, rec, detail) in enumerate(roles):
        if i % 3 == 0:
            cols = st.columns(3)
        with cols[i % 3].container(border=True):
            st.caption(role + " · " + ("Updated" if x else "Waiting"))
            st.caption(tasks[i] + " · " + eastern(tick[0] if tick else None))
            st.markdown(f"**{rec}**")
            st.write(detail)
    st.caption(
        "Only the prediction card reports model confidence. Other cards show observed signals and deterministic rules."
    )
    st.subheader("Recent decisions")
    st.dataframe(
        pd.read_sql_query(
            """select t,json_extract(payload,'$.ticker') Contract,json_extract(payload,'$.decision') Decision,json_extract(payload,'$.risk') Reason from journal where a=? order by rowid desc limit 30""",
            db,
            params=[asset],
        )
        .assign(Eastern=lambda df: df.t.map(eastern))
        .drop(columns="t"),
        hide_index=True,
    )


def events(db, now):
    st.subheader("News Intelligence")
    st.caption(
        "Headline heuristics · prior events match category, sentiment and asset. Returns use rounded minute closes. No causal inference."
    )
    rows = db.execute("select * from news order by published desc limit 100").fetchall()
    if not rows:
        st.info("Waiting for first feed sync.")
        return
    st.caption(
        "Prior medians are historical comparisons. Predictive impact has not been validated."
    )
    rows = [dict(row) for row in rows]
    event = st.selectbox("Study headline", rows, format_func=lambda e: e["title"])
    st.write(event["source"], event["assets"], event["category"], event["sentiment"])
    st.caption(
        f"Published {eastern(event['published'])} · first observed {eastern(event['seen'])}"
    )
    st.dataframe(pd.DataFrame(study(db, event, now)).round(4), hide_index=True)
    st.dataframe(
        pd.DataFrame(
            [
                dict(
                    Published=eastern(r["published"]),
                    Source=r["source"],
                    Assets=r["assets"],
                    Category=r["category"],
                    Tone=r["sentiment"],
                    Headline=r["title"],
                )
                for r in rows
            ]
        ),
        hide_index=True,
    )
