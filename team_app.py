"""Private local dashboard for the team worker."""

from contextlib import closing

import streamlit as st
import plotly.graph_objects as go
from src.team import *

st.set_page_config(page_title="Kalshi AI Trading Team", layout="wide")
st.markdown(
    """<style>
.stApp{background:radial-gradient(ellipse at 70% 0%,#281f2a,transparent 48%),#100f14;color:#faf6fa}
[data-testid=stSidebar]{background:#19171e}
[data-testid=stMetric],.clock{background:#201d26;border:1px solid #39323f;padding:16px;border-radius:18px}
.clock{text-align:center;background:linear-gradient(120deg,#38242f,#241f30);color:#f2b4c8;letter-spacing:.09em}
.clock b{display:block;font:600 clamp(52px,8vw,110px) monospace;letter-spacing:-.07em;color:#ffe0eb}
h2,h3{color:#dfcafa} .stButton button{border-color:#ef92aa;color:#ffbace}
</style>""",
    unsafe_allow_html=True,
)
# Bootstrap once per full script run. Never capture a connection in a fragment.
with closing(connect()):
    pass
k = read("team.json")
pages = [
    "Overview",
    "BTC Trading",
    "ETH Trading",
    "AI Team",
    "News Intelligence",
    "Performance Analytics",
    "Strategy Lab",
]
st.sidebar.title("◈  Kalshi")
page = st.sidebar.radio("Workspace", pages)
st.sidebar.caption(
    "PAPER ONLY   /   UTC\n\nStop applies only to this team worker. Legacy processes run independently."
)


def query(db, sql, *args):
    return pd.read_sql_query(sql, db, params=args)


def dt(t):
    return pd.to_datetime(t, unit="s", utc=True)


def clock(t):
    return dt(t).strftime("%H:%M") if t else "—"


def money(v):
    return f"${v:,.2f}" if pd.notna(v) else "—"


def metrics(values):
    for col, (key, val) in zip(st.columns(len(values)), values.items()):
        col.metric(key, val)


@st.fragment(run_every=1)
def timers():
    with closing(connect(initialize=False)) as db:
        render_timers(db)


def render_timers(db):
    now = int(time.time())
    groups = {}
    for a in k["assets"]:
        row = db.execute(
            "select t,payload from journal where a=? order by rowid desc limit 1", (a,)
        ).fetchone()
        if row and 0 <= now - row[0] <= 30:
            x = json.loads(row[1])
            if x.get("start", now + 1) <= now < x.get("end", 0):
                groups.setdefault((x["start"], x["end"]), []).append((a, x.get("next")))
    if not groups:
        st.markdown(
            '<div class="clock">MARKET CLOCK UNAVAILABLE<b>—:—</b>Awaiting verified intervals</div>',
            unsafe_allow_html=True,
        )
    for col, ((start, end), assets) in zip(
        st.columns(max(1, len(groups))), groups.items()
    ):
        m, s = divmod(end - now, 60)
        label = " · ".join(a for a, _ in assets)
        nxt = " · ".join(a + " " + clock(t) for a, t in assets)
        col.markdown(
            f'<div class="clock">{label} OPEN · UNTIL CLOSE<b>{m:02}:{s:02}</b>{clock(start)} – {clock(end)} UTC　 /　 Next listed open　{nxt}</div>',
            unsafe_allow_html=True,
        )


def account(now):
    folder = Path("data/live/account")
    snap = read(folder / "account_snapshot.json")
    status = read(folder / "account_status.json")
    st.subheader("Kalshi account  ·  read only")
    st.caption("Last snapshot  " + str(snap.get("timestamp", "Never")))
    if not (
        snap.get("mode") == "read_only"
        and snap.get("environment") == "production"
        and status.get("connected")
        and 0 <= now - stamp(snap["timestamp"]) < 120
    ):
        st.warning("Account disconnected or stale. Balances hidden.")
        return
    b = snap["balance"]
    cash = b["balance"] / 100
    value = b["portfolio_value"] / 100
    positions = snap["positions"]
    exposure = None
    if positions["complete"] and all(
        p.get("market_exposure_dollars") is not None
        for p in positions["market_positions"]
    ):
        exposure = sum(
            float(p["market_exposure_dollars"]) for p in positions["market_positions"]
        )
    metrics(
        {
            "Equity": money(cash + value),
            "Cash": money(cash),
            "Position value": money(value),
            "Position exposure": money(exposure),
            "Reserved": "Unavailable",
        }
    )
    with st.expander("Exchange positions"):
        st.dataframe(positions["market_positions"])


def portfolio(trades, latest, now):
    opened = trades[trades.closed.isna()].copy()
    closed = trades[trades.closed.notna()].copy()

    def mark(r):
        x = latest.get(r.a, {})
        if (
            x.get("ticker") == r.ticker
            and 0 <= now - x.get("quoted", 0) <= k["max_age"]
            and now < r.expiry
        ):
            return 1 - x["DOWN" if r.side == "UP" else "UP"]

    opened["bid"] = [mark(r) for r in opened.itertuples()]
    opened["value"] = pd.to_numeric(opened.bid) * opened.n
    opened["unrealized"] = opened.value - opened.entry * opened.n - opened.fee
    u = opened.unrealized.sum(skipna=False)
    today = dt(now).normalize()
    periods = {
        "Today": today,
        "Week": today - pd.Timedelta(days=today.weekday()),
        "Month": today.replace(day=1),
        "Lifetime": dt(0),
    }
    st.subheader("Paper performance")
    st.caption(
        "UTC · Monday weeks · Realized by settlement sync, net of entry fees. Net includes the current open book once per view. No exit fee until realized."
    )
    for col, (name, start) in zip(st.columns(4), periods.items()):
        p = closed[closed.closed >= start.timestamp()].pnl.astype(float)
        net = p.sum() + u
        col.metric(
            name, money(net), ("Profit" if net > 0 else "- Loss") if net else None
        )
        col.caption(f"Realized {money(p.sum())}  ·  Open {money(u)}")
        col.write(
            f"{len(p)} trades · {(p>0).sum()}W / {(p<0).sum()}L · "
            + (f"{(p>0).mean():.0%}" if len(p) else "—")
        )
    st.subheader("Open positions")
    if opened.empty:
        st.caption("No team positions.")
    else:
        st.dataframe(
            opened.assign(expiry=dt(opened.expiry)).drop(
                columns=["closed", "exit", "pnl"]
            ),
            hide_index=True,
        )
    st.subheader("Closed positions")
    c, d = st.columns(2)
    asset = c.selectbox("Asset", ["All", *k["assets"]])
    span = d.selectbox("Period", ["Lifetime", "Today", "Week", "Month", "Custom"])
    if asset != "All":
        closed = closed[closed.a == asset]
    if span == "Custom":
        dates = st.date_input("UTC range", (today.date(), today.date()))
        if len(dates) != 2:
            return
        closed = closed[
            (closed.closed >= pd.Timestamp(dates[0], tz="UTC").timestamp())
            & (closed.closed < pd.Timestamp(dates[1], tz="UTC").timestamp() + 86400)
        ]
    else:
        closed = closed[closed.closed >= periods[span].timestamp()]
    if closed.empty:
        st.caption("No matching settlements.")
    else:
        st.dataframe(
            closed.assign(t=dt(closed.t), closed=dt(closed.closed)).drop(
                columns="expiry"
            ),
            hide_index=True,
        )


@st.fragment(run_every=5)
def show():
    with closing(connect(initialize=False)) as db:
        render_page(db)


def render_page(db):
    now = int(time.time())
    latest = {}
    for a in k["assets"]:
        r = db.execute(
            "select t,payload from journal where a=? order by rowid desc limit 1", (a,)
        ).fetchone()
        if r and 0 <= now - r[0] <= 30:
            latest[a] = json.loads(r[1])
    stopped = db.execute("select halt from control").fetchone()[0]
    left, right = st.columns([4, 1])
    left.title("Kalshi AI Trading Team")
    if right.button("Resume paper" if stopped else "Emergency stop"):
        with db:
            db.execute("update control set halt=?", (int(not stopped),))
        st.rerun()
    left.caption(
        "PAPER ONLY   /   "
        + ("STOPPED" if stopped else "Worker active" if latest else "Worker offline")
        + "   /   "
        + "   ·   ".join(
            a
            + (
                " book synced"
                if 0 <= now - latest.get(a, {}).get("quoted", 0) <= k["max_age"]
                else " API unavailable"
            )
            for a in k["assets"]
        )
    )
    tr = query(db, "select * from trades order by t")
    if page == "Overview":
        timers()
        account(now)
    if page in pages[:3]:
        assets = ["BTC", "ETH"] if page == "Overview" else [page[:3]]
        for col, a in zip(st.columns(len(assets)), assets):
            with col.container(border=True):
                x = latest.get(a, {})
                st.subheader(
                    a
                    + "   ·   "
                    + (
                        money(x.get("spot"))
                        if 60 <= now - x.get("bar", 0) < 120
                        else "—"
                    )
                )
                st.caption(x.get("ticker", "Market unavailable"))
                p = x.get("prob")
                if (
                    p
                    and (
                        a != "ETH"
                        or (
                            x.get("source") == "live_v4"
                            and x["observation"] == (now - 10) // 60 * 60
                            and 0 <= now - x["received"] <= k["prediction_age"]
                        )
                    )
                    and now < x["end"]
                    and now - x["predicted"] <= k["prediction_age"]
                    and now - x["quoted"] <= k["max_age"]
                ):
                    st.caption(f"{x['model']} · {dt(x['predicted'])}")
                    st.progress(p, text=f"UP {p:.1%}   /   DOWN {1-p:.1%}")
                else:
                    st.caption("Prediction unavailable")
                    st.text(
                        x.get("error")
                        or (
                            "Waiting for fresh model or quote"
                            if x
                            else "No recent worker cycle"
                        )
                    )

                o = tr[(tr.a == a) & tr.closed.isna()]
                st.write(
                    x.get("decision", "NO TRADE"),
                    " · ",
                    x.get("risk", "Waiting for data"),
                )
                st.caption(
                    f"{x.get('regime','—')}  ·  News {x.get('news',{}).get('sentiment','—')}  ·  Exposure {money((o.n*o.entry+o.fee).sum())}"
                )
                if x.get("news"):
                    st.text(x["news"]["title"])
                if x.get("warnings"):
                    st.warning("Unavailable · " + ", ".join(x["warnings"]))
        if len(assets) == 1:
            tr = tr[tr.a == a]
            f = query(
                db, "select * from candles where a=? order by t desc limit 120", a
            ).iloc[::-1]
            if len(f):
                st.plotly_chart(
                    go.Figure(
                        go.Candlestick(
                            x=dt(f.t),
                            open=f.o,
                            high=f.h,
                            low=f.l,
                            close=f.c,
                            increasing_line_color="#80dfba",
                            decreasing_line_color="#ef93ad",
                        )
                    )
                )
            st.json(x)
        else:
            st.subheader("AI team · latest review")
            for a, x in latest.items():
                st.write(
                    a,
                    x.get("side", "—"),
                    x.get("decision"),
                    x.get("risk"),
                    (
                        "· Technical disagreement"
                        if x.get("side") and x.get("direction") != x["side"]
                        else ""
                    ),
                )
            st.caption("Approvals are synchronous. No pending queue.")
        portfolio(tr, latest, now)
    elif page == "AI Team":
        for name, keys in {
            "Chief": ["decision", "reason", "edge"],
            "Technical": ["RSI", "MACD", "direction", "strength"],
            "Prediction": ["model", "prob"],
            "News": ["news", "historical_mean", "samples"],
            "Market": ["ticker", "UP", "DOWN", "spread"],
            "Regime": ["regime", "cross"],
            "Risk": ["risk"],
            "Execution": ["decision", "price", "fee", "n"],
            "Research": ["cross", "samples"],
        }.items():
            with st.expander(name):
                st.json(
                    {a: {key: x.get(key) for key in keys} for a, x in latest.items()}
                )
        st.dataframe(query(db, "select * from journal order by rowid desc limit 100"))
    elif page == "News Intelligence":
        st.caption(
            "Headline heuristics · close-to-close returns from the minute preceding publication. Empty horizons lack observations."
        )
        for e in db.execute(
            "select * from news order by published desc limit 30"
        ).fetchall():
            with st.expander(e["title"]):
                st.write(
                    str(dt(e["published"])),
                    e["source"],
                    e["assets"],
                    e["category"],
                    e["sentiment"],
                )
                st.json({a: reactions(db, a, e, now) for a in k["assets"]})
    else:
        if page == "Strategy Lab":
            from src.team_lab import FEATURES, samples, evaluate

            with st.form("lab"):
                target = st.selectbox("Independent model study", ["BTC", "ETH"])
                features = st.multiselect("Input features", FEATURES, default=FEATURES)
                edge = st.slider("Study edge", 0.0, 0.5, 0.05)
                st.caption(
                    "Expanding windows · first eligible quote per market · one contract · no portfolio constraints. Research only."
                )
                if st.form_submit_button("Compare XGBoost and logistic regression"):
                    try:
                        st.dataframe(evaluate(samples(db, target), features, edge, k))
                    except (ValueError, ImportError) as exc:
                        st.warning(str(exc))
            threshold = st.slider("Minimum recorded edge", 0.0, 0.5, 0.05)
            st.caption(
                "First eligible observation per settled contract. Hypothetical fills ignore capital constraints. No model promotion."
            )
            f = query(
                db,
                """with j as (select a,t,payload,result,row_number() over(partition by ticker order by t,journal.rowid) rn from journal join outcomes on ticker=json_extract(payload,'$.ticker') where json_extract(payload,'$.edge')>=? and json_extract(payload,'$.chief')=1)
   select * from j where rn=1""",
                threshold,
            )
            rows = []
            for r in f.itertuples():
                x = json.loads(r.payload)
                rows.append(
                    dict(
                        asset=r.a,
                        model=x["model"],
                        regime=x["regime"],
                        profit=x["n"]
                        * (int((x["side"] == "UP") == bool(r.result)) - x["price"])
                        - x["fee"],
                    )
                )
            if rows:
                st.dataframe(
                    pd.DataFrame(rows)
                    .groupby(["asset", "model", "regime"])
                    .profit.agg(["count", "sum", "mean"])
                )
            else:
                st.info("Awaiting settled predictions.")
        else:
            for a, g in tr.dropna(subset=["closed"]).sort_values("closed").groupby("a"):
                p = g.pnl.astype(float)
                curve = p.cumsum()
                st.subheader(a)
                metrics(
                    {
                        "Profit factor": (
                            round(p[p > 0].sum() / -p[p < 0].sum(), 2)
                            if (p < 0).any()
                            else "—"
                        ),
                        "Drawdown": money((curve.cummax().clip(lower=0) - curve).max()),
                        "Mean trade": money(p.mean()),
                        "Mean loss": money(p[p < 0].mean()),
                        "Fees": money(g.fee.sum()),
                    }
                )
                st.line_chart(
                    pd.Series(curve.values, index=dt(g.closed)), color="#efa6c0"
                )
            st.subheader("Drift check · last 30 vs previous 30 contracts")
            st.dataframe(
                query(
                    db,
                    """with f as (select a,t,result,json_extract(payload,'$.prob') p,row_number() over(partition by ticker order by t,journal.rowid) rn from journal join outcomes on ticker=json_extract(payload,'$.ticker') where json_extract(payload,'$.prob') is not null), ranked as (select *,row_number() over(partition by a order by t desc) seq from f where rn=1) select a,avg(case when seq<=30 then (p-result)*(p-result) end) recent_brier,avg(case when seq>30 then (p-result)*(p-result) end) previous_brier from ranked where seq<=60 group by a having count(*)=60""",
                )
            )
            st.subheader("Calibration · first prediction per contract")
            st.dataframe(
                query(
                    db,
                    """with f as (select a,result,json_extract(payload,'$.prob') p,row_number() over(partition by ticker order by t,journal.rowid) rn from journal join outcomes on ticker=json_extract(payload,'$.ticker') where json_extract(payload,'$.prob') is not null) select a,cast(p*10 as integer) decile,count(*) samples,avg(p) forecast,avg(result) observed,avg((p>=0.5)=result) accuracy,avg((p-result)*(p-result)) brier from f where rn=1 group by a,decile""",
                )
            )
            portfolio(tr, latest, now)


show()
