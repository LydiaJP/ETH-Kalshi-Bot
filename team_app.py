"""Private local dashboard for the team worker."""

from contextlib import closing

import os
import streamlit as st
import plotly.graph_objects as go
from src.team import *
from dashboard import team_views, paper

st.set_page_config(page_title="Kalshi AI Trading Team", layout="wide")
st.markdown(
    """<style>
.stApp{background:radial-gradient(ellipse at 70% 0%,#281f2a,transparent 48%),#100f14;color:#faf6fa}
[data-testid=stSidebar]{background:#19171e}
[data-testid=stMetric],.clock{background:#201d26;border:1px solid #39323f;padding:16px;border-radius:18px}
.clock{text-align:center;background:linear-gradient(120deg,#38242f,#241f30);color:#f2b4c8;letter-spacing:.09em}
.clock b{display:block;font:600 clamp(52px,8vw,110px) monospace;letter-spacing:-.07em;color:#ffe0eb}
h2,h3{color:#f5c5d5} [data-testid=stVerticalBlockBorderWrapper]{border-color:#473340} [data-testid=stMetricValue]{color:#ffe1ec} [data-baseweb=tab-highlight]{background:#ea9eba} .stButton button{border-color:#ef92aa;color:#ffbace}
</style>""",
    unsafe_allow_html=True,
)
# Bootstrap once per full script run. Never capture a connection in a fragment.
with closing(connect()) as bootstrap:
    k = wallet.config(bootstrap, read("team.json"))
del bootstrap
pages = [
    "Overview",
    "BTC Trading",
    "ETH Trading",
    "Model Intelligence",
    "AI Team",
    "News Intelligence",
    "Performance Analytics",
    "Strategy Lab",
    "Settings",
]
st.sidebar.title("◈  Kalshi")
page = st.sidebar.radio("Workspace", pages)
st.sidebar.caption(
    "PAPER ONLY   /   Eastern\n\nStop applies only to this team worker. Legacy processes run independently."
)


def query(db, sql, *args):
    return pd.read_sql_query(sql, db, params=args)


def dt(t):
    return pd.to_datetime(t, unit="s", utc=True)


def clock(t):
    return paper.et(t).strftime("%H:%M") if t else "—"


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
            f'<div class="clock">{label} OPEN · UNTIL CLOSE<b>{m:02}:{s:02}</b>{clock(start)} – {clock(end)} ET　 /　 Next listed open　{nxt}</div>',
            unsafe_allow_html=True,
        )


def account(now):
    folder = Path("data/live/account")
    snap = read(folder / "account_snapshot.json")
    status = read(folder / "account_status.json")
    st.subheader("Kalshi account  ·  read only")
    st.caption(
        "Last successful sync · "
        + (paper.date(stamp(snap["timestamp"])) if snap.get("timestamp") else "Never")
    )
    if not (
        snap.get("mode") == "read_only"
        and snap.get("environment") == "production"
        and status.get("connected")
        and 0 <= now - stamp(snap["timestamp"]) < 120
    ):
        st.warning("Account disconnected or stale. Balances hidden.")
        with st.expander("Connect a read-only account"):
            st.write(
                "Set KALSHI_API_KEY_ID and KALSHI_PRIVATE_KEY_PATH in the private local .env. Keep the key outside Git and never paste it into chat. Set KALSHI_LIVE_TRADING_ENABLED=false."
            )
            st.code("python -m src.account_sync --balance-only --interval 30")
        return
    st.success("Connected · read-only exchange snapshot")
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
            "Reserved": (
                money(b["reserved_balance"] / 100)
                if type(b.get("reserved_balance")) is int
                else "Unavailable"
            ),
        }
    )
    if not positions["complete"]:
        st.caption(
            "Full position details unavailable. Exposure and reserves are not inferred."
        )
    with st.expander("Exchange positions"):
        st.dataframe(positions["market_positions"])


@st.fragment(run_every=None if page == "Settings" else k["refresh_seconds"])
def show():
    with closing(connect(initialize=False)) as db:
        render_page(db)


def render_page(db):
    k = wallet.config(db, read("team.json"))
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
    if os.getenv("PAPER_CONTAINER") == "1":
        with open("/proc/uptime") as f:
            hours = int(float(f.read().split()[0]) // 3600)
        st.caption(
            f"Cloud dashboard online · Linux uptime {hours} h · Private access only"
        )
    started = max((x.get("worker_started", 0) for x in latest.values()), default=0)
    scan = max((x.get("stop_scan") or 0 for x in latest.values()), default=0)
    if started:
        st.caption(
            f"Worker uptime {int((now-started)//60)} min · Stop scan "
            + (f"{int(now-scan)}s ago" if scan else "pending")
        )
    if page == "Settings":
        paper.settings(db, k, wallet.state(db, k, now))
        return
    with db:
        db.execute("begin")
        s = wallet.state(db, k, now)
        tr = query(db, "select * from trades order by t")
    if page == "Overview":
        timers()
        paper.overview(s, k)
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
                    and x.get("model")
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
                    st.caption(
                        f"{x['model']} · {paper.date(x['predicted'])}"
                        + (" · SHADOW ONLY" if x.get("shadow") else "")
                    )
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
                    f"{x.get('regime','—')}  ·  News {x.get('news',{}).get('sentiment','—')}  ·  Exposure {money(o.basis.sum()/100)}"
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
        paper.positions(db, s, k, now, page[:3] if page in pages[1:3] else None)
    elif page == "Model Intelligence":
        team_views.models(db, latest, k, now, read)
    elif page == "AI Team":
        team_views.agents(db, latest, k, now)
    elif page == "News Intelligence":
        st.subheader("Latest feed checks")
        checks = query(
            db, "select source,checked,detail from feed_status order by source"
        )
        if not checks.empty:
            checks["checked"] = checks.checked.map(paper.date)
            st.dataframe(checks, hide_index=True)
        team_views.events(db, now)
    else:
        if page == "Strategy Lab":
            from src.team_lab import FEATURES, samples, evaluate

            from src.shadow_lab import study as shadow_study

            st.subheader("Forward threshold comparison")
            st.caption(
                "Read-only · one unit per model and contract, delayed price and fee check, held to settlement. No strategy changes."
            )
            if st.button("Compare settled contracts"):
                with db:
                    db.execute("begin")
                    st.session_state["shadow_study"] = (now, shadow_study(db, now))
            if "shadow_study" in st.session_state:
                recorded, result = st.session_state["shadow_study"]
                st.caption(
                    f"Snapshot {paper.date(recorded)} · Closed paper trades {result['closed_paper_trades']} / 100 · ETH forecast coverage by ticker-minute"
                )
                st.dataframe(pd.DataFrame(result["eth_minutes"]).T)
                if result["shadow_results"]:
                    st.dataframe(
                        pd.DataFrame(result["shadow_results"]), hide_index=True
                    )
                    st.caption(
                        "The prior Brier leader appears after 30 previously settled ETH contracts. Compare over matching periods. The 100-trade milestone is for review only."
                    )
                else:
                    st.info("Waiting for complete forecasts with finalized outcomes.")
            folder = Path("data/team/BTC/minute")
            active = read(folder / "current.json")
            if str(active.get("run", "")).isdigit():
                study = read(folder / active["run"] / "report.json")
                if study:
                    st.subheader(
                        "BTC minute model · "
                        + (
                            "paper"
                            if active.get("paper") and study.get("eligible")
                            else "shadow"
                        )
                    )
                    st.caption(
                        f"Run {active['run']} · {study['train']} training contracts · {study['test']} holdout contracts · Gate passed {study['eligible']}"
                    )
                    st.dataframe(
                        pd.DataFrame(
                            {"BTC": study["metrics"], "Constant": study["constant"]}
                        ).T
                    )
            reports = sorted(Path("data/team/BTC/research").glob("*/report.json"))
            if reports:
                btc = read(reports[-1])
                st.subheader("BTC candidate · research only")
                st.caption(
                    f"{btc['train']} training contracts · {btc['holdout']} test contracts · five minutes after opening"
                )
                st.dataframe(pd.DataFrame(btc["scores"]).T)
                if btc.get("development_folds"):
                    st.caption("Earlier expanding-window validation")
                    st.dataframe(
                        pd.DataFrame(btc["development_folds"]), hide_index=True
                    )
                if "momentum_accuracy" in btc:
                    st.caption(f"Momentum baseline {btc['momentum_accuracy']:.1%}")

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
            from src.forward_report import report as forward_report

            st.subheader("Forward evidence · current portfolio")
            with db:
                db.execute("begin")
                evidence = forward_report(db, now)
            st.caption(
                f"ETH minutes with usable forecasts {evidence['eth_usable_minutes']} / {evidence['eth_observed_minutes']} observed · pressure gaps without recovery in the same minute {evidence['eth_pressure_only_blocked_minutes']}"
            )
            st.caption(
                "First valid observation per settled contract and model. Paired midpoint uses the same book. Gap midpoint is a research benchmark only."
            )
            if evidence["models"]:
                st.dataframe(pd.DataFrame(evidence["models"]), hide_index=True)
            st.caption(
                f"Unfilled Chief proposals with outcomes {evidence['skipped_proposals']} · hypothetical one-contract settlement total ${evidence['hypothetical_one_unit_usd']:.2f} including estimated entry costs. Ignores stops and capital constraints. Excluded from P&L."
            )
            if evidence["top_no_trade_polls"]:
                st.dataframe(
                    pd.DataFrame(
                        evidence["top_no_trade_polls"].items(),
                        columns=["No trade reason", "Polls"],
                    ),
                    hide_index=True,
                )
            paper.research(db, s)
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
            paper.positions(db, s, k, now, page[:3] if page in pages[1:3] else None)


show()
