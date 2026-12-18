"""Eastern-time presentation of the team's paper-only cent ledger."""

import pandas as pd
import streamlit as st
from src import wallet


def et(t):
    return pd.Timestamp(t, unit="s", tz="UTC").tz_convert(wallet.EAST)


def date(t):
    return et(t).strftime("%b %d %Y %H:%M:%S %Z") if t else "—"


def usd(c):
    return f"${c/100:,.2f}" if c is not None else "—"


def pct(v):
    return f"{v:.2%}" if v is not None else "—"


def metrics(pairs):
    for col, (name, value) in zip(st.columns(len(pairs)), pairs.items()):
        col.metric(name, value)


def overview(s, k):
    if s["equity"] and s["equity"] > 0:
        metrics(
            {
                label: pct(
                    sum(
                        r["basis"]
                        for r in s["opened"]
                        if asset is None or r["a"] == asset
                    )
                    / s["equity"]
                )
                for label, asset in [
                    ("Total exposure", None),
                    ("BTC exposure", "BTC"),
                    ("ETH exposure", "ETH"),
                ]
            }
        )
    st.caption(
        f"Open {len(s['opened'])}/{k['max_positions']} · Up to {k['max_per_asset']} per asset · Portfolio {k['portfolio_pct']}% · Asset {k['asset_pct']}% · Correlated {k['correlated_pct']}%"
    )
    st.subheader("Paper trading account")
    st.caption(
        f"Shared BTC + ETH  ·  #{s['id']}  ·  Opened {date(s['created'])}  ·  USD"
    )
    net = s["adjusted"] - s["initial"] if s["adjusted"] is not None else None
    metrics(
        {
            "Current equity": usd(s["equity"]),
            "Available cash": usd(s["cash"]),
            "Net P&L": usd(net),
            "Next budget": usd(s["budget"]),
        }
    )
    metrics(
        {
            "Starting cash": usd(s["initial"]),
            "Open value": usd(s["value"]),
            "Reserved": "$0.00",
            "Return": pct(net / s["initial"] if net is not None else None),
        }
    )
    metrics(
        {
            "Position size": pct(k["size_pct"] / 100),
            "Stop target": pct(k["stop_pct"] / 100),
            "Compounding": "On" if k["compound"] else "Off",
            "Max drawdown": pct(s["worst"]),
        }
    )
    metrics(
        {
            "Realized": usd(s["realized"]),
            "Unrealized": usd(net - s["realized"] if net is not None else None),
            "Fees": usd(s["fees"]),
            "Peak equity": usd(s["high"]),
        }
    )
    st.caption(
        f"Entry turnover {usd(s['turnover'])} · Cash adjustments {usd(s['flows'])} · Open cost {usd(s['exposure'])} of {usd(wallet.limits(s,k)[0]) if s['equity'] is not None else 'unknown'} · No resting entry orders. Budget is before risk and liquidity limits."
    )
    if s["equity"] is None:
        st.warning(
            "No complete fresh bid valuation. New entries are blocked. Check worker and exit status."
        )
    for r in s["opened"]:
        if r["triggered"]:
            st.error(f"{r['ticker']} · {r['status']} · {r['qty']} contracts remaining")
        elif r["bid"] and r["bid"] <= r["entry"] * (1 - r["stop"] / 100) * 1.15:
            st.warning(f"{r['ticker']} is within 15% of its stop target.")


def summaries(db, s, now, asset):
    day = et(now).normalize()
    periods = {
        "Today": day,
        "This week": day - pd.DateOffset(days=day.weekday()),
        "This month": day.replace(day=1),
        "All time": et(0),
    }
    rows = [r for r in s["rows"] if asset == "Combined" or r["a"] == asset]
    exits = db.execute(
        "select e.*,t.a from exits e join trades t using(ticker) where account=?",
        (s["id"],),
    ).fetchall()
    exits = [r for r in exits if asset == "Combined" or r["a"] == asset]
    entryfees = {r["ticker"]: r["paid"] for r in rows}
    for r in exits:
        entryfees[r["ticker"]] -= r["fee"]
    result = []
    for label, boundary in periods.items():
        t = boundary.timestamp()
        before = db.execute(
            "select * from curve where account=? and t<? order by rowid desc limit 1",
            (s["id"], t),
        ).fetchone()
        base = before["equity"] if before else s["initial"]
        if asset == "Combined":
            start = before["adjusted"] if before else s["initial"]
            current = s["adjusted"]
        else:
            start = before[asset.lower()] if before else 0
            current = s["pnl"][asset]
        net = current - start if current is not None else None
        realized = sum(r["realized"] for r in exits if r["t"] >= t)
        closed = [r for r in rows if r["closed"] and r["closed"] >= t]
        wins = sum(r["realized"] > 0 for r in closed)
        losses = sum(r["realized"] < 0 for r in closed)
        fees = sum(entryfees[r["ticker"]] for r in rows if r["t"] >= t) + sum(
            r["fee"] for r in exits if r["t"] >= t
        )
        stops = len(
            {r["ticker"] for r in exits if r["t"] >= t and r["reason"] == "Stop-loss"}
        )
        result.append(
            {
                "Period": label,
                "Net $": net / 100 if net is not None else None,
                "Return": pct(net / base if base and net is not None else None),
                "Realized $": realized / 100,
                "Δ unrealized $": (net - realized) / 100 if net is not None else None,
                "Closed": len(closed),
                "Wins": wins,
                "Losses": losses,
                "Win rate": pct(wins / len(closed) if closed else None),
                "Fees $": fees / 100,
                "Stops": stops,
            }
        )
    return pd.DataFrame(result)


def positions(db, s, k, now, asset=None):
    st.subheader("Paper performance")
    asset = asset or st.radio(
        "Portfolio view", ["Combined", "ETH", "BTC"], horizontal=True
    )
    st.caption(
        "Eastern time · Monday weeks · Net excludes cash changes. Returns use opening shared equity. Asset percentages show contribution. Unrealized is the change since the last mark before each period."
    )
    summary = summaries(db, s, now, asset)
    st.dataframe(
        summary.style.map(
            lambda v: (
                ""
                if pd.isna(v)
                else "color:#78dfb7" if v > 0 else "color:#ff829c" if v < 0 else ""
            ),
            subset=["Net $", "Realized $", "Δ unrealized $"],
        ).format(precision=2, na_rep="—"),
        hide_index=True,
    )
    curve = pd.read_sql_query(
        "select * from curve where account=? order by rowid", db, params=[s["id"]]
    )
    if len(curve) > 1:
        curve.index = pd.to_datetime(curve.t, unit="s", utc=True).dt.tz_convert(
            wallet.EAST
        )
        fields = ["equity", "adjusted"] if asset == "Combined" else [asset.lower()]
        st.line_chart(curve[fields] / 100, color=["#efa6c0", "#c4a5eb"][: len(fields)])
    else:
        st.caption("Equity history begins with the first change in value.")
    opened = []
    closed = []
    for r in s["rows"]:
        if asset != "Combined" and r["a"] != asset:
            continue
        row = {
            "Asset": r["a"],
            "Ticker": r["ticker"],
            "Side": r["side"],
            "Opened": date(r["t"]),
            "Cash before": usd(r["before_cash"]),
            "Contracts": r["n"],
            "Entry": usd(round(r["entry"] * 100)),
            "Original cost": usd(r["cost"]),
            "Fees": usd(r["paid"]),
            "Entry reason": r["reason"],
        }
        if r["qty"]:
            value = s["marks"][r["ticker"]]
            net = value - r["basis"] if value is not None else None
            target = r["cost"] * (1 - r["stop"] / 100)
            fresh = (
                r["marked"]
                and 0 <= now - r["marked"] <= k["max_age"]
                and now < r["expiry"]
                and r["bid"]
            )
            opened.append(
                {
                    **row,
                    "Left": r["qty"],
                    "Expires": date(r["expiry"]),
                    "Size": pct(r["size"] / 100),
                    "Budget": usd(r["budget"]),
                    "Bid": f"${r['bid']:.4f}" if fresh else "—",
                    "Depth": r["depth"] if fresh else None,
                    "Value": usd(value),
                    "Unrealized": usd(net),
                    "Return": pct(net / r["basis"] if net is not None else None),
                    "Original stop": usd(target),
                    "To stop / unit": (
                        usd(r["bid"] * 100 - target / r["n"]) if fresh else "—"
                    ),
                    "Status": r["status"],
                }
            )
        else:
            closed.append(
                {
                    **row,
                    "Closed": date(r["closed"]),
                    "Average exit": f"${r['exit']:.4f}",
                    "Gross": usd(r["proceeds"] - r["cost"]),
                    "Net $": r["pnl"],
                    "Return": pct(r["realized"] / r["cost"]),
                    "Cash after": usd(r["after_cash"]),
                    "Final exit": r["exit_reason"],
                    "Day": et(r["closed"]).date(),
                }
            )
    st.subheader("Open positions")
    if opened:
        st.dataframe(pd.DataFrame(opened), hide_index=True)
        with st.expander("Request a paper exit at the next available bid"):
            ticker = st.selectbox("Contract", [r["Ticker"] for r in opened])
            reason = st.selectbox(
                "Exit type", ["Emergency exit", "Risk Manager exit", "Strategy exit"]
            )
            if st.button("Request paper exit"):
                wallet.request_exit(db, ticker, reason)
                st.info("The worker will check executable depth.")
    else:
        st.caption("No open positions.")
    st.subheader("Closed positions")
    if closed:
        f = pd.DataFrame(closed)
        c, d, e = st.columns(3)
        kind = c.selectbox("Result", ["All", "Profit", "Loss", "Flat"])
        reason = d.selectbox("Final exit", ["All", *sorted(f["Final exit"].unique())])
        period = e.selectbox(
            "Closed during", ["All time", "Today", "This week", "This month", "Custom"]
        )
        today = et(now).normalize()
        if period == "Custom":
            dates = st.date_input("Eastern range", (today.date(), today.date()))
            if len(dates) == 2:
                f = f[f.Day.between(*dates)]
        elif period != "All time":
            start = {
                "Today": today,
                "This week": today - pd.DateOffset(days=today.weekday()),
                "This month": today.replace(day=1),
            }[period]
            f = f[f.Day >= start.date()]
        if reason != "All":
            f = f[f["Final exit"] == reason]
        if kind != "All":
            profit = f["Net $"]
            f = f[{"Profit": profit > 0, "Loss": profit < 0, "Flat": profit == 0}[kind]]
        st.dataframe(f.drop(columns="Day"), hide_index=True)
    else:
        st.caption("No closed trades yet.")
    with st.expander("Exit fills and settlement history"):
        fills = pd.read_sql_query(
            "select t,ticker,n,price,fee,realized,reason from exits where account=? order by rowid desc",
            db,
            params=[s["id"]],
        )
        if asset != "Combined":
            fills = fills[
                fills.ticker.isin([r["ticker"] for r in s["rows"] if r["a"] == asset])
            ]
        fills["t"] = fills.t.map(date)
        st.caption(
            "Prices, fees and realized amounts in cents. Partial exits are separate rows."
        )
        st.dataframe(fills, hide_index=True)


def settings(db, k, s):
    st.subheader("Paper settings")
    st.caption(
        "Live orders disabled · A saved stop applies to new trades. Existing positions retain their original target. Raising limits requires explicit confirmation."
    )
    a = wallet.account(db)
    with st.form("settings", clear_on_submit=True):
        initial = st.number_input(
            "Initial USD · reset only",
            1.0,
            1000000.0,
            float(a["initial"] / 100),
            step=1.0,
        )
        values = {}
        specs = [
            ("size_pct", "Position %", 0.01, 100.0),
            ("stop_pct", "Loss target %", 0.01, 100.0),
            ("max_positions", "Open positions", 1, 20),
            ("max_per_asset", "Positions per asset", 1, 20),
            ("portfolio_pct", "Total exposure %", 0.01, 100.0),
            ("asset_pct", "Per asset %", 0.01, 100.0),
            ("correlated_pct", "Correlated exposure %", 0.01, 100.0),
            ("daily_loss", "Daily loss USD", 0.01, 1000000.0),
            ("total_loss", "Total loss USD", 0.01, 1000000.0),
            ("drawdown_pct", "Max drawdown %", 0.01, 100.0),
            ("loss_streak", "Consecutive losses", 1, 100),
            ("daily_orders", "Entries per day", 1, 500),
            ("fee_rate", "Fee coefficient", 0.0, 1.0),
            ("slippage", "Slippage per unit USD", 0.0, 0.5),
            ("max_spread", "Maximum spread USD", 0.0, 1.0),
            ("min_seconds", "Closing buffer seconds", 1, 899),
            ("max_age", "Quote age seconds", 1, 60),
            ("prediction_age", "Forecast age seconds", 1, 120),
            ("news_seconds", "Feed refresh seconds", 60, 3600),
            ("refresh_seconds", "Dashboard seconds", 2, 30),
        ]
        cols = st.columns(3)
        for i, (key, title, lo, hi) in enumerate(specs):
            values[key] = cols[i % 3].number_input(title, lo, hi, type(lo)(k[key]))
        values["compound"] = st.checkbox("Automatic compounding", value=k["compound"])
        values["news_enabled"] = st.checkbox("Monitor news", value=k["news_enabled"])
        values["assets"] = {}
        for symbol, cfg in k["assets"].items():
            left, mid, right = st.columns(3)
            values["assets"][symbol] = {
                "enabled": left.checkbox("Enable " + symbol, value=cfg["enabled"]),
                "probability": mid.number_input(
                    symbol + " min probability", 0.5, 1.0, float(cfg["probability"])
                ),
                "edge": right.number_input(
                    symbol + " min edge", 0.0, 1.0, float(cfg["edge"])
                ),
            }
        fixed = st.checkbox("Also enforce absolute USD ceiling", value="exposure" in k)
        dollars = st.number_input(
            "Additional USD ceiling", 0.01, 1000000.0, float(k.get("exposure", 2))
        )
        if fixed:
            values["exposure"] = dollars
        reset = st.checkbox("Archive this portfolio and start a new halted account")
        confirmation = st.text_input(
            "Type SAVE to confirm all changes including any risk increase, or RESET to archive and restart"
        )
        if st.form_submit_button("Apply confirmed settings"):
            try:
                wallet.configure(
                    db,
                    values,
                    round(initial * 100),
                    confirmation == ("RESET" if reset else "SAVE"),
                    reset,
                    (a["id"], a["settings"]),
                )
                st.rerun()
            except ValueError as e:
                st.error(str(e))
    with st.expander("Cash changes · flat portfolio only"):
        with st.form("flows", clear_on_submit=True):
            reason = st.selectbox("Change", ["Deposit", "Withdrawal", "Adjustment"])
            amount = st.number_input(
                "USD · negative for withdrawal", -1000000.0, 1000000.0, 0.0
            )
            confirm = st.checkbox("Confirm one paper cash change")
            if st.form_submit_button("Record change"):
                try:
                    wallet.adjust(db, k, round(amount * 100), reason, confirm)
                    st.rerun()
                except ValueError as e:
                    st.error(str(e))
        history = pd.read_sql_query(
            "select t,amount/100.0 USD,reason from flows where account=?",
            db,
            params=[s["id"]],
        )
        history.t = history.t.map(date)
        st.dataframe(history, hide_index=True)
    with st.expander("Read-only archives"):
        st.caption(
            "Archive 0 holds prior team trades. No archive is included in current equity."
        )

        tables = [
            r[0]
            for r in db.execute(
                "select name from sqlite_master where type='table' and name glob 'archived_trades_[0-9]*'"
            )
            if r[0][16:].isdigit()
        ]
        if tables:
            name = st.selectbox("Archive", tables)
            st.dataframe(
                pd.read_sql_query(f"select * from {name}", db), hide_index=True
            )


def research(db, s):
    st.subheader("Portfolio research · observed paper results")
    closed = [r for r in s["rows"] if r["closed"]]
    if not closed:
        st.caption("No completed positions. No sizing or exit conclusions yet.")
        return
    net = pd.Series([r["realized"] / 100 for r in closed])
    losses = net[net < 0]
    wins = net[net > 0]
    metrics(
        {
            "Mean win": usd(wins.mean() * 100) if len(wins) else "—",
            "Mean loss": usd(losses.mean() * 100) if len(losses) else "—",
            "Profit factor": f"{wins.sum()/-losses.sum():.2f}" if len(losses) else "—",
            "Max drawdown": pct(s["worst"]),
        }
    )
    returns = pd.Series([r["realized"] / r["before_cash"] for r in closed])
    risk = (
        returns.mean() / returns.std()
        if len(returns) > 1 and returns.std() > 0
        else None
    )
    st.caption(
        f"Mean / standard deviation of trade returns {round(risk,3) if risk is not None else '—'} · not annualized · peak fraction spent {max(r['cost']/r['before_cash'] for r in closed):.2%}"
    )
    stops = db.execute(
        """select e.ticker,e.n,e.price,e.fee,t.side,o.result,t.entry,t.stop from exits e join trades t using(ticker) left join outcomes o using(ticker) where e.account=? and e.reason='Stop-loss'""",
        (s["id"],),
    ).fetchall()
    resolved = [r for r in stops if r["result"] is not None]
    delta = sum(
        r["n"] * (r["price"] - 100 * int((r["side"] == "UP") == bool(r["result"])))
        - r["fee"]
        for r in resolved
    )
    st.write(
        f"{len(stops)} stop fills · {len(resolved)} with outcomes · realized exit proceeds less hold-to-settlement payout {usd(delta) if resolved else '—'}"
    )
    if stops:
        st.caption(
            f"{sum(r['price']<r['entry']*(100-r['stop']) for r in stops)} fills below the target price before fees."
        )
    st.caption(
        "Budget comparisons use the same entries and original starting cash. Exposure, liquidity and costs can reduce fills. This is not a fixed-size portfolio replay."
    )
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Contract": r["ticker"],
                    "Actual budget": usd(r["budget"]),
                    "Starting cash × size": usd(s["initial"] * r["size"] / 100),
                    "Net": usd(r["realized"]),
                }
                for r in closed
            ]
        ),
        hide_index=True,
    )
