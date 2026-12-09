import math
from pathlib import Path

import pandas as pd
import streamlit as st
import plotly.express as px

from dashboard.data_loader import (
    read_json,
    timestamp_age,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PORTFOLIOS = DATA / "realtime_portfolios"


def number(value, default=0.0):
    try:
        result = float(value)
        return result if math.isfinite(result) else default
    except (ValueError, TypeError):
        return default


def render_realtime_research():
    st.header("V5 | Research & Capital Growth")

    st.caption(
        "Real-time prediction research · Fractional portfolios "
        "· Automatic compounding"
    )

    st.warning(
        "Research only. Real-money execution is disabled. "
        "Profitability has not been verified."
    )

    status = read_json(PORTFOLIOS / "status.json")
    forecast = read_json(PORTFOLIOS / "growth_forecast.json")

    if not isinstance(status, dict) or not status:
        st.info("Waiting for V5 portfolio data.")
        return

    portfolios = status.get("portfolios", [])
    age = timestamp_age(status.get("timestamp"))

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("V5 Portfolios", len(portfolios))
    c2.metric("Closed Trades", status.get("closed_trades", 0))
    c3.metric("Open Positions", status.get("open_positions", 0))
    c4.metric(
        "Accounting",
        "PASS" if status.get("all_reconciled") is True
        else "UNVERIFIED",
    )

    st.caption(
        f"Worker status: {status.get('status', 'Unknown')} | "
        f"Snapshot age: {age:.1f}s"
        if age is not None
        else "Snapshot timestamp unavailable."
    )

    if (
        age is None
        or age > 30
        or status.get("status") == "STOPPED"
    ):
        st.warning("Portfolio snapshot is not currently live.")

    if not portfolios:
        return

    df = pd.DataFrame(portfolios)

    numeric_columns = [
        "starting_balance",
        "available_cash",
        "reserved_capital",
        "equity_at_cost",
        "realized_profit",
        "return_pct",
        "closed_trades",
        "open_positions",
        "win_rate",
    ]

    for column in numeric_columns:
        if column in df.columns:
            df[column] = pd.to_numeric(
                df[column], errors="coerce"
            )

    df["model"] = df["account_id"].apply(
        lambda x: x.split(":")[1]
    )

    df["capital_group"] = df["starting_balance"].apply(
        lambda x: f"${x:.4f}"
    )

    tabs = st.tabs([
        "AI Leaderboard",
        "Compounded Portfolios",
        "Capital Growth",
        "Strategy Qualification",
        "Diagnostics",
    ])

    with tabs[0]:
        st.subheader("Forward Performance Leaderboard")

        capital = st.selectbox(
            "Starting capital",
            sorted(df["starting_balance"].unique()),
            format_func=lambda x: f"${x:.4f}",
            key="v5_leaderboard_capital",
        )

        group = df[
            df["starting_balance"] == capital
        ].copy()

        group = group.sort_values(
            "return_pct", ascending=False
        )

        if group["closed_trades"].sum() == 0:
            st.info(
                "No completed trades. No winning strategy "
                "can be established yet."
            )

        fig = px.bar(
            group,
            x="model",
            y="return_pct",
            color="return_pct",
            color_continuous_scale=[
                "#F87171",
                "#94A3B8",
                "#2DD4BF",
            ],
            color_continuous_midpoint=0,
            labels={
                "model": "Prediction Model",
                "return_pct": "Return (%)",
            },
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0B1120",
            plot_bgcolor="#131D2D",
            coloraxis_showscale=False,
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
            key="v5_returns",
        )

        st.dataframe(
            group[[
                "model",
                "equity_at_cost",
                "realized_profit",
                "return_pct",
                "closed_trades",
                "win_rate",
            ]],
            hide_index=True,
            use_container_width=True,
            column_config={
                "win_rate": st.column_config.NumberColumn(
                    "Win Rate", format="percent"
                ),
            },
        )

    with tabs[1]:
        st.subheader("Independent Simulated Portfolios")

        st.caption(
            "Each portfolio represents an alternative strategy. "
            "Balances must not be added together."
        )

        st.dataframe(
            df[[
                "account_id",
                "starting_balance",
                "available_cash",
                "reserved_capital",
                "equity_at_cost",
                "realized_profit",
                "return_pct",
                "closed_trades",
                "open_positions",
                "reconciled",
            ]],
            hide_index=True,
            use_container_width=True,
        )

        st.download_button(
            "Export V5 Portfolio Statistics",
            df.to_csv(index=False),
            "v5_portfolios.csv",
            "text/csv",
        )

    with tabs[2]:
        st.subheader("Automatic Capital Growth")

        account = st.selectbox(
            "Select portfolio",
            df["account_id"].tolist(),
            key="v5_growth_account",
        )

        row = df[df["account_id"] == account].iloc[0]

        cash = number(row["available_cash"])
        equity = number(row["equity_at_cost"])
        starting = number(row["starting_balance"])

        c1, c2, c3 = st.columns(3)

        c1.metric("Starting Capital", f"${starting:.4f}")
        c2.metric("Current Equity at Cost", f"${equity:.4f}")
        c3.metric("Available Cash", f"${cash:.4f}")

        st.divider()

        for milestone in [100, 250, 500, 1000]:
            progress = max(
                0.0, min(1.0, equity / milestone)
            )

            st.write(f"**${milestone:,} milestone**")
            st.progress(progress)

            st.caption(
                f"{progress:.2%} reached · "
                f"${max(0, milestone - equity):,.2f} remaining"
            )

        st.divider()

        st.subheader("Illustrative Compounding Limits")

        limits = pd.DataFrame([
            {
                "Allocation": f"{fraction:.0%}",
                "Cash-based ceiling": cash * fraction,
            }
            for fraction in [0.02, 0.05, 0.08, 0.10]
        ])

        st.dataframe(
            limits,
            hide_index=True,
            use_container_width=True,
            column_config={
                "Cash-based ceiling":
                    st.column_config.NumberColumn(
                        format="$%.4f"
                    ),
            },
        )

        st.caption(
            "These are illustrative allocation ceilings, "
            "not authorized order sizes. Actual sizing also "
            "depends on fees, liquidity, edge and loss limits."
        )

        st.write("Automatic compounding: Enabled")
        st.write("Stop at $100: No")

        if forecast:
            with st.expander("Growth Forecast Report"):
                st.json(forecast)

    with tabs[3]:
        st.subheader("Strategy Qualification")

        st.error("Real-money strategy approval: NOT ESTABLISHED")

        checks = pd.DataFrame([
            {
                "Requirement": "Historical optimization",
                "Status": "Completed",
            },
            {
                "Requirement": "Historical profitability screening",
                "Status": "Not passed",
            },
            {
                "Requirement": "Execution-cost stress screening",
                "Status": "Not passed",
            },
            {
                "Requirement": "Independent forward profitability",
                "Status": "Not verified",
            },
            {
                "Requirement": "Actual production execution",
                "Status": "Not verified",
            },
            {
                "Requirement": "Live trading authorization",
                "Status": "Disabled",
            },
        ])

        st.dataframe(
            checks,
            hide_index=True,
            use_container_width=True,
        )

        st.caption(
            "A high win rate or profitable historical period "
            "does not establish a sustainable trading edge."
        )

    with tabs[4]:
        st.subheader("V5 Diagnostics")

        st.json({
            "portfolio_count": len(portfolios),
            "snapshot_age_seconds": age,
            "status": status.get("status"),
            "error": status.get("error"),
            "all_reconciled": status.get("all_reconciled"),
            "profitability_verified":
                status.get("profitability_verified"),
            "live_trading_enabled":
                status.get("live_trading_enabled"),
            "order_placed": status.get("order_placed"),
        })

        with st.expander("Raw Portfolio Snapshot"):
            st.json(status)