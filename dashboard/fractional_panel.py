import json
import sqlite3
from pathlib import Path
from datetime import datetime, timezone
from contextlib import closing

import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / "data/live/production_shadow"
STATUS = DIRECTORY / "status.json"
DATABASE = DIRECTORY / "portfolio.db"


def read_status():
    try:
        return json.loads(STATUS.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def query(sql):
    if not DATABASE.exists():
        return pd.DataFrame()

    with closing(
        sqlite3.connect(
            DATABASE.resolve().as_uri() + "?mode=ro",
            uri=True,
            timeout=5,
        )
    ) as connection:
        return pd.read_sql_query(sql, connection)


def render_fractional_panel():
    st.subheader("B6 | Fractional Production Shadow")

    st.caption(
        "Real market data - simulated execution - "
        "no real orders"
    )

    status = read_status()

    if not status:
        st.warning("Waiting for B6 worker.")
        return

    try:
        timestamp = datetime.fromisoformat(
            status["timestamp"].replace("Z", "+00:00")
        )
        age = (
            datetime.now(timezone.utc) - timestamp
        ).total_seconds()
        fresh = 0 <= age <= 15
    except (KeyError, ValueError, TypeError):
        fresh = False

    if fresh:
        st.success(
            f"Worker online | {status.get('status', 'UNKNOWN')}"
        )
    else:
        st.warning("Worker offline or status outdated.")

    if status.get("status") == "BLOCKED":
        st.error(status.get("error", status.get("reason", "Blocked")))

    accounts = query(
        "SELECT * FROM fractional_accounts "
        "WHERE account_id = 'B6'"
    )

    if accounts.empty:
        st.warning("Portfolio not initialized.")
        return

    account = accounts.iloc[0]

    starting = float(account["starting_cash"])
    cash = float(account["available_cash"])
    profit = float(account["realized_profit"])

    positions = query(
        "SELECT * FROM fractional_positions "
        "WHERE account_id = 'B6' "
        "ORDER BY opened_at DESC"
    )

    opened = (
        positions[positions["status"] == "OPEN"]
        if not positions.empty else pd.DataFrame()
    )

    reserved = (
        pd.to_numeric(opened["remaining_cost_basis"]).sum()
        if not opened.empty else 0
    )

    equity = cash + reserved
    roi = profit / starting * 100 if starting else 0

    a, b, c, d = st.columns(4)

    a.metric("Available cash", f"${cash:.4f}")
    b.metric("Equity at cost", f"${equity:.4f}")
    c.metric("Realized profit", f"${profit:.4f}")
    d.metric("Realized ROI", f"{roi:.2f}%")

    st.progress(
        max(0.0, min(equity / 100, 1.0)),
        text=f"${equity:.4f} / $100 milestone",
    )

    portfolio = status.get("portfolio", {})

    a, b, c = st.columns(3)

    a.metric(
        "Daily risk remaining",
        f"${float(portfolio.get('daily_remaining', 0)):.4f}",
    )

    b.metric(
        "Total risk remaining",
        f"${float(portfolio.get('total_remaining', 0)):.4f}",
    )

    c.metric("Open positions", len(opened))

    overview, decisions, history = st.tabs([
        "Performance",
        "AI Decisions",
        "Transactions",
    ])

    ledger = query(
        "SELECT * FROM fractional_ledger "
        "WHERE account_id = 'B6' ORDER BY rowid"
    )

    with overview:
        if not ledger.empty:
            curve = ledger.copy()

            curve["Time"] = pd.to_datetime(
                curve["created_at"], utc=True
            )

            curve["Available cash"] = pd.to_numeric(
                curve["balance_after"]
            )

            curve["Realized equity"] = starting + pd.to_numeric(
                curve["realized_profit"]
            ).cumsum()

            st.line_chart(
                curve.set_index("Time")[
                    ["Available cash", "Realized equity"]
                ]
            )

        st.markdown("#### Active position")

        if opened.empty:
            st.info("No open positions.")
        else:
            st.dataframe(
                opened,
                hide_index=True,
                use_container_width=True,
            )

    with decisions:
        st.write("Contract:", status.get("ticker", "Waiting"))
        st.write("Action:", status.get("action", "WAIT"))
        st.write("Reason:", status.get("reason", "-"))

        if fresh and status.get("diagnostics"):
            rows = []

            for item in status["diagnostics"]:
                rows.append({
                    "Side": item["side"],
                    "Probability": float(item["probability"]),
                    "Live ask": float(item["live_ask"]),
                    "Entry price": float(item["entry_price"]),
                    "Gross edge": float(item["gross_edge"]),
                    "Decision": item.get("decision"),
                    "Reason": item.get("sizing", {}).get("reason"),
                })

            st.dataframe(
                pd.DataFrame(rows),
                hide_index=True,
                use_container_width=True,
            )
        else:
            st.info("Waiting for fresh opportunity diagnostics.")

    with history:
        st.markdown("#### Position history")

        st.dataframe(
            positions,
            hide_index=True,
            use_container_width=True,
        )

        st.markdown("#### Transaction ledger")

        st.dataframe(
            ledger,
            hide_index=True,
            use_container_width=True,
        )

    st.caption(
        "B6 is a simulated portfolio. Equity at cost is not "
        "mark-to-market equity. Real trading remains disabled."
    )
