import hmac
import os
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

import streamlit as st
import yaml

from src.demo_policy import BALANCE_MILESTONE, MAX_ALLOCATION, MIN_EDGE
from src.paper_trader import DEFAULTS, adjust_paper_cash, paper_settings
from src.reliable_io import read_json
from src.trading_control import TradingControl

from src.local_environment import load_local_environment

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "demo_execution"


def money(value):
    return f"${Decimal(value):,.2f}" if value is not None else "—"


def load_status(path):
    try:
        return read_json(path)
    except (OSError, ValueError):
        return {}


def seconds_since(value):
    try:
        return (datetime.now(timezone.utc) - datetime.fromisoformat(value)).total_seconds()
    except (TypeError, ValueError):
        return float("inf")


def realtime_demo_status(status):
    account_age = seconds_since(status.get("account_verified_at"))
    usable = 0 <= account_age <= 45
    capital = status.get("capital", {})
    st.subheader("Kalshi Demo account")
    positions = status.get("positions", [])
    if positions:
        st.warning(f"{len(positions)} demo position(s) remain open.")
        if status.get("positions_reconciled") is False:
            st.caption("Exchange positions shown pending journal reconciliation.")
    elif not usable:
        st.warning("Demo positions and balances await a fresh exchange snapshot.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Starting capital", money(capital.get("opening_capital")))
    c2.metric("Available demo cash", money(status.get("demo_cash")))
    c3.metric("Order reservation", money(status.get("reserved_capital")))
    c4.metric("Estimated equity", money(status.get("estimated_equity")))

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Daily realized P&L (UTC)", money(status.get("daily_pnl")))
    c2.metric("Cumulative realized P&L", money(status.get("realized_pnl")))
    c3.metric("Unrealized at best bid", money(status.get("unrealized_pnl")))
    c4.metric("Total fees", money(status.get("fees")))

    if status.get("demo_cash") is not None:
        st.progress(float(min(Decimal(1), Decimal(status["demo_cash"]) / BALANCE_MILESTONE)),
                    text="Progress toward $100 available demo cash")
    if capital.get("milestone_reached"):
        st.success("$100 verified demo cash milestone reached.")
    if capital and not capital.get("verified"):
        st.warning("Exchange cash differs from the trading and funding ledger. Orders are blocked.")
    if capital:
        opening = Decimal(capital["opening_capital"])
        realized = Decimal(status.get("realized_pnl", "0"))
        growth = f"{realized / opening:.2%}" if opening else "—"
        st.caption(
            f"Trading return on starting capital {growth} · Funding in {money(capital.get('funding_in'))} "
            f"· Funding out {money(capital.get('funding_out'))}"
        )

    st.subheader("Demo positions")
    st.dataframe(positions, hide_index=True)
    st.subheader("Demo trade history")
    st.dataframe(status.get("trade_history", []), hide_index=True)

    with st.expander("Demo performance"):
        win_rate = status.get("win_rate")
        factor = status.get("profit_factor")
        c1, c2, c3 = st.columns(3)
        c1.metric("Win rate", f"{win_rate:.1%}" if win_rate is not None else "—")
        c2.metric("Average win", money(status.get("average_win")))
        c3.metric("Average loss", money(status.get("average_loss")))
        c1, c2, c3 = st.columns(3)
        c1.metric("Closed trades", status.get("closed_trades", 0))
        c2.metric("Profit factor", f"{Decimal(factor):.2f}" if factor is not None else "—")
        c3.metric("Maximum realized drawdown", money(status.get("max_drawdown")))
        if status.get("growth_history"):
            st.line_chart(status["growth_history"], x="date", y="realized_pnl")


def market_monitor(status):
    market = status.get("market", {})
    decision = status.get("ai_decision", {})
    with st.expander("Demo market and AI decision", expanded=True):
        if not market:
            st.caption("Waiting for a compatible demo contract and a fresh prediction.")
        else:
            elapsed = seconds_since(market.get("close_time"))
            seconds_remaining = max(0, int(-elapsed)) if elapsed != float("inf") else 0
            market_age = seconds_since(market.get("book_received_at"))
            prediction_age = seconds_since(market.get("prediction_timestamp"))
            c1, c2, c3 = st.columns(3)
            c1.metric("ETH reference", money(market.get("eth_reference_price")))
            c2.metric("Contract strike", money(market.get("strike")))
            c3.metric("Contract countdown", f"{seconds_remaining // 60}:{seconds_remaining % 60:02}")
            c1, c2, c3 = st.columns(3)
            c1.metric("YES ask", money(market.get("yes_ask")))
            c2.metric("NO ask", money(market.get("no_ask")))
            probability = Decimal(market["yes_probability"])
            c3.metric("YES probability", f"{probability:.1%}")
            st.caption(f"{market['ticker']} · {market.get('model', 'V4')} confidence {max(probability, 1-probability):.1%}")
            if not 0 <= market_age <= 15 or not 0 <= prediction_age <= 30:
                st.caption("Last candidate shown. Demo quote or prediction is stale.")
        if decision:
            st.json(decision)


def render_paper_account(root=ROOT, *, history_only=False):
    status = load_status(root / "data" / "live" / "paper" / "status.json")
    market = load_status(root / "data" / "live" / "research" / "market_status.json")
    if history_only:
        st.subheader("Paper trade history")
        st.dataframe(status.get("history", []), hide_index=True)
        return
    st.subheader("Paper account")
    if not 0 <= seconds_since(status.get("timestamp")) <= 45:
        st.warning("Paper worker status is unavailable or stale.")
    if market and 0 <= seconds_since(market.get("timestamp")) <= 90:
        first, second = st.columns(2)
        first.metric("ETH spot", money(market.get("eth_spot")))
        second.metric("Active ETH contract", market.get("ticker") or "Waiting for rollover")
    cols = st.columns(4)
    for col, name, key in zip(cols, ("Available cash", "Realized P&L", "Unrealized at bid", "Fees"),
                              ("available_cash", "realized_pnl", "unrealized_pnl", "fees")):
        col.metric(name, money(status.get(key)))
    if status.get("status"):
        st.caption(status["status"].replace("_", " "))
    if status.get("net_funding") is not None:
        st.caption(f"Net simulated funding {money(status['net_funding'])}")
    if status.get("milestone_reached"):
        st.success("Paper cash milestone reached.")
    prediction = load_status(root / "data" / "live" / "predictions" / "prediction_status.json")
    from src.prediction_freshness import current_prediction

    if current_prediction(prediction, datetime.now(timezone.utc)):
        probability = Decimal(str(prediction["probability_combined"]))
        st.caption(f"V4 Combined YES {probability:.1%} · Confidence {max(probability, 1-probability):.1%}")
    else:
        st.caption("V4 prediction waiting · " + prediction.get("status", "offline"))
    decision = status.get("decision", {})
    if decision.get("net_edge") is not None:
        st.metric("Estimated net entry edge", f"{Decimal(decision['net_edge']):.2%}")
    with st.expander("Paper risk and latest decision"):
        st.json({"settings": status.get("settings", {}), "daily_losses": status.get("daily_losses"),
                 "cumulative_losses": status.get("cumulative_losses"), "decision": decision})
    st.markdown("**Open Paper position**")
    st.dataframe(status.get("positions", []), hide_index=True)
    st.markdown("**Paper trade history**")
    st.dataframe(status.get("history", []), hide_index=True)


def render_paper_settings(control, state, allowed):
    with (ROOT / "config.yaml").open(encoding="utf-8") as source:
        config = yaml.safe_load(source)
    settings = {**paper_settings(config), **state["paper_overrides"]}
    with st.expander("Paper settings and balance"):
        st.caption("Saving risk settings pauses new entries. Click Start / Resume when ready.")
        with st.form("paper_risk_form"):
            values = {}
            fields = (
                ("max_allocation", "Maximum allocation (%)", 0.01, float(DEFAULTS["max_allocation"] * 100), 100),
                ("minimum_edge", "Minimum net edge (%)", float(MIN_EDGE * 100), 100.0, 100),
                ("stop_loss", "Stop-loss trigger (%)", 0.01, float(DEFAULTS["stop_loss"] * 100), 100),
                ("daily_loss", "Daily loss limit ($)", 0.01, float(DEFAULTS["daily_loss"]), 1),
                ("cumulative_loss", "Cumulative loss limit ($)", 0.01, float(DEFAULTS["cumulative_loss"]), 1),
                ("milestone", "Balance milestone ($)", 0.01, None, 1),
            )
            for key, label, low, high, scale in fields:
                saved = float(Decimal(settings[key]) * scale)
                value = st.number_input(label, min_value=min(low, saved), max_value=high,
                                        value=saved,
                                        step=0.01, format="%.2f", disabled=not allowed)
                values[key] = Decimal(str(value)) / scale
            if st.form_submit_button("Save Paper settings and pause", disabled=not allowed):
                try:
                    control.configure_paper(values, expected_updated_at=state["updated_at"])
                except (ValueError, ArithmeticError, RuntimeError) as error:
                    st.error(str(error))
                else:
                    st.rerun()
        st.caption("Balance adjustments require paused Paper trading and a closed position. Trading P&L and losses stay on the ledger.")
        with st.form("paper_balance_form"):
            target = st.number_input("New available Paper cash ($)", min_value=0.0,
                                     value=None, step=0.01, format="%.2f",
                                     disabled=not allowed or state["enabled"])
            if st.form_submit_button("Update simulated balance", disabled=not allowed or state["enabled"]):
                if target is None:
                    st.error("Enter a target Paper balance.")
                else:
                    try:
                        adjust_paper_cash(control, ROOT / "data/live/paper/ledger.db",
                                          target, state["updated_at"])
                    except (ValueError, ArithmeticError, RuntimeError) as error:
                        st.error(str(error))
                    else:
                        st.success("Paper cash updated. The worker will refresh the displayed balance.")


def render_demo_panel():
    load_local_environment(ROOT)
    control = TradingControl(DATA / "demo_control.db")
    state = control.status()
    status = load_status(DATA / "worker_status.json")
    age = seconds_since(status.get("timestamp"))
    healthy = 0 <= age <= 45
    armed = os.getenv("KALSHI_DEMO_AUTOMATION") == "1"
    mode = state["selected_mode"]
    active = state["enabled"] and state["last_action"] == mode.upper() + "_START"

    st.header("Trading Control")
    c1, c2, c3 = st.columns(3)
    c1.metric("Selected mode", mode.title())
    c2.metric("New entries", "ENABLED" if active and (mode != "demo" or armed) else "PAUSED")
    c3.metric("Live mode", "LOCKED")
    if mode == "demo":
        st.caption(f"Demo worker · {status['status'] if healthy else 'OFFLINE / STALE'}")

    if mode == "demo" and not armed:
        st.info("Demo submission is disabled by the local automation setting.")
    if mode == "demo" and status.get("reason"):
        st.caption(status["reason"].replace("_", " "))
    if state["emergency_stop"]:
        st.error("Emergency Stop is active. New entries and protective orders are paused.")

    expected = os.getenv("BOT_CONTROL_PASSWORD", "")
    password = st.text_input("Control password", type="password", key="demo_control_password")
    allowed = bool(expected) and hmac.compare_digest(password.encode(), expected.encode())
    if not expected:
        st.info("Set the local control password to unlock trading controls.")
    chosen = st.radio("Trading mode", ("Paper", "Demo"), index=int(mode == "demo"),
                      horizontal=True, disabled=not allowed, key="operating_mode")
    if st.button("Apply mode", disabled=not allowed or chosen.lower() == mode):
        control.update("SELECT_" + chosen.upper())
        st.rerun()

    c1, c2, c3 = st.columns(3)
    verified = status.get("capital", {}).get("verified") is True and (
        0 <= seconds_since(status.get("account_verified_at")) <= 45
    )
    start_disabled = (
        not allowed or active or state["emergency_stop"]
        or (mode == "demo" and (not armed or not healthy or not verified or status["status"] == "BLOCKED"))
    )
    if c1.button("Start / Resume", disabled=start_disabled, key="demo_start"):
        control.update(mode.upper() + "_START")
        st.rerun()
    if c2.button("Pause", disabled=not allowed, key="demo_pause"):
        control.update("PAUSE")
        st.rerun()
    if c3.button("Emergency Stop", disabled=not allowed, key="demo_emergency"):
        control.update("EMERGENCY_STOP")
        st.rerun()
    if state["emergency_stop"]:
        confirmation = st.text_input("Type RESET EMERGENCY", key="demo_reset_confirmation")
        if st.button("Reset Emergency Stop", disabled=not allowed or confirmation != "RESET EMERGENCY"):
            control.update("RESET_EMERGENCY", confirmation)
            st.rerun()
    st.caption("Pause keeps protective exits active. Emergency Stop blocks new submissions and reports open positions.")

    if mode == "paper":
        render_paper_settings(control, state, allowed)
        render_paper_account()
        with st.expander("Production readiness"):
            st.info("Production is locked. Optional read-only account sync can run with -ProductionReadOnly.")
            st.caption("No production execution or transfer authorization is available in this build.")
    else:
        with st.expander("Demo risk settings"):
            st.caption("Entries pause after changes. Daily loss $3 · cumulative loss $5 · 50% stop · one position")
            with st.form("demo_risk_form"):
                current = state["demo_risk"]
                allocation = st.number_input(
                    "Maximum allocation (%)", min_value=0.1, max_value=float(MAX_ALLOCATION * 100),
                    value=float(Decimal(current["allocation"]) * 100), step=0.1, disabled=not allowed,
                )
                edge = st.number_input(
                    "Minimum net edge (%)", min_value=float(MIN_EDGE * 100), max_value=100.0,
                    value=float(Decimal(current["minimum_edge"]) * 100), step=0.1, disabled=not allowed,
                )
                if st.form_submit_button("Save limits and pause", disabled=not allowed):
                    control.configure_demo_risk(Decimal(str(allocation)) / 100, Decimal(str(edge)) / 100)
                    st.rerun()

        realtime_demo_status(status)
        market_monitor(status)
        with st.expander("Worker and reconciliation status"):
            st.json({key: status.get(key) for key in (
                "timestamp", "account_verified_at", "status", "reason", "last_order",
                "live_trading_enabled",
            )})
    with st.expander("Control history"):
        st.dataframe(control.history(), hide_index=True)
