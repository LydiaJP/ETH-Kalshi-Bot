import hmac
import os
from pathlib import Path
from dotenv import load_dotenv

import streamlit as st

from src.trading_control import TradingControl
from src.live_order_journal import LiveOrderJournal
from dashboard.live_readiness import render_live_readiness


def render_trading_panel():

    st.subheader("Trading Control Center")

    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    password = os.getenv("BOT_CONTROL_PASSWORD", "")

    if not password:
        st.warning(
            "Trading controls are locked. Administrator password is not configured."
        )
        return

    if not st.session_state.get("trading_control_authenticated", False):
        entered = st.text_input(
            "Administrator password", type="password", key="trading_control_password"
        )

        if st.button("Unlock trading controls"):
            if hmac.compare_digest(entered.encode("utf-8"), password.encode("utf-8")):
                st.session_state["trading_control_authenticated"] = True
                st.rerun()
            else:
                st.error("Incorrect password.")

        return

    if st.button("Lock controls"):
        st.session_state["trading_control_authenticated"] = False
        st.rerun()

    try:
        control = TradingControl()
        state = control.status()

    except Exception as exc:
        st.error(f"Control unavailable: {exc}")
        return

    col1, col2, col3 = st.columns(3)

    col1.metric("Trading mode", state["mode"].upper())

    col2.metric("B5 authorization", "ENABLED" if state["enabled"] else "PAUSED")

    col3.metric("Emergency lock", "ACTIVE" if state["emergency_stop"] else "CLEAR")

    st.caption("Authorization updated: " + state["updated_at"])

    def perform(action, confirmation=""):
        try:
            control.update(action, confirmation)
            st.rerun()
        except Exception as exc:
            st.error(str(exc))

    start, pause, emergency = st.columns(3)

    if start.button(
        "Start trading",
        disabled=(state["enabled"] or state["emergency_stop"]),
        use_container_width=True,
    ):
        perform("START")

    if pause.button(
        "Pause trading", disabled=not state["enabled"], use_container_width=True
    ):
        perform("PAUSE")

    if emergency.button("Emergency stop", use_container_width=True):
        errors = []

        try:
            control.update("EMERGENCY_STOP")
        except Exception as exc:
            errors.append(f"Paper control: {exc}")

        try:
            LiveOrderJournal().halt("DASHBOARD_EMERGENCY_STOP")
        except Exception as exc:
            errors.append(f"Live safety: {exc}")

        if errors:
            for error in errors:
                st.error(error)
        else:
            st.rerun()

    if state["emergency_stop"]:
        st.error("Emergency stop is active. New B5 purchases are blocked.")

        confirmation = st.text_input(
            "Type RESET EMERGENCY to unlock", key="emergency_confirmation"
        )

        if st.button(
            "Reset emergency stop", disabled=confirmation != "RESET EMERGENCY"
        ):
            perform("RESET_EMERGENCY", confirmation)

    st.divider()

    st.markdown("#### Execution mode")

    st.radio(
        "Trading mode",
        ["Paper trading", "Live trading"],
        index=0,
        disabled=True,
        horizontal=True,
    )

    st.info(
        "Live trading remains locked until "
        "external order execution and reconciliation "
        "are validated."
    )

    st.divider()
    render_live_readiness()

    with st.expander("Control activity history"):
        st.dataframe(control.history(), use_container_width=True, hide_index=True)

    st.caption(
        "Controls affect B5 only. "
        "Market monitoring and research remain active. "
        "Authorization does not guarantee service availability."
    )
