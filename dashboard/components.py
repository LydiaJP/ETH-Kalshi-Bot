import math

import streamlit as st


def render_brand():

    st.markdown(
        """
        <div class="terminal-brand">
            <div class="terminal-logo">Ξ</div>
            <div>
                <div class="terminal-name">
                    ETH TERMINAL
                </div>
                <div class="terminal-version">
                    QUANTITATIVE SYSTEM · V4
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )


def render_connection_status(running):

    css_class = (
        "status-online"
        if running
        else "status-offline"
    )

    label = (
        "Coordinator online"
        if running
        else "Coordinator stopped or stale"
    )

    st.markdown(
        f"""
        <div class="terminal-status {css_class}">
            <span class="status-dot"></span>
            {label}
        </div>
        """,
        unsafe_allow_html=True
    )


def render_probability_panel(
    probability,
    current=False
):

    try:
        yes = float(probability)

    except (TypeError, ValueError):
        st.info("Probability unavailable.")
        return

    if not math.isfinite(yes) or not 0 <= yes <= 1:
        st.warning("Invalid probability.")
        return

    no = 1 - yes

    label = (
        "CURRENT OBSERVATION"
        if current
        else "LAST RECORDED · STALE"
    )

    html = f"""
<div class="probability-panel">
<div class="probability-header">
<span>MARKET CORRECTION</span>
<span>{label}</span>
</div>
<div class="probability-values">
<div>
<div>YES OUTCOME</div>
<div class="probability-yes">{yes:.2%}</div>
</div>
<div style="text-align:right;">
<div>NO OUTCOME</div>
<div class="probability-no">{no:.2%}</div>
</div>
</div>
<div class="probability-track">
<div class="probability-fill-yes"
style="width:{yes * 100:.4f}%;"></div>
<div class="probability-fill-no"
style="width:{no * 100:.4f}%;"></div>
</div>
</div>
"""

    st.html(html)

    st.caption(
        "Experimental model estimates — "
        "not guaranteed outcome probabilities."
    )


def render_account_card(account):

    with st.container(border=True):

        st.caption(
            f"{account['account_id']} · "
            f"{account['strategy_name']}"
        )

        st.metric(
            "Equity at cost",
            f"${account['equity_at_cost']:.2f}",
            f"{account['return_pct']:+.2f}%"
        )

        left, right = st.columns(2)

        left.caption("Available cash")

        left.write(
            f"${account['available_cash']:.2f}"
        )

        right.caption("Realized P&L")

        right.write(
            f"${account['realized_profit']:+.2f}"
        )

        st.progress(
            float(account["target_progress"])
        )

        st.caption(
            f"Target: ${account['target_balance']:.2f}"
        )

        left, right = st.columns(2)

        left.caption("Settled trades")

        left.write(
            int(account["settled_trades"])
        )

        right.caption("Win rate")

        if account["settled_trades"] > 0:

            right.write(
                f"{account['win_rate']:.1%}"
            )

        else:

            right.write("—")
