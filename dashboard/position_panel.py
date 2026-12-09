"""Read-only intelligent position management dashboard."""

import streamlit as st

from dashboard.data_loader import (
    load_accounts,
    load_trades,
    load_early_exits,
    MONEY_SCALE,
)


def render_position_panel():

    st.subheader("Intelligent Position Management")

    st.caption("B5 Capital-Aware AI · Autonomous paper position management")

    accounts = load_accounts()

    account = accounts.loc[accounts["account_id"].eq("B5")]

    if account.empty:
        st.info("Waiting for B5 initialization.")
        return

    account = account.iloc[0]

    trades = load_trades(account_id="B5")
    exits = load_early_exits()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Available Capital", f"${account['available_cash']:.2f}")

    c2.metric("Open Positions", int(account["open_positions"]))

    c3.metric("Early Exits", int(account["early_exits"]))

    c4.metric("Early Exit Profit", f"${account['early_exit_profit']:+.2f}")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Purchase Fees", f"${account['entry_fees']:.2f}")

    c2.metric("Selling Fees", f"${account['exit_fees']:.2f}")

    c3.metric("Total Fees", f"${account['total_fees']:.2f}")

    official = trades.loc[trades["closure_type"].eq("OFFICIAL_SETTLEMENT")]

    c4.metric("Official Settlements", len(official))

    st.divider()

    open_positions = trades.loc[trades["status"].eq("OPEN")]

    st.markdown("#### Active positions")

    if open_positions.empty:
        st.info(
            "No open positions. The AI is monitoring "
            "the market for qualifying opportunities."
        )

    else:
        columns = [
            "ticker",
            "side",
            "quantity",
            "entry_price",
            "cost",
            "probability",
            "opened_at",
            "contract_end",
        ]

        st.dataframe(open_positions[columns], hide_index=True, use_container_width=True)

    st.markdown("#### Intelligent exit history")

    if exits.empty:
        st.info(
            "No early exits recorded yet. B5 can "
            "close qualifying positions before expiration."
        )

        return

    history = exits.copy()

    history["Net Proceeds"] = history["net_units"] / MONEY_SCALE

    history["Selling Fee"] = history["exit_fee_units"] / MONEY_SCALE

    history["Realized Profit"] = history["profit_units"] / MONEY_SCALE

    history["Exit Edge"] = history["exit_edge"] * 100

    history = history.merge(
        trades[["account_id", "trade_id", "holding_seconds"]],
        on=["account_id", "trade_id"],
        how="left",
    )

    history["Holding Minutes"] = history["holding_seconds"] / 60

    st.dataframe(
        history[
            [
                "ticker",
                "side",
                "quantity",
                "exit_price",
                "Net Proceeds",
                "Selling Fee",
                "Realized Profit",
                "Exit Edge",
                "Holding Minutes",
                "reason",
                "exited_at",
            ]
        ],
        hide_index=True,
        use_container_width=True,
    )

    st.caption(
        "Exit edge measures the estimated advantage "
        "of selling rather than holding. Actual exit "
        "effectiveness requires comparison with the "
        "contract's eventual official settlement."
    )
