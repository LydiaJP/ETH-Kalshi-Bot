import sys

from pathlib import Path

import streamlit as st
import pandas as pd


# =========================================
# 1. PROJECT PATH
# =========================================

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


# =========================================
# 2. DASHBOARD IMPORTS
# =========================================

from dashboard.data_loader import (
    load_accounts,
    load_latest_prediction,
    load_model_probabilities,
    load_bot_status,
    load_system_status,
    load_database_health,
    load_trades,
    load_signals,
    load_execution_attempts,
    bot_is_running
)

from dashboard.charts import (
    build_candlestick_chart,
    build_probability_chart,
    build_equity_chart,
    build_drawdown_chart
)

from dashboard.analytics import (
    load_strategy_analytics, load_daily_performance,
    load_execution_analytics, load_model_quality
)
from dashboard.analytics_charts import (
    build_daily_profit_chart, build_cumulative_profit_chart,
    build_trade_outcome_chart, build_strategy_return_chart,
    build_fee_chart, build_execution_chart, build_rejection_chart,
    build_calibration_chart, build_target_chart
)

from dashboard.model_page import render_model_intelligence
from dashboard.execution_page import render_execution_intelligence
from dashboard.personal_account import render_personal_account
from dashboard.stream_data import load_stream
from dashboard.stream_panel import render_stream_panel
from dashboard.stream_health import render_stream_health
from dashboard.contract_timer import render_stream_timer

from dashboard.styles import apply_styles

from dashboard.components import (
    render_brand,
    render_connection_status,
    render_probability_panel,
    render_account_card
)


# =========================================
# 3. PAGE CONFIGURATION
# =========================================

st.set_page_config(
    page_title="ETH Kalshi Trading Terminal",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

apply_styles()


# =========================================
# 4. SIDEBAR
# =========================================

with st.sidebar:

    render_brand()

    st.caption("NAVIGATION")

    page = st.radio(
        "Navigation",
        [
            "Market Overview",
            "AI Predictions",
            "Trading Signals",
            "Portfolio",
            "Personal Account",
            "Performance Analytics",
            "Model Intelligence",
            "Execution Intelligence",
            "Trade History",
            "System Monitoring"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.caption("DASHBOARD SETTINGS")

    auto_refresh = st.toggle(
        "Automatic refresh",
        value=True
    )

    refresh_seconds = st.selectbox(
        "Refresh interval",
        [2, 5, 10, 30],
        index=1,
        format_func=lambda x: f"{x} seconds"
    )

    if st.button(
        "Refresh now",
        use_container_width=True
    ):

        st.rerun()

    st.divider()

    st.warning("PAPER TRADING ONLY")

    st.caption(
        "Real-money execution disabled."
    )

    st.caption(
        "Database access: Read only"
    )

    st.divider()

    st.caption("SYSTEM INFORMATION")

    st.write("Asset: ETH / USD")
    st.write("Contract: 15 minutes")
    st.write("Model version: V4")
    st.write("Strategy: B")

    st.caption(
        "ETH Terminal · Quantitative Trading System"
    )


# =========================================
# 5. ACCOUNT CARDS
# =========================================

def render_accounts():

    accounts = load_accounts()

    if accounts.empty:

        st.warning("Account data unavailable.")
        return

    columns = st.columns(len(accounts))

    for column, (_, account) in zip(
        columns,
        accounts.iterrows()
    ):

        with column:

            render_account_card(account)


# =========================================
# 6. MARKET OVERVIEW
# =========================================

@st.fragment(run_every=1 if auto_refresh else None)
def render_live_market():
    snapshot = load_stream()
    render_stream_timer(snapshot)
    render_stream_health(snapshot)
    render_stream_panel(snapshot)


def render_market():

    render_live_market()
    st.divider()
    st.subheader("Completed-candle model observation")

    prediction = load_latest_prediction()

    current = prediction.get(
        "is_current", False
    )

    # -------------------------------------
    # Market status
    # -------------------------------------

    if not prediction:

        st.info(
            "Waiting for prediction data. "
            "Historical charts remain available."
        )

    elif current:

        st.caption(
            "Current synchronized observation"
        )

    else:

        st.warning(
            "Displaying the last recorded observation. "
            "This is not a current trading signal."
        )

    if prediction:

        st.caption(
            f"Contract: {prediction.get('ticker', 'Unavailable')}"
        )

    # -------------------------------------
    # Market metrics
    # -------------------------------------

    price = prediction.get("reference_price")

    strike = prediction.get("strike_price")

    remaining = int(
        prediction.get("seconds_remaining", 0)
    )

    age = prediction.get("age_seconds")

    distance = (
        float(price) - float(strike)
        if price is not None and strike is not None
        else None
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "ETH Reference Price",
        f"${price:,.2f}"
        if price is not None
        else "—",
        delta=(
            f"${distance:+,.2f} from strike"
            if distance is not None
            else None
        )
    )

    col2.metric(
        "Contract Strike",
        f"${strike:,.2f}"
        if strike is not None
        else "—"
    )

    col3.metric(
        "Model window remaining",
        (
            f"{remaining // 60:02d}:"
            f"{remaining % 60:02d}"
        )
        if remaining > 0
        else "Expired" if prediction else "—"
    )

    col4.metric(
        "Observation Age",
        f"{age:.1f}s"
        if age is not None
        else "—"
    )

    # -------------------------------------
    # Market Correction probability panel
    # -------------------------------------

    st.subheader("AI Market Outlook")

    render_probability_panel(
        probability=prediction.get(
            "research_yes_probability"
        ),
        current=current
    )

    # -------------------------------------
    # Contract quote information
    # -------------------------------------

    yes_ask = prediction.get("yes_ask")
    no_ask = prediction.get("no_ask")
    spread = prediction.get("spread")

    disagreement = prediction.get(
        "absolute_market_disagreement"
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Observed YES Ask",
        f"{yes_ask * 100:.1f}¢"
        if yes_ask is not None
        else "—"
    )

    c2.metric(
        "Observed NO Ask",
        f"{no_ask * 100:.1f}¢"
        if no_ask is not None
        else "—"
    )

    c3.metric(
        "Observed Spread",
        f"{spread * 100:.1f}¢"
        if spread is not None
        else "—"
    )

    c4.metric(
        "Model Disagreement",
        f"{disagreement * 100:.2f} pp"
        if disagreement is not None
        else "—"
    )

    st.divider()

    # -------------------------------------
    # Interactive candlestick chart
    # -------------------------------------

    st.subheader("ETH / USD Price Action")

    col1, col2 = st.columns([2, 1])

    timeframe = col1.radio(
        "Timeframe",
        [1, 3, 5, 15, 30],
        format_func=lambda x: f"{x}m",
        horizontal=True,
        key="market_timeframe"
    )

    candle_count = col2.selectbox(
        "Visible candles",
        [50, 100, 150, 250, 500],
        index=2,
        key="market_candle_count"
    )

    with st.expander(
        "Chart Indicators",
        expanded=True
    ):

        c1, c2, c3, c4, c5 = st.columns(5)

        show_ema = c1.checkbox(
            "EMA",
            value=True,
            key="indicator_ema"
        )

        show_bollinger = c2.checkbox(
            "Bollinger Bands",
            value=False,
            key="indicator_bollinger"
        )

        show_sr = c3.checkbox(
            "Support / Resistance",
            value=True,
            key="indicator_sr"
        )

        show_volume = c4.checkbox(
            "Volume",
            value=True,
            key="indicator_volume"
        )

        show_rsi = c5.checkbox(
            "RSI",
            value=True,
            key="indicator_rsi"
        )

    chart = build_candlestick_chart(
        timeframe=timeframe,
        limit=candle_count,
        show_ema=show_ema,
        show_bollinger=show_bollinger,
        show_support_resistance=show_sr,
        show_volume=show_volume,
        show_rsi=show_rsi,
        strike_price=(
            strike if current else None
        ),
        contract_start=prediction.get(
            "contract_start"
        ),
        contract_end=prediction.get(
            "contract_end"
        )
    )

    st.plotly_chart(
        chart,
        use_container_width=True,
        key="eth_candlestick_chart",
        config={
            "scrollZoom": True,
            "displaylogo": False
        }
    )

    st.caption(
        "Coinbase completed candles · UTC · "
        "Indicators are for visualization."
    )

    st.divider()

    # -------------------------------------
    # Probability history
    # -------------------------------------

    st.subheader("Contract Probability History")

    st.plotly_chart(
        build_probability_chart(
            ticker=prediction.get("ticker")
        ),
        use_container_width=True,
        key="market_probability_chart",
        config={
            "displaylogo": False
        }
    )

    st.divider()

    # -------------------------------------
    # Account overview
    # -------------------------------------

    st.subheader("Paper Trading Portfolio")

    render_accounts()


# =========================================
# 7. AI PREDICTIONS PAGE
# =========================================

def render_predictions():

    st.header("AI Prediction Engine")

    prediction = load_latest_prediction()

    if not prediction:

        st.info("Waiting for prediction data.")
        return

    current = prediction.get(
        "is_current", False
    )

    if not current:

        st.warning(
            "Last recorded probabilities — "
            "not a current prediction."
        )

    st.caption(
        f"Contract: {prediction.get('ticker', '—')}"
    )

    render_probability_panel(
        probability=prediction.get(
            "research_yes_probability"
        ),
        current=current
    )

    # -------------------------------------
    # Model metrics
    # -------------------------------------

    confidence = prediction.get(
        "directional_confidence"
    )

    correction = prediction.get(
        "market_correction"
    )

    inference = prediction.get(
        "prediction_seconds"
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Estimated Direction",
        prediction.get(
            "predicted_outcome", "—"
        )
    )

    col2.metric(
        "Directional Confidence",
        f"{confidence:.2%}"
        if confidence is not None
        else "—"
    )

    col3.metric(
        "Market Correction",
        f"{correction * 100:+.2f} pp"
        if correction is not None
        else "—"
    )

    col4.metric(
        "Inference Time",
        f"{inference * 1000:.1f} ms"
        if inference is not None
        else "—"
    )

    st.divider()

    # -------------------------------------
    # Model comparison
    # -------------------------------------

    st.subheader("Model Probability Comparison")

    models = load_model_probabilities()

    if models.empty:

        st.info("No model probabilities available.")

    else:

        st.dataframe(
            models,
            hide_index=True,
            use_container_width=True,
            column_config={
                "YES":
                    st.column_config.ProgressColumn(
                        "YES Probability",
                        min_value=0,
                        max_value=1,
                        format="percent"
                    ),
                "NO":
                    st.column_config.ProgressColumn(
                        "NO Probability",
                        min_value=0,
                        max_value=1,
                        format="percent"
                    ),
                "Confidence":
                    st.column_config.NumberColumn(
                        "Confidence",
                        format="percent"
                    )
            }
        )

    st.caption(
        "Raw Market is the selected benchmark. "
        "Market Correction is the experimental "
        "paper trading model."
    )

    # -------------------------------------
    # Model voting
    # -------------------------------------

    st.subheader("Model Agreement")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "YES Votes",
        prediction.get("model_yes_votes", "—")
    )

    c2.metric(
        "NO Votes",
        prediction.get("model_no_votes", "—")
    )

    model_std = prediction.get(
        "model_probability_std"
    )

    c3.metric(
        "Probability Dispersion",
        f"{model_std * 100:.2f} pp"
        if model_std is not None
        else "—"
    )

    st.divider()

    # -------------------------------------
    # Interactive probability history
    # -------------------------------------

    st.subheader("Model Probability History")

    model_names = [
        "Raw Market",
        "Calibrated Market",
        "ETH Only",
        "Kalshi Only",
        "Combined",
        "Market Correction"
    ]

    selected_models = st.multiselect(
        "Models to display",
        model_names,
        default=[
            "Raw Market",
            "Market Correction"
        ],
        key="prediction_models"
    )

    current_contract_only = st.checkbox(
        "Current recorded contract only",
        value=True,
        key="prediction_contract_filter"
    )

    if selected_models:

        st.plotly_chart(
            build_probability_chart(
                ticker=(
                    prediction.get("ticker")
                    if current_contract_only
                    else None
                ),
                models=selected_models
            ),
            use_container_width=True,
            key="ai_probability_history",
            config={
                "displaylogo": False
            }
        )

    else:

        st.info(
            "Select at least one model."
        )

    st.divider()

    # -------------------------------------
    # Prediction validation
    # -------------------------------------

    st.subheader("Prediction Diagnostics")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Missing Features",
        prediction.get("missing_features", "—")
    )

    c2.metric(
        "Historical Parity",
        "PASS"
        if prediction.get(
            "prediction_parity_passed"
        ) is True
        else "Unverified"
    )

    feature_time = prediction.get(
        "feature_processing_seconds"
    )

    c3.metric(
        "Feature Processing",
        f"{feature_time:.2f}s"
        if feature_time is not None
        else "—"
    )

    with st.expander("Raw Prediction Record"):

        st.json(prediction)


# =========================================
# 8. TRADING SIGNALS PAGE
# =========================================

def render_signals():

    st.header("Trading Signals")

    st.caption(
        "Recorded strategy qualifications "
        "and paper execution decisions."
    )

    signals = load_signals()

    attempts = load_execution_attempts()

    pending = (
        int(
            (signals["status"] == "PENDING").sum()
        )
        if not signals.empty
        else 0
    )

    approved = (
        int(
            (attempts["approved"] == 1).sum()
        )
        if not attempts.empty
        else 0
    )

    rejected = (
        int(
            (attempts["approved"] == 0).sum()
        )
        if not attempts.empty
        else 0
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Recent Signals",
        len(signals)
    )

    c2.metric(
        "Pending in Recent Signals",
        pending
    )

    c3.metric(
        "Recent Approved Attempts",
        approved
    )

    c4.metric(
        "Recent Rejected Attempts",
        rejected
    )

    st.caption(
        "Showing up to 200 signals and "
        "300 execution attempts."
    )

    st.divider()

    # -------------------------------------
    # Strategy configuration
    # -------------------------------------

    st.subheader("Strategy B Requirements")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Minimum Probability",
        "50%"
    )

    c2.metric(
        "Minimum Net Edge",
        "10 pp"
    )

    c3.metric(
        "Simulated Slippage",
        "1¢"
    )

    c4.metric(
        "Execution Delay",
        "1 minute"
    )

    st.caption(
        "Configured research strategy. "
        "Final execution also requires "
        "account risk and liquidity checks."
    )

    st.divider()

    # -------------------------------------
    # Recorded signals
    # -------------------------------------

    st.subheader("Recorded Signals")

    if signals.empty:

        st.info(
            "No qualifying signals recorded yet. "
            "The bot will wait for an eligible "
            "opportunity."
        )

    else:

        signal_filter = st.selectbox(
            "Signal status",
            [
                "All",
                "PENDING",
                "PROCESSED",
                "EXPIRED"
            ],
            key="signal_status_filter"
        )

        visible_signals = signals.copy()

        if signal_filter != "All":

            visible_signals = visible_signals[
                visible_signals["status"]
                == signal_filter
            ]

        visible_signals = visible_signals.drop(
            columns=["payload"],
            errors="ignore"
        )

        st.dataframe(
            visible_signals,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Export Signals",
            data=visible_signals.to_csv(
                index=False
            ),
            file_name="paper_signals.csv",
            mime="text/csv",
            key="export_signals"
        )

    st.divider()

    # -------------------------------------
    # Execution attempts
    # -------------------------------------

    st.subheader("Execution Attempts")

    if attempts.empty:

        st.info(
            "No execution attempts recorded yet."
        )

    else:

        account_filter = st.selectbox(
            "Execution account",
            ["All", "B1", "B2", "B3"],
            key="execution_account_filter"
        )

        decision_filter = st.selectbox(
            "Execution decision",
            ["All", "Approved", "Rejected"],
            key="execution_decision_filter"
        )

        visible_attempts = attempts.copy()

        if account_filter != "All":

            visible_attempts = visible_attempts[
                visible_attempts["account_id"]
                == account_filter
            ]

        if decision_filter != "All":

            value = (
                1 if decision_filter == "Approved"
                else 0
            )

            visible_attempts = visible_attempts[
                visible_attempts["approved"]
                == value
            ]

        visible_attempts = visible_attempts.drop(
            columns=["payload"],
            errors="ignore"
        )

        st.dataframe(
            visible_attempts,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Export Execution Attempts",
            data=visible_attempts.to_csv(
                index=False
            ),
            file_name="execution_attempts.csv",
            mime="text/csv",
            key="export_execution_attempts"
        )


# =========================================
# 9. PORTFOLIO PAGE
# =========================================

def render_portfolio():

    st.header("Paper Trading Portfolio")

    st.caption(
        "Three independent simulated accounts "
        "using the same experimental signal strategy."
    )

    render_accounts()

    st.divider()

    # -------------------------------------
    # Equity history
    # -------------------------------------

    st.subheader("Account Equity History")

    selected_accounts = st.multiselect(
        "Compare accounts",
        ["B1", "B2", "B3"],
        default=["B1", "B2", "B3"],
        key="portfolio_accounts"
    )

    if selected_accounts:

        accounts = load_accounts()

        target = (
            float(accounts["target_balance"].iloc[0])
            if not accounts.empty
            else 100
        )

        st.plotly_chart(
            build_equity_chart(
                account_ids=selected_accounts,
                target=target
            ),
            use_container_width=True,
            key="portfolio_equity_chart",
            config={
                "displaylogo": False
            }
        )

    else:

        st.info(
            "Select at least one account."
        )

    st.caption(
        "Realized equity includes settled profit "
        "and loss. It is not mark-to-market equity."
    )

    st.divider()

    # -------------------------------------
    # Drawdown
    # -------------------------------------

    st.subheader("Account Drawdown")

    drawdown_account = st.selectbox(
        "Select account",
        ["B1", "B2", "B3"],
        key="drawdown_account"
    )

    st.plotly_chart(
        build_drawdown_chart(
            drawdown_account
        ),
        use_container_width=True,
        key="portfolio_drawdown_chart",
        config={
            "displaylogo": False
        }
    )

    st.divider()

    # -------------------------------------
    # Account statistics
    # -------------------------------------

    st.subheader("Strategy Comparison")

    accounts = load_accounts()

    if not accounts.empty:

        statistics = accounts[
            [
                "account_id",
                "strategy_name",
                "starting_balance",
                "available_cash",
                "reserved_capital",
                "equity_at_cost",
                "realized_profit",
                "return_pct",
                "settled_trades",
                "open_positions",
                "wins",
                "losses",
                "win_rate",
                "total_fees"
            ]
        ]

        st.dataframe(
            statistics,
            use_container_width=True,
            hide_index=True,
            column_config={
                "account_id": "Account",
                "strategy_name": "Strategy",
                "starting_balance":
                    st.column_config.NumberColumn(
                        "Starting Balance",
                        format="$%.2f"
                    ),
                "available_cash":
                    st.column_config.NumberColumn(
                        "Available Cash",
                        format="$%.2f"
                    ),
                "reserved_capital":
                    st.column_config.NumberColumn(
                        "Reserved Capital",
                        format="$%.2f"
                    ),
                "equity_at_cost":
                    st.column_config.NumberColumn(
                        "Equity at Cost",
                        format="$%.2f"
                    ),
                "realized_profit":
                    st.column_config.NumberColumn(
                        "Realized P&L",
                        format="$%.2f"
                    ),
                "return_pct":
                    st.column_config.NumberColumn(
                        "Return",
                        format="%.2f%%"
                    ),
                "win_rate":
                    st.column_config.NumberColumn(
                        "Win Rate",
                        format="percent"
                    ),
                "total_fees":
                    st.column_config.NumberColumn(
                        "Total Fees",
                        format="$%.2f"
                    )
            }
        )

        st.download_button(
            "Export Portfolio Statistics",
            data=statistics.to_csv(index=False),
            file_name="portfolio_statistics.csv",
            mime="text/csv",
            key="export_portfolio"
        )

    st.divider()

    # -------------------------------------
    # Open positions
    # -------------------------------------

    st.subheader("Open Paper Positions")

    positions = load_trades(status="OPEN")

    if positions.empty:

        st.info(
            "No open paper positions."
        )

    else:

        columns = [
            "account_id",
            "ticker",
            "side",
            "quantity",
            "entry_price",
            "cost",
            "expected_edge",
            "opened_at",
            "contract_end"
        ]

        visible_columns = [
            column
            for column in columns
            if column in positions.columns
        ]

        st.dataframe(
            positions[visible_columns],
            use_container_width=True,
            hide_index=True
        )


# =========================================
# 10. TRADE HISTORY PAGE
# =========================================

def render_trade_history():

    st.header("Trade History")

    st.caption(
        "Simulated purchases, positions "
        "and official settlement results."
    )

    # -------------------------------------
    # Trade filters
    # -------------------------------------

    c1, c2 = st.columns(2)

    account = c1.selectbox(
        "Account",
        ["All", "B1", "B2", "B3"],
        key="history_account"
    )

    status = c2.selectbox(
        "Position status",
        ["All", "OPEN", "SETTLED"],
        key="history_status"
    )

    trades = load_trades(
        account_id=(
            None
            if account == "All"
            else account
        ),
        status=(
            None
            if status == "All"
            else status
        )
    )

    if trades.empty:

        st.info(
            "No matching trades recorded."
        )

        return

    # -------------------------------------
    # Trade summary
    # -------------------------------------

    settled = trades[
        trades["status"] == "SETTLED"
    ]

    wins = (
        int((settled["profit"] > 0).sum())
        if not settled.empty
        else 0
    )

    win_rate = (
        wins / len(settled)
        if len(settled) > 0
        else None
    )

    profit = (
        float(settled["profit"].sum())
        if not settled.empty
        else 0.0
    )

    fees = float(
        trades["fee"].sum()
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Matching Trades",
        len(trades)
    )

    c2.metric(
        "Win Rate",
        f"{win_rate:.2%}"
        if win_rate is not None
        else "—"
    )

    c3.metric(
        "Realized P&L",
        f"${profit:+.2f}"
    )

    c4.metric(
        "Total Fees",
        f"${fees:.2f}"
    )

    st.divider()

    # -------------------------------------
    # Trade history table
    # -------------------------------------

    visible_columns = [
        "trade_id",
        "account_id",
        "ticker",
        "side",
        "quantity",
        "probability",
        "entry_price",
        "fee",
        "cost",
        "expected_edge",
        "status",
        "outcome",
        "payout",
        "profit",
        "opened_at",
        "settled_at"
    ]

    visible = trades[
        [
            column
            for column in visible_columns
            if column in trades.columns
        ]
    ]

    st.dataframe(
        visible,
        hide_index=True,
        use_container_width=True,
        column_config={
            "probability":
                st.column_config.NumberColumn(
                    "Probability",
                    format="percent"
                ),
            "expected_edge":
                st.column_config.NumberColumn(
                    "Expected Edge",
                    format="percent"
                ),
            "entry_price":
                st.column_config.NumberColumn(
                    "Entry Price",
                    format="$%.4f"
                ),
            "fee":
                st.column_config.NumberColumn(
                    "Fee",
                    format="$%.2f"
                ),
            "cost":
                st.column_config.NumberColumn(
                    "Cost",
                    format="$%.2f"
                ),
            "payout":
                st.column_config.NumberColumn(
                    "Payout",
                    format="$%.2f"
                ),
            "profit":
                st.column_config.NumberColumn(
                    "Profit",
                    format="$%.2f"
                )
        }
    )

    st.download_button(
        "Export Trade History",
        data=visible.to_csv(index=False),
        file_name="paper_trades.csv",
        mime="text/csv",
        key="export_trades"
    )


# =========================================
# 11. SYSTEM MONITORING PAGE
# =========================================

def render_system():

    st.header("System Monitoring")

    status = load_bot_status()

    if not status:

        st.warning(
            "Coordinator status unavailable."
        )

    # -------------------------------------
    # Coordinator status
    # -------------------------------------

    render_connection_status(
        bot_is_running()
    )

    st.caption(
        f"Last status update: "
        f"{status.get('timestamp', 'Unavailable')}"
    )

    uptime = status.get("uptime_seconds", 0)

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Reported Session Uptime",
        f"{uptime / 60:.1f} min"
    )

    c2.metric(
        "Total Cycles",
        status.get("cycles", 0)
    )

    c3.metric(
        "Successful Cycles",
        status.get("successful_cycles", 0)
    )

    c4.metric(
        "Failed Cycles",
        status.get("failed_cycles", 0)
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Predictions",
        status.get(
            "predictions_generated", 0
        )
    )

    c2.metric(
        "Signals Created",
        status.get("signals_created", 0)
    )

    c3.metric(
        "Positions Opened",
        status.get("positions_opened", 0)
    )

    c4.metric(
        "Positions Settled",
        status.get("positions_settled", 0)
    )

    if status.get("error"):

        st.error(
            str(status["error"])
        )

    st.divider()

    # -------------------------------------
    # Component health
    # -------------------------------------

    st.subheader("System Components")

    components = load_system_status()

    st.dataframe(
        components,
        hide_index=True,
        use_container_width=True,
        column_config={
            "Age (seconds)":
                st.column_config.NumberColumn(
                    "Status Age",
                    format="%.1f s"
                )
        }
    )

    st.caption(
        "Readiness reflects the last reported "
        "component status. Check timestamp age "
        "before treating a component as current."
    )

    st.divider()

    # -------------------------------------
    # Database integrity
    # -------------------------------------

    st.subheader("Database Health")

    health = load_database_health()

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "SQLite Integrity",
        "PASS"
        if health["integrity"] == "ok"
        else "FAIL"
    )

    c2.metric(
        "Foreign Key Errors",
        health["foreign_key_errors"]
    )

    c3.metric(
        "Financial Reconciliation",
        "PASS"
        if health["reconciliation"]
        else "FAIL"
    )

    if health["passed"]:

        st.success(
            "Database health and financial "
            "reconciliation passed."
        )

    else:

        st.error(
            "Database health check failed."
        )

    st.divider()

    # -------------------------------------
    # Safety settings
    # -------------------------------------

    st.subheader("Safety Configuration")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Reported Trading Mode",
        str(
            status.get("mode", "Unverified")
        ).upper()
    )

    live_enabled = status.get(
        "live_trading_enabled"
    )

    c2.metric(
        "Reported Live Trading",
        "DISABLED"
        if live_enabled is False
        else "ENABLED"
        if live_enabled is True
        else "Unverified"
    )

    c3.metric(
        "Dashboard Database",
        "READ ONLY"
    )

    if live_enabled is True:

        st.error(
            "Unexpected live trading status."
        )

    with st.expander("Raw Database Health"):

        st.json(health)

    with st.expander("Raw Coordinator Status"):

        st.json(status)


# =========================================
# 12. MAIN DASHBOARD
# =========================================

def render_analytics():
    st.header("Performance Analytics")
    st.caption("All recorded paper trading history · independent simulated accounts · UTC")
    strategies = load_strategy_analytics()
    if strategies.empty:
        st.info("No account data available.")
        return
    daily = load_daily_performance()
    attempts, reasons = load_execution_analytics()
    quality = load_model_quality()
    selected = st.selectbox("Strategy detail", strategies.account_id.tolist(),
                            key="analytics_account")
    r = strategies.loc[strategies.account_id.eq(selected)].iloc[0]

    def fmt(value, pattern):
        return "—" if pd.isna(value) else format(value, pattern)

    st.subheader(f"{selected} — {r.strategy}")
    metrics = [
        ("Realized equity", r.realized_equity, "$", ",.2f", ""),
        ("Net profit", r.net_profit, "$", "+.2f", ""),
        ("Return", r.return_pct, "", "+.2f", "%"),
        ("Settled trades", r.settled_trades, "", ".0f", ""),
        ("Win rate", r.win_rate, "", ".1%", ""),
        ("Profit factor", r.profit_factor, "", ".2f", ""),
        ("Expectancy / trade", r.expectancy, "$", "+.2f", ""),
        ("Max realized drawdown", r.max_drawdown_pct, "", ".2f", "%"),
        ("Average win", r.average_win, "$", ".2f", ""),
        ("Average loss (magnitude)", r.average_loss, "$", ".2f", ""),
        ("Longest win streak", r.longest_win_streak, "", ".0f", ""),
        ("Longest loss streak", r.longest_loss_streak, "", ".0f", ""),
        ("Recovery factor", r.recovery_factor, "", ".2f", ""),
        ("Current exposure", r.exposure_pct, "", ".2f", "%"),
        ("Total fees", r.total_fees, "$", ".2f", ""),
        ("Remaining to target", r.remaining_to_target, "$", ".2f", ""),
    ]
    for offset in range(0, len(metrics), 4):
        for col, (label, value, prefix, pattern, suffix) in zip(st.columns(4), metrics[offset:offset+4]):
            col.metric(label, "—" if pd.isna(value) else prefix + fmt(value, pattern) + suffix)
    st.progress(max(0.0, min(1.0, float(r.target_progress))))
    st.caption("Progress = realized equity / target, not probability of reaching target. Undefined ratios display —.")
    if not r.settled_trades:
        st.info("No settled trades for this strategy yet. Performance statistics will populate after settlement.")

    def chart(fig, key):
        st.plotly_chart(fig, use_container_width=True, key="analytics_" + key,
                        config={"displaylogo": False})

    st.divider()
    st.subheader("Strategy comparison — all accounts")
    left, right = st.columns(2)
    with left:
        chart(build_strategy_return_chart(strategies), "returns")
    with right:
        chart(build_target_chart(strategies), "target")
    st.dataframe(strategies, hide_index=True, use_container_width=True,
                 column_config={"win_rate": st.column_config.NumberColumn("Win rate", format="percent"),
                                "target_progress": st.column_config.NumberColumn("Target progress", format="percent")})
    st.download_button("Export strategy analytics", strategies.to_csv(index=False),
                       "strategy_analytics.csv", "text/csv", key="analytics_export_strategies")
    st.divider()
    st.subheader("Profit and loss — all accounts")
    chart(build_daily_profit_chart(daily), "daily")
    chart(build_cumulative_profit_chart(daily), "cumulative")
    st.download_button("Export daily performance", daily.to_csv(index=False),
                       "daily_performance.csv", "text/csv", key="analytics_export_daily")
    left, right = st.columns(2)
    with left:
        st.subheader(f"Trade outcomes — {selected}")
        chart(build_trade_outcome_chart(selected, strategies), "outcomes")
    with right:
        st.subheader("Fees — all accounts")
        chart(build_fee_chart(strategies), "fees")
    st.caption("Realized profit already includes fees. Drawdown excludes unrealized price movements.")
    st.divider()
    st.subheader("Execution analysis — all accounts")
    chart(build_execution_chart(attempts), "execution")
    chart(build_rejection_chart(reasons), "rejections")
    st.dataframe(attempts, hide_index=True, use_container_width=True,
                 column_config={"approval_rate": st.column_config.NumberColumn("Approval rate", format="percent")})
    st.caption("Approval rate is based on recorded execution attempts, not all model predictions.")
    st.download_button("Export execution summary", attempts.to_csv(index=False),
                       "execution_summary.csv", "text/csv", key="analytics_export_execution")
    st.divider()
    st.subheader("Model calibration — unique settled traded contracts")
    c1, c2 = st.columns(2)
    c1.metric("Unique contracts", quality["sample_size"])
    c2.metric("Brier score (lower is better)", fmt(quality["brier_score"], ".4f"))
    chart(build_calibration_chart(quality), "calibration")
    st.caption("Executed and settled contracts only, deduplicated across accounts. This selected sample does not measure accuracy across all predictions or establish future profitability.")
    st.dataframe(quality["calibration"], hide_index=True, use_container_width=True)
    st.download_button("Export calibration", quality["calibration"].to_csv(index=False),
                       "calibration.csv", "text/csv", key="analytics_export_calibration")


@st.fragment(
    run_every=(
        refresh_seconds
        if auto_refresh
        else None
    )
)
def render_dashboard():

    try:

        # Main terminal heading

        left, right = st.columns([3, 1])

        with left:

            st.title("ETH Kalshi Trading Terminal")

            st.caption(
                "Quantitative Trading System · "
                "V4 · Paper Trading"
            )

        with right:

            render_connection_status(
                bot_is_running()
            )

        st.divider()

        # Navigation routing

        if page == "Market Overview":

            render_market()

        elif page == "AI Predictions":

            render_predictions()

        elif page == "Trading Signals":

            render_signals()

        elif page == "Portfolio":

            render_portfolio()

        elif page == "Personal Account":

            render_personal_account()

        elif page == "Performance Analytics":

            render_analytics()

        elif page == "Model Intelligence":

            render_model_intelligence()

        elif page == "Execution Intelligence":

            render_execution_intelligence()

        elif page == "Trade History":

            render_trade_history()

        elif page == "System Monitoring":

            render_system()

        # Footer

        st.divider()

        st.caption(
            "ETH Terminal V4 · "
            "Simulated trading environment · "
            "No real-money orders · "
            "Experimental research system"
        )

    except Exception as error:

        st.error(
            f"Dashboard data error: {error}"
        )

        with st.expander(
            "Technical Error Details"
        ):

            st.exception(error)


# =========================================
# 13. START APPLICATION
# =========================================

render_dashboard()

