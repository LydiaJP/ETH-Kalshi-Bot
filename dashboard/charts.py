import numpy as np
import pandas as pd
import plotly.graph_objects as go

from plotly.subplots import make_subplots

from dashboard.data_loader import (
    load_candles,
    load_prediction_history,
    load_equity_curve,
    MODEL_COLUMNS
)


# =========================================
# 1. CHART THEME
# =========================================

COLORS = {
    "background": "#0B1120",
    "panel": "#131D2D",
    "grid": "#233044",
    "text": "#D1D5DB",
    "muted": "#94A3B8",
    "green": "#2DD4BF",
    "red": "#F87171",
    "gold": "#FBBF24",
    "blue": "#38BDF8",
    "purple": "#A78BFA",
    "orange": "#FB923C",
    "white": "#E5E7EB"
}

EMA_COLORS = {
    9: COLORS["blue"],
    21: COLORS["purple"],
    50: COLORS["orange"],
    200: COLORS["white"]
}

MODEL_COLORS = {
    "Raw Market": "#94A3B8",
    "Calibrated Market": "#60A5FA",
    "ETH Only": "#FBBF24",
    "Kalshi Only": "#A78BFA",
    "Combined": "#F472B6",
    "Market Correction": "#2DD4BF"
}

ACCOUNT_COLORS = {
    "B1": "#2DD4BF",
    "B2": "#38BDF8",
    "B3": "#A78BFA"
}


def apply_theme(fig, height=450):

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=COLORS["background"],
        plot_bgcolor=COLORS["background"],
        font=dict(
            color=COLORS["text"],
            family="Arial",
            size=12
        ),
        height=height,
        margin=dict(
            l=15,
            r=15,
            t=45,
            b=20
        ),
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="left",
            x=0,
            font=dict(size=10)
        ),
        dragmode="pan",
        uirevision="preserve"
    )

    fig.update_xaxes(
        showgrid=True,
        gridcolor=COLORS["grid"],
        zeroline=False,
        showspikes=True,
        spikemode="across",
        spikecolor=COLORS["muted"],
        spikethickness=1
    )

    fig.update_yaxes(
        showgrid=True,
        gridcolor=COLORS["grid"],
        zeroline=False,
        side="right"
    )

    return fig


def empty_chart(message, height=350):

    fig = go.Figure()

    fig.add_annotation(
        text=message,
        x=0.5,
        y=0.5,
        xref="paper",
        yref="paper",
        showarrow=False,
        font=dict(
            size=14,
            color=COLORS["muted"]
        )
    )

    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)

    return apply_theme(fig, height)


# =========================================
# 2. CHART INDICATORS
# =========================================

def calculate_indicators(dataframe):

    df = dataframe.copy()

    close = df["close"]

    for period in [9, 21, 50, 200]:

        df[f"ema_{period}"] = (
            close.ewm(
                span=period,
                adjust=False,
                min_periods=period
            ).mean()
        )

    # Bollinger Bands

    df["bb_middle"] = (
        close.rolling(20).mean()
    )

    std = close.rolling(20).std(ddof=0)

    df["bb_upper"] = (
        df["bb_middle"] + 2 * std
    )

    df["bb_lower"] = (
        df["bb_middle"] - 2 * std
    )

    # Wilder-style RSI

    change = close.diff()

    gain = change.clip(lower=0)

    loss = -change.clip(upper=0)

    average_gain = gain.ewm(
        alpha=1 / 14,
        adjust=False,
        min_periods=14
    ).mean()

    average_loss = loss.ewm(
        alpha=1 / 14,
        adjust=False,
        min_periods=14
    ).mean()

    rs = average_gain / average_loss.replace(
        0, np.nan
    )

    df["rsi"] = 100 - (100 / (1 + rs))

    df.loc[
        (average_loss == 0)
        & (average_gain > 0),
        "rsi"
    ] = 100

    df.loc[
        (average_loss == 0)
        & (average_gain == 0),
        "rsi"
    ] = 50

    # Prior 20-candle support and resistance.
    # Shift prevents using the current candle
    # to define its own breakout level.

    df["support"] = (
        df["low"]
        .shift(1)
        .rolling(20)
        .min()
    )

    df["resistance"] = (
        df["high"]
        .shift(1)
        .rolling(20)
        .max()
    )

    return df


# =========================================
# 3. MAIN CANDLESTICK CHART
# =========================================

def build_candlestick_chart(
    timeframe=1,
    limit=150,
    show_ema=True,
    show_bollinger=False,
    show_support_resistance=True,
    show_volume=True,
    show_rsi=True,
    strike_price=None,
    contract_start=None,
    contract_end=None
):

    # Load extra history to warm up indicators.

    history = load_candles(
        timeframe=timeframe,
        limit=limit + 1000
    )

    if history.empty:

        return empty_chart(
            "Waiting for ETH candle data."
        )

    df = calculate_indicators(history)

    df = df.tail(limit).copy()

    row_heights = [1.0]
    row_count = 1

    if show_volume:
        row_count += 1
        row_heights.append(0.22)

    if show_rsi:
        row_count += 1
        row_heights.append(0.25)

    fig = make_subplots(
        rows=row_count,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.035,
        row_heights=row_heights
    )

    # ETH candlesticks

    fig.add_trace(
        go.Candlestick(
            x=df["timestamp"],
            open=df["open"],
            high=df["high"],
            low=df["low"],
            close=df["close"],
            name="ETH/USD",
            increasing_line_color=COLORS["green"],
            decreasing_line_color=COLORS["red"],
            increasing_fillcolor=COLORS["green"],
            decreasing_fillcolor=COLORS["red"]
        ),
        row=1,
        col=1
    )

    # EMA overlays

    if show_ema:

        for period, color in EMA_COLORS.items():

            fig.add_trace(
                go.Scatter(
                    x=df["timestamp"],
                    y=df[f"ema_{period}"],
                    mode="lines",
                    name=f"EMA {period}",
                    line=dict(
                        color=color,
                        width=1.3
                    )
                ),
                row=1,
                col=1
            )

    # Bollinger Bands

    if show_bollinger:

        fig.add_trace(
            go.Scatter(
                x=df["timestamp"],
                y=df["bb_upper"],
                mode="lines",
                name="Upper Bollinger",
                line=dict(
                    color=COLORS["purple"],
                    width=1
                )
            ),
            row=1,
            col=1
        )

        fig.add_trace(
            go.Scatter(
                x=df["timestamp"],
                y=df["bb_lower"],
                mode="lines",
                name="Lower Bollinger",
                fill="tonexty",
                fillcolor="rgba(167,139,250,0.08)",
                line=dict(
                    color=COLORS["purple"],
                    width=1
                )
            ),
            row=1,
            col=1
        )

    # Rolling support and resistance

    if show_support_resistance:

        for column, color in [
            ("support", COLORS["green"]),
            ("resistance", COLORS["red"])
        ]:

            fig.add_trace(
                go.Scatter(
                    x=df["timestamp"],
                    y=df[column],
                    mode="lines",
                    name=column.title(),
                    line=dict(
                        color=color,
                        width=1.2,
                        dash="dot",
                        shape="hv"
                    )
                ),
                row=1,
                col=1
            )

    # Contract strike price.
    # Only draw across the actual contract window.

    if (
        strike_price is not None
        and contract_start is not None
        and contract_end is not None
    ):

        start = pd.to_datetime(
            contract_start, utc=True
        )

        end = pd.to_datetime(
            contract_end, utc=True
        )

        strike = float(strike_price)

        if (
            np.isfinite(strike)
            and strike > 0
            and start < end
            and end >= df["timestamp"].iloc[0]
        ):

            fig.add_trace(
                go.Scatter(
                    x=[start, end],
                    y=[strike, strike],
                    mode="lines",
                    name=f"Strike ${strike:,.2f}",
                    line=dict(
                        color=COLORS["gold"],
                        width=1.5,
                        dash="dash"
                    )
                ),
                row=1,
                col=1
            )

    # Latest completed candle price

    latest_close = float(
        df["close"].iloc[-1]
    )

    fig.add_hline(
        y=latest_close,
        line_color=COLORS["blue"],
        line_dash="dot",
        line_width=1,
        annotation_text=f"${latest_close:,.2f}",
        annotation_position="top right",
        row=1,
        col=1
    )

    # Volume

    current_row = 2

    if show_volume:

        volume_colors = np.where(
            df["close"] >= df["open"],
            COLORS["green"],
            COLORS["red"]
        )

        fig.add_trace(
            go.Bar(
                x=df["timestamp"],
                y=df["volume"],
                marker_color=volume_colors,
                opacity=0.65,
                name="Volume",
                showlegend=False
            ),
            row=current_row,
            col=1
        )

        fig.update_yaxes(
            title_text="Volume",
            row=current_row,
            col=1
        )

        current_row += 1

    # RSI

    if show_rsi:

        fig.add_trace(
            go.Scatter(
                x=df["timestamp"],
                y=df["rsi"],
                mode="lines",
                name="RSI 14",
                line=dict(
                    color=COLORS["purple"],
                    width=1.5
                ),
                showlegend=False
            ),
            row=current_row,
            col=1
        )

        fig.add_hrect(
            y0=30,
            y1=70,
            fillcolor="rgba(167,139,250,0.06)",
            line_width=0,
            row=current_row,
            col=1
        )

        for level in [30, 70]:

            fig.add_hline(
                y=level,
                line_dash="dot",
                line_color=COLORS["muted"],
                line_width=1,
                row=current_row,
                col=1
            )

        fig.update_yaxes(
            range=[0, 100],
            title_text="RSI",
            row=current_row,
            col=1
        )

    apply_theme(
        fig,
        height=650 if row_count > 1 else 470
    )

    fig.update_xaxes(
        rangeslider_visible=False
    )

    fig.update_yaxes(
        tickprefix="$",
        tickformat=",.2f",
        row=1,
        col=1
    )

    fig.update_layout(
        uirevision=f"eth-{timeframe}-{limit}"
    )

    return fig


# =========================================
# 4. MODEL PROBABILITY HISTORY
# =========================================

def build_probability_chart(
    ticker=None,
    limit=150,
    models=None
):

    df = load_prediction_history(
        limit=limit
    )

    if ticker is not None and "ticker" in df:

        df = df[df["ticker"] == ticker]

    if df.empty:

        return empty_chart(
            "No prediction history available."
        )

    if models is None:

        models = list(MODEL_COLUMNS)

    fig = go.Figure()

    for model in models:

        column = MODEL_COLUMNS.get(model)

        if column not in df.columns:
            continue

        probability = pd.to_numeric(
            df[column],
            errors="coerce"
        )

        probability = probability.where(
            probability.between(0, 1)
        )

        fig.add_trace(
            go.Scatter(
                x=df["decision_time"],
                y=probability * 100,
                mode="lines+markers",
                name=model,
                line=dict(
                    color=MODEL_COLORS[model],
                    width=(
                        2.5
                        if model == "Market Correction"
                        else 1.2
                    )
                ),
                marker=dict(size=4),
                connectgaps=False,
                hovertemplate=(
                    "%{y:.2f}%<extra>"
                    + model
                    + "</extra>"
                )
            )
        )

    fig.add_hline(
        y=50,
        line_dash="dot",
        line_color=COLORS["muted"],
        annotation_text="Neutral 50%"
    )

    apply_theme(fig, height=370)

    fig.update_yaxes(
        range=[0, 100],
        ticksuffix="%",
        title_text="YES probability"
    )

    fig.update_layout(
        uirevision=f"probability-{ticker}"
    )

    return fig


# =========================================
# 5. PORTFOLIO EQUITY CHART
# =========================================

def build_equity_chart(
    account_ids=None,
    target=100
):

    if account_ids is None:

        account_ids = ["B1", "B2", "B3"]

    fig = go.Figure()

    for account_id in account_ids:

        df = load_equity_curve(account_id)

        if df.empty:
            continue

        fig.add_trace(
            go.Scatter(
                x=df["timestamp"],
                y=df["equity"],
                mode="lines+markers",
                name=account_id,
                line=dict(
                    color=ACCOUNT_COLORS.get(
                        account_id,
                        COLORS["blue"]
                    ),
                    width=2,
                    shape="hv"
                ),
                marker=dict(size=6),
                hovertemplate=(
                    "$%{y:.2f}<extra>"
                    + account_id
                    + "</extra>"
                )
            )
        )

    if not fig.data:

        return empty_chart(
            "No account equity history available."
        )

    apply_theme(fig, height=400)

    fig.update_yaxes(
        tickprefix="$",
        title_text="Realized equity"
    )

    # Avoid compressing the equity chart by
    # showing a distant target on its y-axis.

    fig.add_annotation(
        text=f"Account target: ${target:,.2f}",
        x=1,
        y=1,
        xref="paper",
        yref="paper",
        showarrow=False,
        font=dict(
            color=COLORS["gold"],
            size=11
        )
    )

    return fig


# =========================================
# 6. PORTFOLIO DRAWDOWN
# =========================================

def build_drawdown_chart(account_id="B1"):

    df = load_equity_curve(account_id)

    if df.empty:

        return empty_chart(
            "No drawdown history available."
        )

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=df["timestamp"],
            y=-df["drawdown_pct"],
            mode="lines",
            fill="tozeroy",
            name="Realized drawdown",
            line=dict(
                color=COLORS["red"],
                width=1.5
            ),
            fillcolor="rgba(240,100,116,0.15)"
        )
    )

    apply_theme(fig, height=280)

    fig.update_yaxes(
        ticksuffix="%",
        title_text="Drawdown"
    )

    return fig


# =========================================
# 7. CHART VALIDATION
# =========================================

def self_test():

    print("=" * 65)
    print("DASHBOARD CHART VALIDATION")
    print("=" * 65)

    for timeframe in [1, 3, 5, 15, 30]:

        fig = build_candlestick_chart(
            timeframe=timeframe
        )

        assert any(
            trace.type == "candlestick"
            for trace in fig.data
        )

        fig.to_json()

        print(
            f"PASS | {timeframe}m candlestick chart"
        )

    fig = build_candlestick_chart(
        show_bollinger=True,
        show_ema=True,
        show_support_resistance=True,
        show_volume=True,
        show_rsi=True
    )

    fig.to_json()

    print("PASS | All indicator overlays")

    build_probability_chart().to_json()

    print("PASS | Model probability chart")

    build_equity_chart().to_json()

    print("PASS | Portfolio equity chart")

    for account_id in ["B1", "B2", "B3"]:

        build_drawdown_chart(
            account_id
        ).to_json()

        print(
            f"PASS | {account_id} drawdown chart"
        )

    print("=" * 65)
    print("Chart validation: PASS")
    print("Database access: READ ONLY")


if __name__ == "__main__":

    self_test()
