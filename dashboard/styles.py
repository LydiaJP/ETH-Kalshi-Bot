import streamlit as st


COLORS = {
    "background": "#0B1120",
    "panel": "#131D2D",
    "border": "#233044",
    "text": "#E2E8F0",
    "muted": "#94A3B8",
    "green": "#2DD4BF",
    "red": "#F87171",
    "gold": "#FBBF24",
    "blue": "#38BDF8",
    "purple": "#A78BFA"
}


def apply_styles():

    st.markdown(
        """
        <style>

        /* ==================================
           GLOBAL THEME
        ================================== */

        :root {
            --terminal-bg: #0B1120;
            --terminal-panel: #131D2D;
            --terminal-border: #233044;
            --terminal-text: #E2E8F0;
            --terminal-muted: #94A3B8;
            --terminal-green: #2DD4BF;
            --terminal-red: #F87171;
            --terminal-gold: #FBBF24;
        }

        .stApp {
            background: var(--terminal-bg);
            color: var(--terminal-text);
        }

        .block-container {
            max-width: 1800px;
            padding-top: 2rem;
            padding-bottom: 2rem;
            padding-left: 2rem;
            padding-right: 2rem;
        }

        h1, h2, h3 {
            letter-spacing: -0.035em;
            font-weight: 650;
        }

        h1 {
            font-size: 2rem !important;
        }

        h2 {
            font-size: 1.4rem !important;
        }

        h3 {
            font-size: 1.1rem !important;
        }

        /* ==================================
           SIDEBAR
        ================================== */

        [data-testid="stSidebar"] {
            background: #0D1525;
            border-right: 1px solid
                var(--terminal-border);
        }

        [data-testid="stSidebar"]
        [data-testid="stRadio"] label {
            padding: 8px 10px;
            border-radius: 8px;
            transition: background 0.15s ease;
        }

        [data-testid="stSidebar"]
        [data-testid="stRadio"] label:hover {
            background: #1B2739;
        }

        /* ==================================
           METRIC CARDS
        ================================== */

        [data-testid="stMetric"] {
            background: var(--terminal-panel);
            border: 1px solid
                var(--terminal-border);
            border-radius: 12px;
            padding: 16px;
            min-height: 105px;
        }

        [data-testid="stMetricLabel"] {
            color: var(--terminal-muted);
        }

        [data-testid="stMetricValue"] {
            font-size: 1.8rem;
            font-weight: 650;
            font-variant-numeric: tabular-nums;
            letter-spacing: -0.04em;
        }

        [data-testid="stMetricDelta"] {
            font-size: 0.85rem;
        }

        /* ==================================
           CONTAINERS
        ================================== */

        [data-testid="stVerticalBlockBorderWrapper"] {
            border-radius: 12px;
        }

        [data-testid="stExpander"] {
            background: var(--terminal-panel);
            border-radius: 10px;
            border-color: var(--terminal-border);
        }

        hr {
            border-color: var(--terminal-border);
            opacity: 0.7;
        }

        /* ==================================
           BUTTONS
        ================================== */

        .stButton > button,
        .stDownloadButton > button {
            background: #162235;
            border: 1px solid
                var(--terminal-border);
            border-radius: 8px;
            color: var(--terminal-text);
            font-weight: 500;
            transition: all 0.15s ease;
        }

        .stButton > button:hover,
        .stDownloadButton > button:hover {
            border-color: var(--terminal-green);
            color: var(--terminal-green);
        }

        /* ==================================
           DATA TABLES
        ================================== */

        [data-testid="stDataFrame"] {
            border-radius: 10px;
            overflow: hidden;
            border: 1px solid
                var(--terminal-border);
        }

        /* ==================================
           CHARTS
        ================================== */

        [data-testid="stPlotlyChart"] {
            border: 1px solid
                var(--terminal-border);
            border-radius: 12px;
            overflow: hidden;
        }

        /* ==================================
           TERMINAL BRAND
        ================================== */

        .terminal-brand {
            display: flex;
            align-items: center;
            gap: 12px;
            padding: 8px 0 20px 0;
        }

        .terminal-logo {
            width: 42px;
            height: 42px;
            border-radius: 12px;
            background: rgba(34, 201, 151, 0.12);
            border: 1px solid
                rgba(34, 201, 151, 0.25);
            display: flex;
            align-items: center;
            justify-content: center;
            color: #2DD4BF;
            font-size: 26px;
        }

        .terminal-name {
            font-size: 18px;
            font-weight: 750;
            letter-spacing: 1px;
        }

        .terminal-version {
            color: #94A3B8;
            font-size: 11px;
            margin-top: 3px;
        }

        /* ==================================
           STATUS INDICATORS
        ================================== */

        .terminal-status {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            padding: 6px 12px;
            border-radius: 20px;
            font-size: 12px;
            font-weight: 600;
            border: 1px solid
                var(--terminal-border);
            background: var(--terminal-panel);
        }

        .status-dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
        }

        .status-online {
            color: #2DD4BF;
        }

        .status-online .status-dot {
            background: #2DD4BF;
            box-shadow: 0 0 8px
                rgba(34, 201, 151, 0.45);
        }

        .status-offline {
            color: #94A3B8;
        }

        .status-offline .status-dot {
            background: #94A3B8;
        }

        /* ==================================
           PROBABILITY PANEL
        ================================== */

        .probability-panel {
            background: var(--terminal-panel);
            border: 1px solid
                var(--terminal-border);
            border-radius: 12px;
            padding: 20px;
            margin-bottom: 12px;
        }

        .probability-header {
            display: flex;
            justify-content: space-between;
            color: var(--terminal-muted);
            font-size: 12px;
            margin-bottom: 16px;
        }

        .probability-values {
            display: flex;
            justify-content: space-between;
            margin-bottom: 14px;
        }

        .probability-yes {
            color: #2DD4BF;
            font-size: 30px;
            font-weight: 650;
        }

        .probability-no {
            color: #F87171;
            font-size: 30px;
            font-weight: 650;
        }

        .probability-track {
            display: flex;
            height: 10px;
            overflow: hidden;
            border-radius: 6px;
            background: #233044;
        }

        .probability-fill-yes {
            background: #2DD4BF;
        }

        .probability-fill-no {
            background: #F87171;
        }

        /* ==================================
           SCROLLBAR
        ================================== */

        ::-webkit-scrollbar {
            width: 7px;
            height: 7px;
        }

        ::-webkit-scrollbar-thumb {
            background: #334155;
            border-radius: 8px;
        }

        ::-webkit-scrollbar-track {
            background: #0B1120;
        }

        </style>
        """,
        unsafe_allow_html=True
    )
