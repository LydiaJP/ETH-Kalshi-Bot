import json
import sqlite3

from contextlib import contextmanager
from pathlib import Path

import pandas as pd
import yaml

from src.prediction_freshness import current_prediction


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
LIVE = DATA / "live"

MONEY_SCALE = 100_000_000
TIMEFRAMES = [1, 3, 5, 15, 30]

MODEL_COLUMNS = {
    "Raw Market": "probability_raw_market",
    "Calibrated Market": "probability_calibrated_market",
    "ETH Only": "probability_eth_only",
    "Kalshi Only": "probability_kalshi_only",
    "Combined": "probability_combined",
    "Market Correction": "probability_market_correction",
}


# =========================================
# 1. CONFIGURATION
# =========================================


def load_config():

    with open(ROOT / "config.yaml", "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def database_path():

    config = load_config()

    return ROOT / config["database"]["path"]


def utc_now():

    return pd.Timestamp.now(tz="UTC")


# =========================================
# 2. SAFE FILE READERS
# =========================================


def read_json(path):

    path = Path(path)

    if not path.exists():
        return {}

    try:
        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)

    except (OSError, json.JSONDecodeError):
        return {}


def read_csv(path):

    path = Path(path)

    if not path.exists():
        return pd.DataFrame()

    try:
        return pd.read_csv(path)

    except (OSError, pd.errors.EmptyDataError, pd.errors.ParserError):
        return pd.DataFrame()


def timestamp_age(value):

    if not value:
        return None

    try:
        timestamp = pd.Timestamp(value)

        if timestamp.tzinfo is None:
            return None

        age = (utc_now() - timestamp).total_seconds()

        return age if age >= 0 else None

    except (ValueError, TypeError):
        return None


# =========================================
# 3. READ-ONLY DATABASE CONNECTION
# =========================================


@contextmanager
def connect_database(path=None):

    path = Path(path or database_path()).resolve()

    if not path.exists():
        raise FileNotFoundError(f"Trading database not found: {path}")

    connection = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=5)

    connection.row_factory = sqlite3.Row

    connection.execute("PRAGMA query_only = ON")

    connection.execute("PRAGMA busy_timeout = 5000")

    try:
        yield connection

    finally:
        connection.close()


def portfolio_query(sql, params=()):
    frames = []
    for label, path in [
        ("B1-B3", database_path()),
        ("B4", DATA / "adaptive_ai.db"),
        ("B5", DATA / "capital_ai.db"),
    ]:
        if not path.exists():
            continue
        with connect_database(path) as connection:
            frame = pd.read_sql_query(sql, connection, params=params)
        frame["portfolio_source"] = label
        frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def query(sql, params=()):

    with connect_database() as connection:
        return pd.read_sql_query(sql, connection, params=params)


# =========================================
# 4. BOT AND COMPONENT STATUS
# =========================================


def load_bot_status():

    return read_json(LIVE / "bot" / "bot_status.json")


def load_system_status():

    paths = {
        "Coordinator": LIVE / "bot" / "bot_status.json",
        "ETH Candle Buffer": LIVE / "candles" / "buffer_status.json",
        "Kalshi Market Buffer": LIVE / "kalshi" / "buffer_status.json",
        "Feature Engineering": LIVE / "features" / "feature_status.json",
        "Prediction Engine": LIVE / "predictions" / "prediction_status.json",
        "Paper Execution": LIVE / "paper" / "status.json",
        "Public Market Monitor": LIVE / "research" / "market_status.json",
    }

    rows = []

    for name, path in paths.items():
        status = read_json(path)

        age = timestamp_age(status.get("timestamp"))

        rows.append(
            {
                "Component": name,
                "Status": status.get(
                    "status", "READY" if status.get("ready") is True else "UNAVAILABLE"
                ),
                "Ready": status.get("ready", False),
                "Age (seconds)": (round(age, 1) if age is not None else None),
                "File available": path.exists(),
            }
        )

    return pd.DataFrame(rows)


def bot_is_running():

    status = load_bot_status()

    age = timestamp_age(status.get("timestamp"))

    return (
        status.get("running") is True
        and status.get("status") == "RUNNING"
        and age is not None
        and age <= 30
    )


# =========================================
# 5. LIVE PREDICTIONS
# =========================================


def load_latest_prediction():

    prediction = read_json(LIVE / "predictions" / "latest_prediction.json")

    if not prediction:
        return {}

    age = timestamp_age(prediction.get("decision_time"))

    prediction["age_seconds"] = age

    try:
        end = pd.Timestamp(prediction["contract_end"])

        prediction["seconds_remaining"] = max(0, (end - utc_now()).total_seconds())

    except (KeyError, ValueError, TypeError):
        prediction["seconds_remaining"] = 0

    status = read_json(LIVE / "predictions" / "prediction_status.json") or {}
    prediction["is_current"] = bool(
        bot_is_running() and status.get("ready") is True
        and all(status.get(key) == prediction.get(key) for key in ("ticker", "decision_time", "timestamp"))
        and current_prediction(prediction, utc_now())
    )

    return prediction


def load_prediction_history(limit=500):

    dataframe = read_csv(LIVE / "predictions" / "prediction_history.csv")

    if dataframe.empty:
        return dataframe

    if "decision_time" not in dataframe.columns:
        return pd.DataFrame()

    dataframe["decision_time"] = pd.to_datetime(
        dataframe["decision_time"], utc=True, errors="coerce"
    )

    dataframe = dataframe.dropna(subset=["decision_time"])

    if "ticker" in dataframe.columns:
        dataframe = dataframe.drop_duplicates(
            subset=["ticker", "decision_time"], keep="last"
        )

    return dataframe.sort_values("decision_time").tail(limit).reset_index(drop=True)


def load_model_probabilities():

    prediction = load_latest_prediction()

    rows = []

    for name, column in MODEL_COLUMNS.items():
        probability = prediction.get(column)

        if probability is None:
            continue

        try:
            probability = float(probability)

        except (TypeError, ValueError):
            continue

        if not 0 <= probability <= 1:
            continue

        rows.append(
            {
                "Model": name,
                "YES": probability,
                "NO": 1 - probability,
                "Confidence": max(probability, 1 - probability),
                "Direction": ("YES" if probability >= 0.5 else "NO"),
            }
        )

    return pd.DataFrame(rows)


# =========================================
# 6. ETH CANDLESTICK DATA
# =========================================


def load_candles(timeframe=1, limit=250):

    if timeframe not in TIMEFRAMES:
        raise ValueError("Unsupported candle timeframe.")

    dataframe = read_csv(LIVE / "candles" / f"ETH_{timeframe}m.csv")

    if dataframe.empty:
        return dataframe

    dataframe.columns = [str(column).strip().lower() for column in dataframe.columns]

    time_column = next(
        (
            column
            for column in ["timestamp", "time", "datetime", "date", "unnamed: 0"]
            if column in dataframe.columns
        ),
        None,
    )

    if time_column is None:
        return pd.DataFrame()

    dataframe = dataframe.rename(columns={time_column: "timestamp"})

    required = ["timestamp", "open", "high", "low", "close", "volume"]

    if not set(required).issubset(dataframe.columns):
        return pd.DataFrame()

    dataframe["timestamp"] = pd.to_datetime(
        dataframe["timestamp"], utc=True, errors="coerce"
    )

    for column in required[1:]:
        dataframe[column] = pd.to_numeric(dataframe[column], errors="coerce")

    dataframe = (
        dataframe.dropna(subset=required)
        .drop_duplicates(subset=["timestamp"], keep="last")
        .sort_values("timestamp")
    )

    dataframe = dataframe[
        (dataframe["timestamp"] + pd.Timedelta(minutes=timeframe)) <= utc_now()
    ]

    return dataframe[required].tail(limit).reset_index(drop=True)


def load_kalshi_candles():

    dataframe = read_csv(LIVE / "kalshi" / "latest_candles.csv")

    if not dataframe.empty and "timestamp" in dataframe.columns:
        dataframe["timestamp"] = pd.to_datetime(
            dataframe["timestamp"], utc=True, errors="coerce"
        )

    return dataframe


# =========================================
# 7. ACCOUNT PERFORMANCE
# =========================================


def load_early_exits():

    columns = [
        "trade_id",
        "account_id",
        "ticker",
        "side",
        "quantity",
        "exit_price",
        "gross_units",
        "exit_fee_units",
        "net_units",
        "profit_units",
        "expected_hold_value",
        "exit_edge",
        "reason",
        "exited_at",
    ]

    path = DATA / "capital_ai.db"

    if not path.exists():
        return pd.DataFrame(columns=columns)

    with connect_database(path) as connection:
        exists = connection.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type = 'table' AND name = 'early_exits'"
        ).fetchone()

        if exists is None:
            return pd.DataFrame(columns=columns)

        exits = pd.read_sql_query(
            "SELECT "
            + ", ".join(columns)
            + " FROM early_exits ORDER BY exited_at DESC",
            connection,
        )

    return exits


def load_accounts():

    accounts = portfolio_query("""
        SELECT
            a.account_id,
            a.strategy_name,
            a.sizing,
            a.starting_units,
            a.cash_units,

            COALESCE(SUM(
                CASE
                    WHEN t.status = 'OPEN'
                    THEN t.cost_units
                    ELSE 0
                END
            ), 0) AS reserved_units,

            COALESCE(SUM(
                CASE
                    WHEN t.status = 'SETTLED'
                    THEN t.profit_units
                    ELSE 0
                END
            ), 0) AS profit_units,

            SUM(
                CASE
                    WHEN t.status = 'SETTLED'
                    THEN 1 ELSE 0
                END
            ) AS settled_trades,

            SUM(
                CASE
                    WHEN t.status = 'OPEN'
                    THEN 1 ELSE 0
                END
            ) AS open_positions,

            SUM(
                CASE
                    WHEN t.status = 'SETTLED'
                    AND t.profit_units > 0
                    THEN 1 ELSE 0
                END
            ) AS wins,

            SUM(
                CASE
                    WHEN t.status = 'SETTLED'
                    AND t.profit_units < 0
                    THEN 1 ELSE 0
                END
            ) AS losses,

            COALESCE(SUM(
                t.fee_units
            ), 0) AS fee_units

        FROM accounts a

        LEFT JOIN trades t
            ON a.account_id = t.account_id

        GROUP BY a.account_id

        ORDER BY a.account_id
    """)

    if accounts.empty:
        return accounts

    accounts["starting_balance"] = accounts["starting_units"] / MONEY_SCALE

    accounts["available_cash"] = accounts["cash_units"] / MONEY_SCALE

    accounts["reserved_capital"] = accounts["reserved_units"] / MONEY_SCALE

    accounts["realized_profit"] = accounts["profit_units"] / MONEY_SCALE

    accounts["entry_fees"] = accounts["fee_units"] / MONEY_SCALE

    accounts["exit_fees"] = 0.0
    accounts["early_exits"] = 0
    accounts["early_exit_profit"] = 0.0

    exits = load_early_exits()

    for account_id, group in exits.groupby("account_id"):
        mask = accounts["account_id"].eq(account_id)

        accounts.loc[mask, "exit_fees"] = group["exit_fee_units"].sum() / MONEY_SCALE

        accounts.loc[mask, "early_exits"] = len(group)

        accounts.loc[mask, "early_exit_profit"] = (
            group["profit_units"].sum() / MONEY_SCALE
        )

    accounts["total_fees"] = accounts["entry_fees"] + accounts["exit_fees"]

    accounts["equity_at_cost"] = (
        accounts["available_cash"] + accounts["reserved_capital"]
    )

    accounts["return_pct"] = (
        accounts["realized_profit"] / accounts["starting_balance"] * 100
    )

    accounts["win_rate"] = accounts["wins"] / accounts["settled_trades"].replace(0, 1)

    target = load_config()["account"]["target_balance"]

    accounts["target_balance"] = target

    accounts["target_progress"] = (accounts["equity_at_cost"] / target).clip(0, 1)

    return accounts


# =========================================
# 8. TRADES AND SIGNALS
# =========================================


def load_trades(account_id=None, status=None):

    sql = """
        SELECT *
        FROM trades
        WHERE 1 = 1
    """

    params = []

    if account_id is not None:
        sql += " AND account_id = ?"
        params.append(account_id)

    if status is not None:
        sql += " AND status = ?"
        params.append(status)

    sql += " ORDER BY opened_at DESC"

    dataframe = portfolio_query(sql, params)

    for column in ["fee", "cost", "payout", "profit"]:
        source = f"{column}_units"

        if source in dataframe.columns:
            dataframe[column] = dataframe[source] / MONEY_SCALE

    dataframe["entry_fee"] = dataframe["fee"]
    dataframe["exit_fee"] = 0.0
    dataframe["closure_type"] = "OPEN"

    dataframe.loc[dataframe["status"].eq("SETTLED"), "closure_type"] = (
        "OFFICIAL_SETTLEMENT"
    )

    dataframe.loc[dataframe["outcome"].eq("EARLY_EXIT"), "closure_type"] = "EARLY_EXIT"

    exits = load_early_exits()

    if not exits.empty:
        for row in exits.to_dict("records"):
            mask = dataframe["account_id"].eq(row["account_id"]) & dataframe[
                "trade_id"
            ].eq(row["trade_id"])

            dataframe.loc[mask, "exit_fee"] = row["exit_fee_units"] / MONEY_SCALE

    dataframe["fee"] = dataframe["entry_fee"] + dataframe["exit_fee"]

    opened = pd.to_datetime(
        dataframe["opened_at"], utc=True, errors="coerce", format="mixed"
    )

    closed = pd.to_datetime(
        dataframe["settled_at"], utc=True, errors="coerce", format="mixed"
    )

    dataframe["holding_seconds"] = (closed - opened).dt.total_seconds()

    return dataframe


def load_signals(limit=200):

    return portfolio_query(
        """
        SELECT *
        FROM signals
        ORDER BY signal_time DESC
        LIMIT ?
    """,
        (limit,),
    )


def load_execution_attempts(limit=300):

    return portfolio_query(
        """
        SELECT
            e.*,
            s.ticker,
            s.side

        FROM execution_attempts e

        JOIN signals s
            ON e.signal_id = s.signal_id

        ORDER BY e.attempted_at DESC

        LIMIT ?
    """,
        (limit,),
    )


def load_events(limit=200):

    return portfolio_query(
        """
        SELECT *
        FROM events
        ORDER BY event_id DESC
        LIMIT ?
    """,
        (limit,),
    )


# =========================================
# 9. REALIZED EQUITY CURVE
# =========================================


def load_equity_curve(account_id):

    account = portfolio_query(
        """
        SELECT starting_units, created_at
        FROM accounts
        WHERE account_id = ?
    """,
        (account_id,),
    )

    if account.empty:
        return pd.DataFrame()

    starting_balance = account.iloc[0]["starting_units"] / MONEY_SCALE

    trades = portfolio_query(
        """
        SELECT
            trade_id,
            settled_at,
            profit_units

        FROM trades

        WHERE account_id = ?
          AND status = 'SETTLED'

        ORDER BY settled_at, trade_id
    """,
        (account_id,),
    )

    initial = pd.DataFrame(
        [
            {
                "timestamp": pd.to_datetime(account.iloc[0]["created_at"], utc=True),
                "equity": starting_balance,
                "profit": 0.0,
            }
        ]
    )

    if trades.empty:
        curve = initial

    else:
        trades["timestamp"] = pd.to_datetime(trades["settled_at"], utc=True)

        trades["profit"] = trades["profit_units"] / MONEY_SCALE

        trades["equity"] = starting_balance + trades["profit"].cumsum()

        curve = pd.concat(
            [initial, trades[["timestamp", "equity", "profit"]]], ignore_index=True
        )

    curve["peak"] = curve["equity"].cummax()

    curve["drawdown"] = curve["peak"] - curve["equity"]

    curve["drawdown_pct"] = curve["drawdown"] / curve["peak"] * 100

    return curve


# =========================================
# 10. DATABASE HEALTH
# =========================================


def load_database_health():

    with connect_database() as connection:
        integrity = connection.execute("PRAGMA quick_check").fetchone()[0]

        foreign_key_errors = len(
            connection.execute("PRAGMA foreign_key_check").fetchall()
        )

        rows = connection.execute("""
            SELECT
                a.account_id,
                a.cash_units,

                COALESCE((
                    SELECT SUM(l.amount_units)
                    FROM ledger l
                    WHERE l.account_id = a.account_id
                ), 0) AS ledger_units,

                a.starting_units
                + COALESCE((
                    SELECT SUM(t.profit_units)
                    FROM trades t
                    WHERE t.account_id = a.account_id
                      AND t.status = 'SETTLED'
                ), 0)
                - COALESCE((
                    SELECT SUM(t.cost_units)
                    FROM trades t
                    WHERE t.account_id = a.account_id
                      AND t.status = 'OPEN'
                ), 0) AS expected_units

            FROM accounts a
        """).fetchall()

    reconciliation = all(
        row["cash_units"] == row["ledger_units"] == row["expected_units"]
        for row in rows
    )

    return {
        "integrity": integrity,
        "foreign_key_errors": foreign_key_errors,
        "reconciliation": reconciliation,
        "passed": (
            integrity == "ok"
            and foreign_key_errors == 0
            and bool(rows)
            and reconciliation
        ),
        "read_only": True,
    }


# =========================================
# 11. VALIDATION
# =========================================


def self_test():

    print("=" * 65)
    print("DASHBOARD DATA INTEGRATION")
    print("=" * 65)

    accounts = load_accounts()

    print("\nPAPER ACCOUNTS")

    print(
        accounts[
            [
                "account_id",
                "available_cash",
                "equity_at_cost",
                "realized_profit",
                "settled_trades",
            ]
        ].to_string(index=False)
    )

    print("\nCANDLESTICK DATA")

    for timeframe in TIMEFRAMES:
        candles = load_candles(timeframe)

        print(f"{timeframe}m: {len(candles)} candles loaded")

    prediction = load_latest_prediction()

    print("\nPREDICTION DATA")
    print(f"Available: {bool(prediction)}")
    print(f"Ticker: {prediction.get('ticker')}")
    print(f"Current: {prediction.get('is_current')}")
    print(f"Age: {prediction.get('age_seconds')}")

    models = load_model_probabilities()

    print(f"Models loaded: {len(models)}")

    print("\nDATABASE RECORDS")
    print(f"Trades: {len(load_trades())}")
    print(f"Signals: {len(load_signals())}")
    print(f"Execution attempts: {len(load_execution_attempts())}")

    print("\nSYSTEM COMPONENTS")

    print(load_system_status().to_string(index=False))

    health = load_database_health()

    print("\nDATABASE HEALTH")

    print(json.dumps(health, indent=2))

    assert set(accounts["account_id"]) == {"B1", "B2", "B3", "B4", "B5"}
    assert health["passed"]

    for timeframe in TIMEFRAMES:
        assert not load_candles(timeframe).empty, f"No valid {timeframe}m candles."

    assert len(models) == 6

    print("\nDashboard data integration: PASS")
    print("Database access: READ ONLY")
    print("Real-money trading: DISABLED")


if __name__ == "__main__":
    self_test()
