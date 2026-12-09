"""
Adaptive AI and Capital-Aware AI.

B4: Original adaptive paper portfolio.
B5: Actual-capital paper portfolio with dynamic sizing.

Both portfolios operate independently.
No real-money orders are submitted.
"""

import argparse
import json
import time

from pathlib import Path
from decimal import Decimal
from tempfile import TemporaryDirectory

import pandas as pd

from src.risk_engine import RiskEngine
from src.trading_database import TradingDatabase
from src.stream_execution import read_book, StreamUnavailable
from src.kalshi_client import KalshiClient


# =========================================================
# CONFIGURATION
# =========================================================

# POSITION MANAGER INTEGRATION

POSITION_MANAGER = None


def get_position_manager():

    global POSITION_MANAGER

    if POSITION_MANAGER is None:
        from src.position_manager import PositionManager

        POSITION_MANAGER = PositionManager()

    return POSITION_MANAGER


PREDICTION_PATH = Path("data/live/predictions/latest_prediction.json")

CYCLE_INTERVAL = 2


# =========================================================
# ADAPTIVE RISK ENGINE
# =========================================================


class AdaptiveRisk(RiskEngine):
    MODEL = "Combined AI"

    MINIMUM_EDGE = 0.075

    STRATEGIES = {"B4": {"name": "Adaptive AI", "sizing": "adaptive"}}

    def get_budget(self, balance, probability, price, sizing, daily_remaining):

        unit = price + self.calculate_fee(1, price)

        if unit >= 1:
            return 0.0

        return max(
            0.0,
            min(
                balance,
                self.max_trade,
                daily_remaining,
                balance - self.minimum_balance,
                balance * 0.10,
                balance * 0.25 * max(0.0, (probability - unit) / (1 - unit)),
            ),
        )

    def adapt(self, prediction):

        return dict(
            prediction,
            research_model=self.MODEL,
            probability_market_correction=(prediction["probability_combined"]),
        )

    def evaluate_execution(self, signal, quote, account, strategy_id, now=None):

        try:
            p = self.adapt(quote["prediction"])

            now = self.utc_now() if now is None else self.parse_time(now)

            # ---------------------------------------------
            # Validate refreshed prediction
            # ---------------------------------------------

            error = self.validate_prediction(p, now)

            if error:
                return self.reject(error)

            if p["ticker"] != signal["ticker"] or self.parse_time(
                p["decision_time"]
            ) != self.parse_time(signal["execution_time"]):
                return self.reject("REFRESHED_PREDICTION_MISMATCH")

            if self.parse_time(p["contract_end"]) != self.parse_time(
                signal["contract_end"]
            ):
                return self.reject("CONTRACT_END_MISMATCH")

            # ---------------------------------------------
            # Validate WebSocket freshness
            # ---------------------------------------------

            age = (now - self.parse_time(quote["received_at"])).total_seconds()

            if not 0 <= age <= 2:
                return self.reject("STALE_STREAM_BOOK")

            # ---------------------------------------------
            # Refresh directional probability
            # ---------------------------------------------

            refreshed = float(p["probability_combined"])

            if signal["side"] == "NO":
                refreshed = 1 - refreshed

            if not self.valid_probability(refreshed):
                return self.reject("INVALID_REFRESHED_PROBABILITY")

            conservative = min(refreshed, float(signal["signal_probability"]))

            # ---------------------------------------------
            # Evaluate position sizing and expected value
            # ---------------------------------------------

            result = super().evaluate_execution(
                dict(signal, signal_probability=conservative),
                quote,
                account,
                strategy_id,
                now,
            )

            # ---------------------------------------------
            # Verify sufficient market liquidity
            # ---------------------------------------------

            if result["approved"]:
                depth = sum(
                    Decimal(str(quantity))
                    for price, quantity in quote["asks"]
                    if Decimal(str(price)) <= Decimal(str(result["entry_price"]))
                )

                if depth < result["quantity"]:
                    return self.reject("INSUFFICIENT_STREAM_DEPTH")

                result.update(
                    refreshed_probability=refreshed,
                    original_probability=(signal["signal_probability"]),
                    model=self.MODEL,
                    execution_source="websocket",
                    portfolio_id=strategy_id,
                    live_trading_enabled=False,
                    order_placed=False,
                )

            return result

        except (KeyError, ValueError, TypeError, ArithmeticError):
            return self.reject("INVALID_ADAPTIVE_INPUT")


# =========================================================
# ADAPTIVE DATABASE
# =========================================================


class AdaptiveDB(TradingDatabase):
    def initialize_accounts(self):

        self.risk = AdaptiveRisk()

        super().initialize_accounts()


# =========================================================
# LOGGING
# =========================================================


def log_message(account_id, event, payload=None):

    timestamp = pd.Timestamp.now(tz="UTC").isoformat()

    message = {
        "timestamp": timestamp,
        "portfolio": account_id,
        "event": event,
        "mode": "paper",
        "live_trading_enabled": False,
    }

    if payload is not None:
        message["payload"] = payload

    print(json.dumps(message, default=str, allow_nan=False), flush=True)


# =========================================================
# PREDICTION LOADER
# =========================================================


def load_prediction():

    try:
        prediction = json.loads(PREDICTION_PATH.read_text(encoding="utf-8"))

        if not isinstance(prediction, dict):
            return None

        if prediction.get("ready") is not True:
            return None

        if prediction.get("prediction_parity_passed") is not True:
            return None

        if prediction.get("mode") != "paper":
            return None

        if prediction.get("live_trading_enabled") is not False:
            return None

        return prediction

    except (OSError, ValueError, KeyError, TypeError):
        return None


# =========================================================
# OFFICIAL SETTLEMENT
# =========================================================


def settle_positions(db, client, account_id):

    now = db.risk.utc_now()

    for trade in db.get_open_trades():
        if now < db.risk.parse_time(trade["contract_end"]):
            continue

        market = client.get_market(trade["ticker"])

        if market.get("ticker") != trade["ticker"]:
            continue

        status = str(market.get("status", "")).lower()

        outcome = str(market.get("result", "")).upper()

        if status not in ("finalized", "settled"):
            continue

        if outcome not in ("YES", "NO"):
            continue

        result = db.settle_trade(trade["trade_id"], outcome)

        log_message(account_id, "POSITION_SETTLED", result)


# =========================================================
# OPPORTUNITY DETECTION
# =========================================================


def queue_opportunity(db, account_id, prediction):

    now = db.risk.utc_now()

    adapted = db.risk.adapt(prediction)

    signal = db.risk.create_signal(adapted, now)

    if not signal["approved"]:
        return

    account = db.get_account(account_id, now)

    risk = db.risk.check_account(account)

    if not risk["approved"]:
        return

    if db.save_signal(signal, now):
        log_message(account_id, "OPPORTUNITY_QUEUED", signal)


# =========================================================
# WEBSOCKET PAPER EXECUTION
# =========================================================


def execute_pending(db, account_id, prediction):

    for signal in db.get_pending_signals():
        if prediction.get("ticker") != signal["ticker"]:
            continue

        if db.risk.parse_time(prediction["decision_time"]) != db.risk.parse_time(
            signal["execution_time"]
        ):
            continue

        try:
            book = read_book(signal["ticker"], signal["contract_end"])

        except StreamUnavailable:
            continue

        # Use the less favorable price between
        # the completed candle and live order book.

        quote = dict(
            ticker=signal["ticker"],
            timestamp=signal["execution_time"],
            received_at=book["received_at"],
            valid_quote=True,
            yes_ask=max(float(prediction["yes_ask"]), float(book["yes_ask"])),
            no_ask=max(float(prediction["no_ask"]), float(book["no_ask"])),
            prediction=prediction,
            asks=[
                [str(price), str(quantity)]
                for price, quantity in book[signal["side"].lower() + "_asks"]
            ],
        )

        result = db.execute_signal(signal["signal_id"], quote, account_id)

        event = (
            "PAPER_POSITION_OPENED" if result.get("approved") else "EXECUTION_REJECTED"
        )

        log_message(account_id, event, result)


# =========================================================
# SHARED PORTFOLIO EXECUTION CYCLE
# =========================================================


def cycle(db, client):
    # B5_CONTROL_SERVICE
    account_id = next(iter(db.risk.STRATEGIES))
    now = db.risk.utc_now()

    db.expire_signals(now)
    settle_positions(db, client, account_id)

    prediction = load_prediction()
    entries_allowed = True

    if account_id == "B5":
        from src.trading_control import TradingControl

        try:
            if getattr(db, "trading_control", None) is None:
                db.trading_control = TradingControl()

            entries_allowed, _ = db.trading_control.authorize_entry()
        except Exception:
            entries_allowed = False

    if prediction is not None:
        if account_id == "B5":
            get_position_manager().monitor(db, prediction)

        if entries_allowed:
            execute_pending(db, account_id, prediction)

            queue_opportunity(db, account_id, prediction)

            if account_id == "B5" and getattr(
                db.risk, "IMMEDIATE_PAPER_EXECUTION", False
            ):
                execute_pending(db, account_id, prediction)

    if account_id == "B5":
        try:
            from src.opportunity_monitor import monitor_opportunities

            monitor_opportunities(db, prediction)

        except Exception as exc:
            log_message(
                account_id,
                "OPPORTUNITY_MONITOR_ERROR",
                {"error_type": type(exc).__name__, "error": str(exc)},
            )


# =========================================================
# OFFLINE REGRESSION TESTS
# =========================================================


def test():

    with TemporaryDirectory() as folder:
        db = AdaptiveDB(Path(folder) / "test.db")

        r = db.risk

        # ---------------------------------------------
        # Independent account initialization
        # ---------------------------------------------

        assert [account["account_id"] for account in db.get_accounts()] == ["B4"]

        assert db.get_account("B4")["balance"] == 15

        print("PASS: Independent B4 account")

        # ---------------------------------------------
        # Dynamic position sizing
        # ---------------------------------------------

        assert r.get_budget(15, 0.85, 0.5, "adaptive", 3) > r.get_budget(
            15, 0.60, 0.5, "adaptive", 3
        )

        print("PASS: Adaptive position sizing")

        # ---------------------------------------------
        # Maximum investment protection
        # ---------------------------------------------

        assert r.get_budget(15, 0.99, 0.5, "adaptive", 3) <= 1

        print("PASS: B4 investment limit")

        now = pd.Timestamp("2026-12-07T12:02:15Z")

        prediction = dict(
            ready=True,
            prediction_parity_passed=True,
            mode="paper",
            live_trading_enabled=False,
            ticker="KXETH15M-TEST",
            contract_start=("2026-12-07T12:00:00Z"),
            contract_end=("2026-12-07T12:15:00Z"),
            decision_time=("2026-12-07T12:01:00Z"),
            timestamp=("2026-12-07T12:01:15Z"),
            probability_combined=0.85,
            yes_ask=0.5,
            no_ask=0.51,
        )

        signal_now = now - pd.Timedelta(minutes=1)

        signal = r.create_signal(r.adapt(prediction), signal_now)

        assert signal["approved"]

        assert db.save_signal(signal, signal_now)

        print("PASS: Opportunity generation")

        prediction.update(
            decision_time=("2026-12-07T12:02:00Z"), timestamp=now.isoformat()
        )

        quote = dict(
            ticker=signal["ticker"],
            timestamp=signal["execution_time"],
            received_at=now.isoformat(),
            valid_quote=True,
            yes_ask=0.5,
            no_ask=0.51,
            prediction=prediction,
            asks=[["0.5", "10"]],
        )

        account = db.get_account("B4", now)

        # ---------------------------------------------
        # Refreshed probability protection
        # ---------------------------------------------

        assert not r.evaluate_execution(
            signal,
            dict(quote, prediction=dict(prediction, probability_combined=0.5)),
            account,
            "B4",
            now,
        )["approved"]

        print("PASS: Deteriorating probability rejected")

        # ---------------------------------------------
        # Liquidity protection
        # ---------------------------------------------

        assert not r.evaluate_execution(
            signal, dict(quote, asks=[["0.5", "0.1"]]), account, "B4", now
        )["approved"]

        print("PASS: Insufficient liquidity rejected")

        # ---------------------------------------------
        # Order book freshness protection
        # ---------------------------------------------

        assert not r.evaluate_execution(
            signal,
            dict(quote, received_at=(now - pd.Timedelta(seconds=3)).isoformat()),
            account,
            "B4",
            now,
        )["approved"]

        print("PASS: Stale order book rejected")

        # ---------------------------------------------
        # Approved paper execution
        # ---------------------------------------------

        result = db.execute_signal(signal["signal_id"], quote, "B4", now)

        assert result["approved"], result

        assert result["order_placed"] is False

        print("PASS: Paper execution")

        # ---------------------------------------------
        # Duplicate prevention
        # ---------------------------------------------

        assert not db.execute_signal(signal["signal_id"], quote, "B4", now)["approved"]

        print("PASS: Duplicate execution blocked")

        # ---------------------------------------------
        # Settlement
        # ---------------------------------------------

        db.settle_trade(result["trade_id"], "YES", pd.Timestamp("2026-12-07T12:16:00Z"))

        assert db.get_account("B4")["balance"] > 15

        print("PASS: Official settlement accounting")

        assert db.audit()["passed"]

        print("PASS: Financial reconciliation")

    print("\nAdaptive AI tests: 11/11 passed")
    print("Production databases modified: False")
    print("Real orders placed: 0")


# =========================================================
# INTEGRATED B4 / B5 REGRESSION TEST
# =========================================================


def integration_test():

    from src.capital_ai import CapitalDB

    with TemporaryDirectory() as folder:
        root = Path(folder)

        portfolios = {
            "B4": AdaptiveDB(root / "adaptive_test.db"),
            "B5": CapitalDB(root / "capital_test.db", starting_balance=17.0232),
        }

        assert portfolios["B4"].get_account("B4")["balance"] == 15

        assert abs(portfolios["B5"].get_account("B5")["balance"] - 17.0232) < 1e-8

        print("PASS: Independent portfolio initialization")

        now = pd.Timestamp("2026-12-07T12:02:15Z")

        prediction = dict(
            ready=True,
            prediction_parity_passed=True,
            mode="paper",
            live_trading_enabled=False,
            ticker="KXETH15M-INTEGRATION-TEST",
            contract_start=("2026-12-07T12:00:00Z"),
            contract_end=("2026-12-07T12:15:00Z"),
            decision_time=("2026-12-07T12:01:00Z"),
            timestamp=("2026-12-07T12:01:15Z"),
            probability_combined=0.95,
            yes_ask=0.5,
            no_ask=0.51,
        )

        results = {}

        for account_id, db in portfolios.items():
            risk = db.risk

            signal_now = now - pd.Timedelta(minutes=1)

            signal = risk.create_signal(risk.adapt(prediction), signal_now)

            assert signal["approved"], signal

            assert db.save_signal(signal, signal_now)

            immediate = getattr(risk, "IMMEDIATE_PAPER_EXECUTION", False)

            expected_delay = 0 if account_id == "B5" else 60

            assert immediate == (account_id == "B5")

            actual_delay = (
                risk.parse_time(signal["execution_time"])
                - risk.parse_time(signal["signal_time"])
            ).total_seconds()

            assert actual_delay == expected_delay

            execution_now = signal_now if immediate else now

            refreshed = dict(
                prediction,
                decision_time=signal["execution_time"],
                timestamp=execution_now.isoformat(),
            )

            print(
                f"PASS: {account_id} execution policy | "
                f"Scheduled delay: {actual_delay:.0f}s"
            )

            quote = dict(
                ticker=signal["ticker"],
                timestamp=signal["execution_time"],
                received_at=execution_now.isoformat(),
                valid_quote=True,
                yes_ask=0.5,
                no_ask=0.51,
                prediction=refreshed,
                asks=[["0.5", "100"]],
            )

            from src.control_test_support import authorize_test_database
            from src.capital_ai import CapitalDB

            if isinstance(db, CapitalDB):
                authorize_test_database(db)
            result = db.execute_signal(
                signal["signal_id"], quote, account_id, execution_now
            )

            assert result["approved"], result

            assert result["order_placed"] is False

            assert db.audit()["passed"]

            results[account_id] = result

            print(
                f"PASS: {account_id} execution | "
                f"Quantity: {result['quantity']} | "
                f"Cost: ${result['cost']:.2f}"
            )

        assert results["B4"]["cost"] <= 1

        assert results["B5"]["cost"] > 1

        assert results["B5"]["cost"] <= (17.0232 * 0.10)

        print("PASS: B5 dynamic investment above $1")

        for account_id, db in portfolios.items():
            db.settle_trade(
                results[account_id]["trade_id"],
                "YES",
                pd.Timestamp("2026-12-07T12:16:00Z"),
            )

            assert db.audit()["passed"]

            assert len(db.get_open_trades()) == 0

            print(f"PASS: {account_id} settlement and audit")

        restarted = CapitalDB(root / "capital_test.db")

        assert restarted.audit()["passed"]

        assert restarted.get_account("B5")["balance"] > 17.0232

        print("PASS: B5 restart preserves profits")

    print("\nIntegration tests: 7/7 passed")
    print("Production databases modified: False")
    print("Real orders placed: 0")


# =========================================================
# SERVICE INITIALIZATION
# =========================================================


def initialize_portfolios():

    from src.exit_database import ExitDatabase

    portfolios = {"B4": AdaptiveDB("data/adaptive_ai.db")}

    # B5 initialization must not prevent
    # the existing B4 service from operating.

    try:
        portfolios["B5"] = ExitDatabase("data/capital_ai.db")

    except Exception as exc:
        log_message(
            "B5",
            "INITIALIZATION_BLOCKED",
            {"error_type": type(exc).__name__, "error": str(exc)},
        )

    return portfolios


# =========================================================
# UNIFIED ADAPTIVE AI SERVICE
# =========================================================


def run_service():

    portfolios = initialize_portfolios()

    client = KalshiClient()

    print("=" * 65, flush=True)
    print("ADAPTIVE AI SERVICE", flush=True)
    print("MODE: PAPER ONLY", flush=True)
    print("LIVE TRADING: DISABLED", flush=True)
    print("=" * 65, flush=True)

    for account_id, db in portfolios.items():
        log_message(account_id, "PORTFOLIO_INITIALIZED", db.get_account(account_id))

    last_initialization_attempt = time.monotonic()

    try:
        while True:
            # Retry B5 initialization if the
            # initial account snapshot was unavailable.

            if (
                "B5" not in portfolios
                and time.monotonic() - last_initialization_attempt >= 30
            ):
                last_initialization_attempt = time.monotonic()

                try:
                    from src.exit_database import ExitDatabase

                    portfolios["B5"] = ExitDatabase("data/capital_ai.db")

                    log_message(
                        "B5",
                        "PORTFOLIO_INITIALIZED",
                        portfolios["B5"].get_account("B5"),
                    )

                except Exception as exc:
                    log_message(
                        "B5",
                        "INITIALIZATION_RETRY_FAILED",
                        {"error_type": type(exc).__name__, "error": str(exc)},
                    )

            # Evaluate independent portfolios
            # using the shared prediction engine.

            for account_id, db in list(portfolios.items()):
                try:
                    cycle(db, client)

                except Exception as exc:
                    log_message(
                        account_id,
                        "CYCLE_ERROR",
                        {"error_type": type(exc).__name__, "error": str(exc)},
                    )

            time.sleep(CYCLE_INTERVAL)

    except KeyboardInterrupt:
        print("\nAdaptive AI service stopped.", flush=True)

    finally:
        client.session.close()


# =========================================================
# ENTRY POINT
# =========================================================


def main():

    parser = argparse.ArgumentParser(
        description=("Unified B4 and B5 adaptive paper trading service")
    )

    parser.add_argument("--test", action="store_true")

    parser.add_argument("--integration-test", action="store_true")

    args = parser.parse_args()

    if args.test:
        test()

    elif args.integration_test:
        integration_test()

    else:
        run_service()


if __name__ == "__main__":
    main()
