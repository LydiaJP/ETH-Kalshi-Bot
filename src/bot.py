import argparse
import json
import logging
import time
import tempfile
import os

from pathlib import Path

import pandas as pd
import yaml

from src.live_prediction_engine import LivePredictionEngine
from src.live_feature_engineering import LiveFeatureEngineering
from src.trading_database import TradingDatabase
from src.paper_execution import PaperExecution
from src.paper_trader import PaperTrader
from src.reliable_io import read_json, worker_lock
from src.trading_control import TradingControl


class ETHKalshiBot:
    REFRESH_SECONDS = 5
    HEARTBEAT_SECONDS = 60

    def __init__(self):

        with open("config.yaml", "r", encoding="utf-8") as file:
            self.config = yaml.safe_load(file)

        self.validate_configuration()

        self.directory = Path("data/live/bot")
        self.directory.mkdir(parents=True, exist_ok=True)

        Path("logs").mkdir(exist_ok=True)

        self.logger = logging.getLogger("eth_kalshi_bot")

        self.logger.setLevel(logging.INFO)

        if not self.logger.handlers:
            handler = logging.FileHandler("logs/bot.log", encoding="utf-8")

            handler.setFormatter(
                logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
            )

            self.logger.addHandler(handler)

        self.database = TradingDatabase()
        self.prediction = None
        self.next_prediction_load = 0

        Path("data/live/predictions").mkdir(parents=True, exist_ok=True)
        self.control = TradingControl(Path("data/demo_execution/demo_control.db"))
        self.paper = PaperTrader(self.control, self.config)
        self.execution = PaperExecution(
            database=self.database,
            entry_guard=lambda: self.control.entry_guard(selected_mode="paper"),
            shadow_research=os.getenv("ETH_BOT_RESEARCH") == "1",
        )

        self.started_at = self.utc_now()
        self.last_heartbeat = 0
        self.last_prediction = None

        self.cycles = 0
        self.predictions_generated = 0
        self.successful_cycles = 0
        self.failed_cycles = 0
        self.consecutive_errors = 0
        self.status_write_errors = 0

        self.running = False
        self.initialized = False

    # =========================================
    # 1. CONFIGURATION SAFETY
    # =========================================

    def validate_configuration(self):

        bot = self.config["bot"]

        if bot["mode"] != "paper":
            raise RuntimeError("Only paper mode is supported.")

        if bot["live_trading_enabled"] is not False:
            raise RuntimeError("Real-money trading must remain disabled.")

        if self.config["risk"]["martingale_enabled"]:
            raise RuntimeError("Martingale is prohibited.")

        if self.config["risk"]["max_open_positions"] != 1:
            raise RuntimeError("Only one open position per account is supported.")

        if self.config["market"]["contract_interval"] != 15:
            raise RuntimeError("Only 15-minute contracts are supported.")

    @staticmethod
    def utc_now():

        return pd.Timestamp.now(tz="UTC")

    # =========================================
    # 2. STARTUP VALIDATION
    # =========================================

    def initialize(self):

        print("=" * 70)
        print("ETH KALSHI BOT V4")
        print("=" * 70)

        print("Mode: AUTOMATED PAPER TRADING")
        print("Asset: ETH")
        print("Contract interval: 15 minutes")
        print("Paper entry model: V4 Combined")
        print("Real-money orders: DISABLED")

        self.save_status("INITIALIZING")

        audit = self.database.audit()

        if not audit["passed"]:
            raise RuntimeError("Startup database audit failed.")

        print("\nDatabase reconciliation: PASS")

        # Recover positions left open during
        # an earlier session.

        recovered = self.database.get_open_trades()

        print(f"\nRecovered open positions: {len(recovered)}")

        self.execution.settle_open_positions()

        expired = self.database.expire_signals()

        print(f"Expired pending signals: {expired}")

        self.initialized = True

        self.database.log_event(
            "BOT_STARTED", "Automated paper coordinator initialized."
        )

        self.save_status("WAITING_FOR_PREDICTION_MODEL")

        self.display_accounts()

        print("Paper accounting initialized.")

    def load_prediction_engine(self):
        candidate = LivePredictionEngine()
        candidate.invalidate_status("VALIDATING_V4_PARITY")
        candidate.validate_historical_predictions()
        candidate.feature_engine = LiveFeatureEngineering()
        if not candidate.parity_passed or candidate.feature_engine.feature_columns != candidate.feature_columns:
            raise RuntimeError("V4_SCHEMA_OR_PARITY_REJECTED")
        self.prediction = candidate

    def invalidate_prediction(self, reason):
        if self.prediction is not None:
            self.prediction.invalidate_status(reason)
        else:
            self.atomic_status_write(Path("data/live/predictions/prediction_status.json"), {
                "timestamp": self.utc_now().isoformat(), "ready": False, "status": reason,
                "mode": "paper", "live_trading_enabled": False,
            })

    # =========================================
    # 3. BOT STATUS
    # =========================================

    def save_status(self, status, ready=False, error=None):

        now = self.utc_now()

        payload = {
            "timestamp": now.isoformat(),
            "started_at": self.started_at.isoformat(),
            "uptime_seconds": (now - self.started_at).total_seconds(),
            "status": status,
            "ready": ready,
            "paper_status": str(self.paper.directory / "status.json"),
            "running": self.running,
            "initialized": self.initialized,
            "mode": "paper",
            "live_trading_enabled": False,
            "cycles": self.cycles,
            "successful_cycles": self.successful_cycles,
            "failed_cycles": self.failed_cycles,
            "consecutive_errors": self.consecutive_errors,
            "status_write_errors": self.status_write_errors,
            "predictions_generated": (self.predictions_generated),
            "signals_created": (self.execution.signals_created),
            "positions_opened": (self.execution.positions_opened),
            "positions_settled": (self.execution.positions_settled),
            "pending_signals": len(self.database.get_pending_signals()),
            "accounts": self.database.performance(),
            "last_prediction": self.last_prediction,
            "error": error,
        }

        path = self.directory / "bot_status.json"

        self.atomic_status_write(path, payload)

    @staticmethod
    def atomic_status_write(path, payload):
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=path.parent,
                prefix="bot_status_",
                suffix=".tmp",
                delete=False,
            ) as file:
                temporary = Path(file.name)
                json.dump(payload, file, indent=2, default=str, allow_nan=False)
            for attempt in range(6):
                try:
                    os.replace(temporary, path)
                    return
                except PermissionError:
                    if attempt == 5:
                        raise
                    time.sleep(0.05 * 2**attempt)
        finally:
            if temporary is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass

    def report_safely(self, label, operation, *args, **kwargs):
        try:
            operation(*args, **kwargs)
            return True
        except Exception:
            self.status_write_errors += 1
            self.logger.exception("Reporting failed: %s", label)
            return False

    # =========================================
    # 4. ACCOUNT DISPLAY
    # =========================================

    def display_accounts(self):

        print("\n" + "=" * 70)
        print("PAPER ACCOUNT PERFORMANCE")
        print("=" * 70)

        print(
            f"{'Account':<8}"
            f"{'Cash':>10}"
            f"{'Equity':>10}"
            f"{'Profit':>10}"
            f"{'Trades':>8}"
            f"{'Win Rate':>12}"
        )

        print("-" * 70)

        for account in self.database.performance():
            print(
                f"{account['account_id']:<8}"
                f"${account['available_cash']:>9.2f}"
                f"${account['equity_at_cost']:>9.2f}"
                f"${account['realized_profit']:>+9.2f}"
                f"{account['settled_trades']:>8}"
                f"{account['win_rate']:>12.2%}"
            )

        print("-" * 70)

        print(f"Pending signals: {len(self.database.get_pending_signals())}")

        print(f"Open positions: {len(self.database.get_open_trades())}")

        print("Actual money invested: $0.00")

    # =========================================
    # 5. MAIN COORDINATION CYCLE
    # =========================================

    def refresh(self):

        self.cycles += 1

        # Exits and settlements run before data refresh so inference failures cannot skip them.
        positions, _ = self.paper.read_account()
        legacy_open = bool(self.database.get_open_trades())
        if positions:
            self.paper.cycle(legacy_open=legacy_open)
        self.execution.settle_open_positions()
        self.database.expire_signals()

        candidate = None
        try:
            if self.prediction is None and time.monotonic() >= self.next_prediction_load:
                self.next_prediction_load = time.monotonic() + 60
                self.invalidate_prediction("VALIDATING_V4_PARITY")
                self.load_prediction_engine()
            prediction = self.prediction.refresh() if self.prediction is not None else None
            if prediction is not None:
                self.predictions_generated += 1
                self.last_prediction = prediction
                self.prediction.display_prediction(prediction)
            if self.last_prediction and not positions:
                status = read_json(self.prediction.directory / "prediction_status.json")
                if status.get("ready") is True and all(
                    status.get(key) == self.last_prediction.get(key)
                    for key in ("ticker", "timestamp", "decision_time")
                ):
                    candidate = self.last_prediction
        finally:
            if not positions:
                self.paper.cycle(candidate, legacy_open=bool(self.database.get_open_trades()))

        audit = self.database.audit()

        if not audit["passed"]:
            raise RuntimeError("Financial reconciliation failed.")

    # =========================================
    # 6. HEARTBEAT
    # =========================================

    def heartbeat(self):

        now = time.monotonic()

        if now - self.last_heartbeat < self.HEARTBEAT_SECONDS:
            return

        self.last_heartbeat = now

        uptime = (self.utc_now() - self.started_at).total_seconds()

        print("\n" + "-" * 70)
        print("BOT HEARTBEAT")
        print("-" * 70)

        print(f"UTC time: {self.utc_now()}")
        print(f"Uptime: {uptime / 60:.1f} minutes")
        print(f"Cycles: {self.cycles}")

        print(f"Predictions: {self.predictions_generated}")

        print(f"Signals created: {self.execution.signals_created}")

        print(f"Positions opened: {self.execution.positions_opened}")

        print(f"Positions settled: {self.execution.positions_settled}")

        print(f"Errors: {self.failed_cycles}")

        self.display_accounts()

    # =========================================
    # 7. AUTOMATED LOOP
    # =========================================

    def run(self, duration_minutes=None):

        try:
            self.initialize()

            self.running = True

            loop_started = time.monotonic()

            print("\nAUTOMATED PAPER TRADING STARTED")
            print("Press Ctrl+C to stop safely.")

            while self.running:
                if duration_minutes is not None:
                    elapsed_minutes = (time.monotonic() - loop_started) / 60

                    if elapsed_minutes >= duration_minutes:
                        print("\nRequested runtime completed.")

                        break

                started = time.monotonic()

                try:
                    self.refresh()

                except Exception as error:
                    self.failed_cycles += 1
                    self.consecutive_errors += 1

                    self.logger.exception("Bot cycle failed.")

                    print(f"\nBOT ERROR: {error}")

                    print(f"Consecutive errors: {self.consecutive_errors}")

                    self.report_safely(
                        "prediction invalidation",
                        self.invalidate_prediction,
                        "V4_ASSETS_UNAVAILABLE" if self.prediction is None else "COORDINATOR_ERROR",
                    )
                    self.report_safely(
                        "execution status",
                        self.execution.save_status,
                        "COORDINATOR_ERROR",
                    )
                    self.report_safely(
                        "coordinator error status",
                        self.save_status,
                        "ERROR",
                        error=str(error),
                    )

                    if not self.database.audit()["passed"]:
                        raise RuntimeError(
                            "Safety shutdown: database reconciliation failed."
                        ) from error

                else:
                    self.successful_cycles += 1
                    self.consecutive_errors = 0
                    self.report_safely(
                        "coordinator heartbeat status",
                        self.save_status,
                        "RUNNING" if self.prediction is not None else "WAITING_FOR_PREDICTION_MODEL",
                        ready=self.prediction is not None,
                    )
                    self.report_safely("console heartbeat", self.heartbeat)

                elapsed = time.monotonic() - started

                time.sleep(max(0.5, self.REFRESH_SECONDS - elapsed))

        except KeyboardInterrupt:
            print("\nManual shutdown requested.")

        finally:
            self.shutdown()

    # =========================================
    # 8. SAFE SHUTDOWN
    # =========================================

    def shutdown(self):

        self.running = False

        print("\n" + "=" * 70)
        print("STOPPING ETH KALSHI BOT")
        print("=" * 70)

        try:
            self.invalidate_prediction("STOPPED")

            self.execution.save_status("STOPPED")

            if self.prediction is not None and self.prediction.feature_engine is not None:
                engine = self.prediction.feature_engine

                engine.invalidate_status("STOPPED")

                engine.eth_buffer.invalidate_status("STOPPED")

                engine.kalshi_buffer.invalidate_status("STOPPED")

        except Exception:
            self.logger.exception("Status invalidation failed.")

        try:
            self.database.log_event("BOT_STOPPED", "Paper coordinator stopped.")

            self.report_safely("shutdown status", self.save_status, "STOPPED")

            self.display_accounts()

        finally:
            self.execution.client.session.close()
            self.paper.client.session.close()

            print("\nSESSION SUMMARY")
            print("-" * 70)

            print(f"Cycles: {self.cycles}")

            print(f"Successful cycles: {self.successful_cycles}")

            print(f"Failed cycles: {self.failed_cycles}")

            print(f"Predictions generated: {self.predictions_generated}")

            print(f"Signals created: {self.execution.signals_created}")

            print(f"Positions opened: {self.execution.positions_opened}")

            print(f"Positions settled: {self.execution.positions_settled}")

            print(f"Reporting errors: {self.status_write_errors}")
            print("Paper balances preserved.")
            print("Real-money trading: DISABLED")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Automated ETH Kalshi paper trading bot"
    )

    parser.add_argument(
        "--minutes",
        type=float,
        default=None,
        help="Stop after the specified number of minutes.",
    )

    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate startup without running the bot.",
    )

    args = parser.parse_args()

    if args.minutes is not None and args.minutes <= 0:
        parser.error("--minutes must be greater than zero.")

    with worker_lock(Path("data/live/bot/coordinator.lock")):
        bot = ETHKalshiBot()
        if args.validate_only:
            try:
                bot.initialize()
                bot.load_prediction_engine()
                print("\nSTARTUP VALIDATION PASSED")
            finally:
                bot.shutdown()
        else:
            bot.run(duration_minutes=args.minutes)
