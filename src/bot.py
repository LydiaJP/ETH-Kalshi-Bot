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


class ETHKalshiBot:

    REFRESH_SECONDS = 5
    HEARTBEAT_SECONDS = 60
    MAX_CONSECUTIVE_ERRORS = 5

    def __init__(self):

        with open(
            "config.yaml",
            "r",
            encoding="utf-8"
        ) as file:
            self.config = yaml.safe_load(file)

        self.validate_configuration()

        self.directory = Path("data/live/bot")
        self.directory.mkdir(
            parents=True,
            exist_ok=True
        )

        Path("logs").mkdir(exist_ok=True)

        self.logger = logging.getLogger(
            "eth_kalshi_bot"
        )

        self.logger.setLevel(logging.INFO)

        if not self.logger.handlers:

            handler = logging.FileHandler(
                "logs/bot.log",
                encoding="utf-8"
            )

            handler.setFormatter(
                logging.Formatter(
                    "%(asctime)s | %(levelname)s | "
                    "%(message)s"
                )
            )

            self.logger.addHandler(handler)

        self.database = TradingDatabase()
        self.prediction = LivePredictionEngine()

        self.execution = PaperExecution(
            database=self.database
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

            raise RuntimeError(
                "Only paper mode is supported."
            )

        if bot["live_trading_enabled"] is not False:

            raise RuntimeError(
                "Real-money trading must remain disabled."
            )

        if self.config["risk"]["martingale_enabled"]:

            raise RuntimeError(
                "Martingale is prohibited."
            )

        if self.config["risk"]["max_open_positions"] != 1:

            raise RuntimeError(
                "Only one open position per account "
                "is supported."
            )

        if self.config["market"]["contract_interval"] != 15:

            raise RuntimeError(
                "Only 15-minute contracts are supported."
            )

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
        print("Research model: Market Correction")
        print("Strategies: B1, B2, B3")
        print("Real-money orders: DISABLED")

        self.save_status("INITIALIZING")

        audit = self.database.audit()

        if not audit["passed"]:

            raise RuntimeError(
                "Startup database audit failed."
            )

        print("\nDatabase reconciliation: PASS")

        self.prediction.invalidate_status(
            "COORDINATOR_INITIALIZING"
        )

        self.prediction.validate_historical_predictions()

        if not self.prediction.parity_passed:

            raise RuntimeError(
                "Historical prediction parity failed."
            )

        self.prediction.feature_engine = (
            LiveFeatureEngineering()
        )

        if (
            self.prediction.feature_engine.feature_columns
            != self.prediction.feature_columns
        ):

            raise RuntimeError(
                "Live model feature schema mismatch."
            )

        # Recover positions left open during
        # an earlier session.

        recovered = self.database.get_open_trades()

        print(
            f"\nRecovered open positions: "
            f"{len(recovered)}"
        )

        self.execution.settle_open_positions()

        expired = self.database.expire_signals()

        print(f"Expired pending signals: {expired}")

        self.initialized = True

        self.database.log_event(
            "BOT_STARTED",
            "Automated paper coordinator initialized."
        )

        self.save_status("READY", ready=True)

        self.display_accounts()

        print("\nAll startup checks passed.")
        print("Automated paper trading is ready.")

    # =========================================
    # 3. BOT STATUS
    # =========================================

    def save_status(
        self,
        status,
        ready=False,
        error=None
    ):

        now = self.utc_now()

        payload = {
            "timestamp": now.isoformat(),
            "started_at": self.started_at.isoformat(),
            "uptime_seconds": (
                now - self.started_at
            ).total_seconds(),
            "status": status,
            "ready": ready,
            "running": self.running,
            "initialized": self.initialized,
            "mode": "paper",
            "live_trading_enabled": False,
            "cycles": self.cycles,
            "successful_cycles": self.successful_cycles,
            "failed_cycles": self.failed_cycles,
            "consecutive_errors": self.consecutive_errors,
            "status_write_errors": self.status_write_errors,
            "predictions_generated": (
                self.predictions_generated
            ),
            "signals_created": (
                self.execution.signals_created
            ),
            "positions_opened": (
                self.execution.positions_opened
            ),
            "positions_settled": (
                self.execution.positions_settled
            ),
            "pending_signals": len(
                self.database.get_pending_signals()
            ),
            "accounts": self.database.performance(),
            "last_prediction": self.last_prediction,
            "error": error
        }

        path = self.directory / "bot_status.json"

        self.atomic_status_write(path, payload)

    @staticmethod
    def atomic_status_write(path, payload):
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=path.parent,
                prefix="bot_status_", suffix=".tmp", delete=False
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
                    time.sleep(0.05 * 2 ** attempt)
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

        print(
            f"Pending signals: "
            f"{len(self.database.get_pending_signals())}"
        )

        print(
            f"Open positions: "
            f"{len(self.database.get_open_trades())}"
        )

        print("Actual money invested: $0.00")

    # =========================================
    # 5. MAIN COORDINATION CYCLE
    # =========================================

    def refresh(self):

        self.cycles += 1

        # Settlement must continue even when
        # no new prediction is available.

        self.execution.settle_open_positions()

        self.database.expire_signals()

        # Obtain a new synchronized prediction.

        prediction = self.prediction.refresh()

        if prediction is not None:

            if (
                prediction.get("mode") != "paper"
                or prediction.get("live_trading_enabled")
                is not False
            ):

                raise RuntimeError(
                    "Unsafe prediction mode."
                )

            self.predictions_generated += 1

            self.last_prediction = prediction

            self.prediction.display_prediction(
                prediction
            )

            # Pass the prediction directly in memory.
            # Do not depend on polling a status file.

            self.execution.refresh(prediction)

        else:

            self.execution.refresh()

        audit = self.database.audit()

        if not audit["passed"]:

            raise RuntimeError(
                "Financial reconciliation failed."
            )

    # =========================================
    # 6. HEARTBEAT
    # =========================================

    def heartbeat(self):

        now = time.monotonic()

        if (
            now - self.last_heartbeat
            < self.HEARTBEAT_SECONDS
        ):

            return

        self.last_heartbeat = now

        uptime = (
            self.utc_now() - self.started_at
        ).total_seconds()

        print("\n" + "-" * 70)
        print("BOT HEARTBEAT")
        print("-" * 70)

        print(f"UTC time: {self.utc_now()}")
        print(f"Uptime: {uptime / 60:.1f} minutes")
        print(f"Cycles: {self.cycles}")

        print(
            f"Predictions: "
            f"{self.predictions_generated}"
        )

        print(
            f"Signals created: "
            f"{self.execution.signals_created}"
        )

        print(
            f"Positions opened: "
            f"{self.execution.positions_opened}"
        )

        print(
            f"Positions settled: "
            f"{self.execution.positions_settled}"
        )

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

                    elapsed_minutes = (
                        time.monotonic() - loop_started
                    ) / 60

                    if elapsed_minutes >= duration_minutes:

                        print(
                            "\nRequested runtime completed."
                        )

                        break

                started = time.monotonic()

                try:

                    self.refresh()

                except Exception as error:

                    self.failed_cycles += 1
                    self.consecutive_errors += 1

                    self.logger.exception(
                        "Bot cycle failed."
                    )

                    print(
                        f"\nBOT ERROR: {error}"
                    )

                    print(
                        f"Consecutive errors: "
                        f"{self.consecutive_errors}"
                    )

                    self.report_safely(
                        "prediction invalidation", self.prediction.invalidate_status,
                        "COORDINATOR_ERROR"
                    )
                    self.report_safely(
                        "execution status", self.execution.save_status,
                        "COORDINATOR_ERROR"
                    )
                    self.report_safely(
                        "coordinator error status", self.save_status,
                        "ERROR", error=str(error)
                    )

                    if (
                        self.consecutive_errors
                        >= self.MAX_CONSECUTIVE_ERRORS
                    ):

                        raise RuntimeError(
                            "Safety shutdown: repeated errors."
                        ) from error

                    if not self.database.audit()["passed"]:

                        raise RuntimeError(
                            "Safety shutdown: database "
                            "reconciliation failed."
                        ) from error

                else:
                    self.successful_cycles += 1
                    self.consecutive_errors = 0
                    self.report_safely(
                        "coordinator heartbeat status", self.save_status,
                        "RUNNING", ready=True
                    )
                    self.report_safely("console heartbeat", self.heartbeat)

                elapsed = (
                    time.monotonic() - started
                )

                time.sleep(
                    max(
                        0.5,
                        self.REFRESH_SECONDS - elapsed
                    )
                )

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

            self.prediction.invalidate_status(
                "STOPPED"
            )

            self.execution.save_status(
                "STOPPED"
            )

            if self.prediction.feature_engine is not None:

                engine = self.prediction.feature_engine

                engine.invalidate_status("STOPPED")

                engine.eth_buffer.invalidate_status(
                    "STOPPED"
                )

                engine.kalshi_buffer.invalidate_status(
                    "STOPPED"
                )

        except Exception:

            self.logger.exception(
                "Status invalidation failed."
            )

        try:

            self.database.log_event(
                "BOT_STOPPED",
                "Paper coordinator stopped."
            )

            self.report_safely("shutdown status", self.save_status, "STOPPED")

            self.display_accounts()

        finally:

            self.execution.client.session.close()

            print("\nSESSION SUMMARY")
            print("-" * 70)

            print(f"Cycles: {self.cycles}")

            print(
                f"Successful cycles: "
                f"{self.successful_cycles}"
            )

            print(
                f"Failed cycles: "
                f"{self.failed_cycles}"
            )

            print(
                f"Predictions generated: "
                f"{self.predictions_generated}"
            )

            print(
                f"Signals created: "
                f"{self.execution.signals_created}"
            )

            print(
                f"Positions opened: "
                f"{self.execution.positions_opened}"
            )

            print(
                f"Positions settled: "
                f"{self.execution.positions_settled}"
            )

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
        help="Stop after the specified number of minutes."
    )

    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate startup without running the bot."
    )

    args = parser.parse_args()

    if args.minutes is not None and args.minutes <= 0:

        parser.error(
            "--minutes must be greater than zero."
        )

    bot = ETHKalshiBot()

    if args.validate_only:

        try:

            bot.initialize()

            print("\nSTARTUP VALIDATION PASSED")

        finally:

            bot.shutdown()

    else:

        bot.run(
            duration_minutes=args.minutes
        )