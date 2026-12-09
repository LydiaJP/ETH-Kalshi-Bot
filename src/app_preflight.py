"""Check local prerequisites without sending requests to Kalshi."""
import argparse
import importlib
import os
from pathlib import Path

import yaml

from src.demo_client import DemoClient
from src.trading_control import TradingControl
from src.paper_trader import paper_settings

from src.local_environment import load_local_environment

ROOT = Path(__file__).resolve().parents[1]
CONTROL = ROOT / "data/demo_execution/demo_control.db"
MODEL_FILES = (
    "models/best_model_v4.joblib",
    "data/feature_columns_v3.csv",
    "data/feature_columns_v4.csv",
    "data/training_dataset_v4.pkl",
    "data/holdout_predictions_v4.csv",
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pause", action="store_true")
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args()
    if args.pause:
        TradingControl(CONTROL).update("PAUSE")
        return 0

    failures = []
    for module in ("streamlit", "pandas", "sklearn", "xgboost", "joblib", "cryptography", "websockets"):
        try:
            importlib.import_module(module)
        except ImportError:
            failures.append(f"Missing dependency: {module}")
    with (ROOT / "config.yaml").open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if (
        config["bot"]["mode"] != "paper"
        or config["bot"]["live_trading_enabled"] is not False
        or config["market"]["contract_interval"] != 15
        or config["risk"]["martingale_enabled"] is not False
    ):
        failures.append("Unsafe config.yaml settings")
    try:
        paper_settings(config)
    except (ValueError, ArithmeticError, TypeError) as error:
        failures.append(str(error))
    missing = [name for name in MODEL_FILES if not (ROOT / name).is_file()]
    if not ((ROOT / "data/ETH_1m.csv").is_file() or (ROOT / "data/live/candles/ETH_1m_buffer.pkl").is_file()):
        print("ETH warm-up seed missing. Restore data/ETH_1m.csv or the saved live candle buffer.")
    if missing:
        print("Prediction engine needs local files: " + ", ".join(missing))
    load_local_environment(ROOT)
    if args.demo and os.getenv("KALSHI_DEMO_AUTOMATION") == "1":
        try:
            DemoClient()
        except (OSError, ValueError, RuntimeError):
            failures.append("Demo automation is armed but local demo authentication is unavailable")
        if not os.getenv("BOT_CONTROL_PASSWORD"):
            failures.append("Demo automation requires a configured control password")
        if missing:
            failures.append("Demo automation requires the existing prediction and parity files")
    for error in failures:
        print(error)
    if not failures:
        print("Local preflight complete. Live mode is locked.")
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
