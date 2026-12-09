"""Check local prerequisites without sending requests to Kalshi."""
import argparse
import importlib
import os
from pathlib import Path

from dotenv import load_dotenv
import yaml

from src.demo_client import DemoClient
from src.trading_control import TradingControl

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
    missing = [name for name in MODEL_FILES if not (ROOT / name).is_file()]
    if missing:
        print("Prediction engine needs local files: " + ", ".join(missing))
    load_dotenv(ROOT / ".env")
    if os.getenv("KALSHI_DEMO_AUTOMATION") == "1":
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
