"""Apply checkout-local settings consistently in supervised processes."""
import os

from dotenv import load_dotenv


def load_local_environment(root):
    disabled = (
        os.getenv("ETH_BOT_SERVICE_PROFILE") == "paper"
        or os.getenv("KALSHI_DEMO_AUTOMATION") == "0"
    )
    load_dotenv(root / ".env", override=True)
    if disabled:
        os.environ["KALSHI_DEMO_AUTOMATION"] = "0"
