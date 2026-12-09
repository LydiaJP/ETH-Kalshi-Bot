import os
import time
import base64
from pathlib import Path
from decimal import Decimal

import requests
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
)

from src.local_environment import load_local_environment

ROOT = Path(__file__).resolve().parents[1]

load_local_environment(ROOT)


class KalshiAuth:
    BASE_URL = "https://external-api.kalshi.com"
    API_PREFIX = "/trade-api/v2"

    def __init__(self):
        self.key_id = os.getenv("KALSHI_API_KEY_ID", "").strip()
        key_path = os.getenv("KALSHI_PRIVATE_KEY_PATH", "")

        if not self.key_id or not key_path:
            raise ValueError("Missing Kalshi credentials.")

        if os.getenv("KALSHI_LIVE_TRADING_ENABLED") != "false":
            raise RuntimeError("Live trading must remain disabled.")

        self.private_key_path = ROOT / key_path
        self.private_key = self.load_private_key()
        self.session = requests.Session()

    def load_private_key(self):
        if not self.private_key_path.is_file():
            raise FileNotFoundError("Private key file not found.")

        key_data = self.private_key_path.read_bytes()

        try:
            key = serialization.load_pem_private_key(
                key_data,
                password=None,
            )
        except ValueError:
            try:
                key = serialization.load_ssh_private_key(
                    key_data,
                    password=None,
                )
            except ValueError:
                raise ValueError("Unsupported private key format.") from None

        if not isinstance(key, Ed25519PrivateKey):
            raise TypeError("Expected an Ed25519 private key.")

        return key

    def create_headers(self, path, method="GET"):

        method = method.upper()

        if method != "GET":
            raise PermissionError(
                "Production write authorization disabled."
            )

        if not isinstance(path, str):
            raise ValueError("Invalid API path.")

        clean_path = path.split("?")[0]

        if not clean_path.startswith(("/trade-api/v2/", "/trade-api/ws/v2")):
            raise ValueError("Unsupported API path.")

        if method != "GET":
            if not clean_path.startswith("/trade-api/v2/portfolio/"):
                raise ValueError("Unsupported signing endpoint.")

        timestamp = str(time.time_ns() // 1_000_000)

        message = (timestamp + method + clean_path).encode("utf-8")

        signature = self.private_key.sign(message)

        return {
            "KALSHI-ACCESS-KEY": self.key_id,
            "KALSHI-ACCESS-TIMESTAMP": timestamp,
            "KALSHI-ACCESS-SIGNATURE": (base64.b64encode(signature).decode("ascii")),
            "Accept": "application/json",
        }

    def get_balance(self):
        path = self.API_PREFIX + "/portfolio/balance"

        response = self.session.get(
            self.BASE_URL + path,
            headers=self.create_headers(path),
            timeout=15,
            allow_redirects=False,
        )

        if response.status_code != 200:
            raise RuntimeError(f"Kalshi API returned HTTP {response.status_code}")

        return response.json()


def main():
    print("=" * 55)
    print("KALSHI AUTHENTICATION TEST")
    print("=" * 55)
    print("Environment: Production")
    print("Authentication: Ed25519")
    print("Access mode: Read-only")
    print("Live trading: DISABLED")

    try:
        client = KalshiAuth()
        print("\nPASS: Credentials loaded")
        print("PASS: Ed25519 private key loaded")

        data = client.get_balance()

        print("PASS: Authenticated API connection")

        if "balance" in data:
            balance = Decimal(str(data["balance"])) / 100
            print(f"Available balance: ${balance:.2f}")

        if "portfolio_value" in data:
            value = Decimal(str(data["portfolio_value"])) / 100
            print(f"Portfolio value: ${value:.2f}")

        print("\nNo orders placed.")
        print("AUTHENTICATION TEST PASSED")

    except Exception as error:
        print(f"\nFAILED: {type(error).__name__}: {error}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
