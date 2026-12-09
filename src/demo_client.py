
import os
import time
import base64
import json
import requests
import re

from pathlib import Path
from cryptography.hazmat.primitives import serialization, hashes
from cryptography.hazmat.primitives.asymmetric import ed25519, rsa, padding

from src.local_environment import load_local_environment

ROOT = Path(__file__).resolve().parents[1]

class DemoClient:
    BASE_URL = "https://external-api.demo.kalshi.co"

    def __init__(self):
        load_local_environment(ROOT)

        self.key_id = os.getenv("KALSHI_DEMO_API_KEY_ID")
        key_path = os.getenv("KALSHI_DEMO_PRIVATE_KEY_PATH")

        if not self.key_id or not key_path:
            raise RuntimeError("Demo credentials missing")

        if self.key_id == os.getenv("KALSHI_API_KEY_ID"):
            raise RuntimeError("Production key rejected")

        if "-----BEGIN" in key_path or "\n" in key_path:
            raise ValueError("Demo key setting must point to a private key file")
        path = (ROOT / key_path).resolve()

        production_path = os.getenv(
            "KALSHI_PRIVATE_KEY_PATH",
            "keys/kalshi_private.key"
        )

        if path == (ROOT / production_path).resolve():
            raise RuntimeError("Production key file rejected")

        raw = path.read_bytes()

        try:
            self.key = serialization.load_pem_private_key(
                raw, password=None
            )
        except ValueError:
            self.key = serialization.load_ssh_private_key(
                raw, password=None
            )

        self.session = requests.Session()

    @classmethod
    def public(cls):
        client = cls.__new__(cls)
        client.key = None
        client.session = requests.Session()
        return client

    def headers(self, path, method="GET"):
        orders = "/trade-api/v2/portfolio/events/orders"
        allowed_write = (method, path) == ("POST", orders) or (
            method == "DELETE" and re.fullmatch(orders + r"/[A-Za-z0-9_-]{1,80}", path)
        )
        if method != "GET" and not allowed_write:
            raise PermissionError("DEMO_SIGNING_ENDPOINT_NOT_ALLOWED")
        timestamp = str(int(time.time() * 1000))
        message = (
            timestamp + method + path.split("?")[0]
        ).encode()

        if isinstance(self.key, ed25519.Ed25519PrivateKey):
            signature = self.key.sign(message)

        elif isinstance(self.key, rsa.RSAPrivateKey):
            signature = self.key.sign(
                message,
                padding.PSS(
                    mgf=padding.MGF1(hashes.SHA256()),
                    salt_length=padding.PSS.DIGEST_LENGTH
                ),
                hashes.SHA256()
            )
        else:
            raise RuntimeError("Unsupported key type")

        return {
            "KALSHI-ACCESS-KEY": self.key_id,
            "KALSHI-ACCESS-TIMESTAMP": timestamp,
            "KALSHI-ACCESS-SIGNATURE":
                base64.b64encode(signature).decode()
        }

    def get(self, endpoint, params=None):
        allowed = {
            "/portfolio/balance",
            "/portfolio/positions",
            "/portfolio/orders",
            "/portfolio/fills",
            "/portfolio/settlements",
            "/portfolio/intra_exchange_instance_transfers",
            "/portfolio/subaccounts/transfers",
            "/series/KXETH15M",
            "/markets",
            "/exchange/status"
        }

        if endpoint not in allowed and not re.fullmatch(
            r"/markets/KXETH15M-[A-Z0-9-]+(?:/orderbook)?", endpoint
        ):
            raise PermissionError("Endpoint not allowed")

        path = "/trade-api/v2" + endpoint
        public_endpoint = endpoint.startswith(("/markets", "/series", "/exchange"))
        if self.key is None and not public_endpoint:
            raise PermissionError("AUTHENTICATED_DEMO_READ_REQUIRED")
        headers = {} if public_endpoint else self.headers(path)
        if endpoint.endswith("/orderbook"):
            headers["Cache-Control"] = "no-cache"

        response = self.session.get(
            self.BASE_URL + path,
            headers=headers,
            params=params,
            timeout=15,
            allow_redirects=False
        )

        if endpoint.endswith("/orderbook") and (
            response.elapsed.total_seconds() > 3
            or int(response.headers.get("Age", "0")) > 3
        ):
            raise RuntimeError("STALE_DEMO_BOOK")

        if response.status_code != 200:
            raise RuntimeError(
                f"DEMO_API_HTTP_{response.status_code}"
            )

        return response.json()

if __name__ == "__main__":
    client = DemoClient()

    balance = client.get("/portfolio/balance")

    print("PASS: Demo authentication")
    print("PASS: Demo balance retrieved")
    print(json.dumps(balance, indent=2))

    markets = client.get(
        "/markets",
        {
            "series_ticker": "KXETH15M",
            "status": "open",
            "limit": 10
        }
    )

    print("Open demo ETH markets:",
          len(markets.get("markets", [])))

    for market in markets.get("markets", []):
        print(market.get("ticker"))

    print("Environment: DEMO")
    print("Production requests: 0")
    print("Orders placed: 0")
