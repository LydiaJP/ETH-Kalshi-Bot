
import os
import re

from decimal import Decimal
from pathlib import Path

from src.demo_client import DemoClient
from src.exchange_response import ExchangeResponse
from src.demo_reconciliation import DemoReconciliation
from src.reliable_io import atomic_json, worker_lock, read_json
from src.demo_recovery import recover
from src.trading_control import TradingControl


class DemoExecution:

    HOST = "https://external-api.demo.kalshi.co"
    ENDPOINT = "/trade-api/v2/portfolio/events/orders"
    ROOT = Path("data/demo_execution/orders")

    def __init__(self, client=None, root=None):
        self.client = client if client is not None else DemoClient()
        self.ROOT = Path(root) if root is not None else self.ROOT
        self.reconciliation = DemoReconciliation(self.client)

        if self.client.BASE_URL != self.HOST:
            raise PermissionError("DEMO_HOST_REQUIRED")

        self.ROOT.mkdir(parents=True, exist_ok=True)

    def prepare(self, request):
        payload = dict(request["payload"])
        intent = request["intent"]

        ticker = payload["ticker"]
        client_id = payload["client_order_id"]

        if not re.fullmatch(r"KXETH15M-[A-Z0-9-]+", ticker):
            raise ValueError("INVALID_ETH_TICKER")

        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", client_id):
            raise ValueError("INVALID_CLIENT_ID")

        side = intent["side"]
        action = intent["action"]

        if side not in ("YES", "NO"):
            raise ValueError("INVALID_SIDE")

        if action not in ("BUY", "SELL"):
            raise ValueError("INVALID_ACTION")

        quantity = ExchangeResponse.number(payload["count"])
        price = ExchangeResponse.number(intent["price"])

        if quantity <= 0 or quantity % Decimal("0.01"):
            raise ValueError("INVALID_QUANTITY")

        if not 0 < price < 1:
            raise ValueError("INVALID_PRICE")

        expected_side = (
            "bid"
            if (side, action) in (
                ("YES", "BUY"), ("NO", "SELL")
            )
            else "ask"
        )

        expected_price = (
            price if side == "YES"
            else Decimal(1) - price
        )

        if payload["side"] != expected_side:
            raise ValueError("SIDE_MISMATCH")

        if Decimal(payload["price"]) != expected_price:
            raise ValueError("PRICE_MISMATCH")

        payload["exchange_index"] = 2
        payload["subaccount"] = 0
        payload["cancel_order_on_pause"] = True
        payload["self_trade_prevention_type"] = "taker_at_cross"

        payload["time_in_force"] = (
            "fill_or_kill" if action == "BUY"
            else "immediate_or_cancel"
        )

        payload["reduce_only"] = action == "SELL"

        return {
            "payload": payload,
            "intent": dict(intent)
        }

    def recover_orders(self):
        records = []
        paths = sorted(self.ROOT.glob("*.json"))
        legacy = self.ROOT.parent / "first_buy.json"
        if legacy.exists() and legacy not in paths:
            paths.append(legacy)
        seen = set()
        for path in paths:
            record = read_json(path)
            if not {"request", "state"} <= record.keys():
                if record.get("environment") == "demo" and record.get("state") == "FILLS_VERIFIED":
                    continue  # Legacy reconciliation export, not an intent.
                raise ValueError("INVALID_DEMO_JOURNAL")

            client_id = record["request"]["client_order_id"]
            if client_id in seen:
                raise ValueError("DUPLICATE_JOURNAL_INTENT")
            seen.add(client_id)
            verified = record["state"] == "FILLS_VERIFIED" and "reconciliation" in record
            if not verified and record["state"] != "REJECTED":
                result = recover(path, self.reconciliation)
                if result["state"] == "ORDER_RESTING" and record.get("automated") is True:
                    self.cancel_resting(result)
                    result = recover(path, self.reconciliation)
                if result["state"] == "FILLS_VERIFIED":
                    record.update(state="FILLS_VERIFIED", reconciliation=result)
                    atomic_json(path, record)
                else:
                    record["state"] = result["state"]
            records.append(record)
        return records

    def cancel_resting(self, evidence):
        order_id = evidence["order_id"]
        ticker = evidence["ticker"]
        if (
            self.client.BASE_URL != self.HOST or evidence["state"] != "ORDER_RESTING"
            or not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", order_id)
            or not re.fullmatch(r"KXETH15M-[A-Z0-9-]+", ticker)
        ):
            raise PermissionError("DEMO_CANCEL_IDENTITY_INVALID")

        endpoint = self.ENDPOINT + "/" + order_id
        response = self.client.session.delete(
            self.HOST + endpoint, headers=self.client.headers(endpoint, "DELETE"),
            params={"exchange_index": 2, "subaccount": 0, "market_ticker": ticker},
            timeout=10, allow_redirects=False,
        )
        if response.status_code == 404:
            return  # It may have filled or stopped resting; official reconciliation still applies.
        if response.status_code != 200:
            raise RuntimeError(f"DEMO_CANCEL_HTTP_{response.status_code}")
        result = response.json()
        if result["order_id"] != order_id or result["client_order_id"] != evidence["client_order_id"]:
            raise ValueError("DEMO_CANCEL_IDENTITY_MISMATCH")

    def submit_demo(self, request, authorization=None):
        if authorization != "CONFIRM DEMO ORDER":
            raise PermissionError("DEMO_CONFIRMATION_REQUIRED")

        prepared = self.prepare(request)
        quantity = Decimal(prepared["payload"]["count"])
        intent = prepared["intent"]
        if quantity > Decimal("1.00"):
            raise ValueError("DEMO_TEST_QUANTITY_LIMIT")
        if intent["action"] == "BUY" and quantity * Decimal(intent["price"]) > Decimal("0.20"):
            raise ValueError("DEMO_TEST_COST_LIMIT")

        # Keep the legacy manual path isolated from an armed automated worker.
        control = TradingControl(self.ROOT.parent / "demo_control.db")
        with worker_lock(self.ROOT / "submission.lock"), control.transaction() as db:
            state = db.execute("SELECT * FROM trading_control WHERE id = 1").fetchone()
            if state["enabled"] or state["emergency_stop"] or os.getenv("KALSHI_DEMO_AUTOMATION") == "1":
                raise PermissionError("MANUAL_DEMO_SUBMISSION_LOCKED")
            if any(row["state"] not in ("REJECTED", "FILLS_VERIFIED") for row in self.recover_orders()):
                raise RuntimeError("UNRESOLVED_ORDER_EXISTS")
            result = self._submit_locked(prepared, automated=False)
            return self.confirm(result)

    def _submit_locked(self, prepared, *, automated):
        if self.client.BASE_URL != self.HOST:
            raise PermissionError("DEMO_HOST_REQUIRED")
        payload = prepared["payload"]
        client_id = payload["client_order_id"]
        path = self.ROOT / (client_id + ".json")

        if path.exists():
            return {"state": "DUPLICATE_INTENT", "client_order_id": client_id}

        record = {
            "environment": "demo",
            "state": "SUBMITTING",
            "automated": automated,
            "submitted_at": TradingControl.now(),
            "request": payload,
            "intent": prepared["intent"],
        }
        atomic_json(path, record)

        try:
            response = self.client.session.post(
                self.HOST + self.ENDPOINT,
                headers=self.client.headers(self.ENDPOINT, "POST"),
                json=payload,
                timeout=10,
                allow_redirects=False,
            )
            record["http_status"] = response.status_code
            if response.status_code in (400, 401, 403, 409, 422, 429):
                # A duplicate ID conflict remains uncertain. A documented FOK
                # liquidity rejection is terminal and permits a later decision.
                body = response.json() if response.status_code in (400, 409, 422) else {}
                code = str(body.get("error", {}).get("code", "")).lower()
                if response.status_code in (401, 403, 429) or code in {
                    "invalid_order", "invalid_parameters", "insufficient_balance", "invalid_price",
                    "invalid_order_size", "market_inactive", "trading_is_paused",
                    "exchange_is_paused", "fill_or_kill_insufficient_resting_volume",
                }:
                    record.update(state="REJECTED", error=code or f"HTTP_{response.status_code}")
                    atomic_json(path, record)
                    return {"state": "REJECTED", "client_order_id": client_id, "reason": record["error"]}
            if response.status_code not in (200, 201):
                raise RuntimeError("UNCONFIRMED_DEMO_SUBMISSION")

            record["state"] = "RESPONSE_RECEIVED"
            atomic_json(path, record)
            return {"state": "RESPONSE_RECEIVED", "client_order_id": client_id}
        except Exception as error:
            record.update(state="UNCERTAIN", error=type(error).__name__)
            atomic_json(path, record)
            return {"state": "UNCERTAIN", "client_order_id": client_id}

    def confirm(self, submission):
        if submission["state"] != "RESPONSE_RECEIVED":
            return submission
        client_id = submission["client_order_id"]
        path = self.ROOT / (client_id + ".json")
        record = read_json(path)
        try:
            result = recover(path, self.reconciliation)
            if result["state"] != "FILLS_VERIFIED":
                return {"state": "RECONCILIATION_PENDING", "client_order_id": client_id}
            record.update(state="FILLS_VERIFIED", reconciliation=result)
            atomic_json(path, record)
            return result
        except Exception as error:
            record.update(state="UNCERTAIN", error=type(error).__name__)
            atomic_json(path, record)
            return {"state": "UNCERTAIN", "client_order_id": client_id}

    def execute(self, request):
        prepared = self.prepare(request)

        # Transport remains locked pending integration tests.
        return {
            "state": "DRY_RUN_VALIDATED",
            "environment": "demo",
            "request": prepared,
            "submission_enabled": False,
            "order_placed": False
        }


if __name__ == "__main__":
    print("Demo execution transport installed")
    print("Submission: LOCKED")
    print("Production transport: NOT AVAILABLE")
