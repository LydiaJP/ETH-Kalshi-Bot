
import argparse
import json
import time

from decimal import Decimal
from uuid import uuid4

from src.kalshi_auth import KalshiAuth


def balances(client):
    for attempt in range(5):
        try:
            data = client.get_balance()
            break
        except RuntimeError as error:
            if "HTTP 429" not in str(error) or attempt == 4:
                raise
            delay = 15 * (attempt + 1)
            print(f"Rate limited. Waiting {delay} seconds.")
            time.sleep(delay)
    return {
        int(row["exchange_index"]): Decimal(row["balance"])
        for row in data["balance_breakdown"]
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--amount", required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if args.execute:
        parser.error("Production transfers are disabled.")

    amount = Decimal(args.amount)

    if not amount.is_finite() or amount <= 0:
        raise ValueError("Invalid transfer amount")

    units = amount * 10000

    if units != units.to_integral_value():
        raise ValueError("Maximum precision is four decimal places")

    client = KalshiAuth()
    before = balances(client)

    if amount > before[0]:
        raise RuntimeError("Insufficient source balance")

    payload = {
        "source": "event_contract",
        "destination": "event_contract",
        "amount": int(units),
        "client_transfer_id": str(uuid4()),
        "source_exchange_shard": 0,
        "destination_exchange_shard": 2,
        "source_subaccount": 0,
        "destination_subaccount": 0,
    }

    print("Source exchange: 0")
    print("Destination exchange: 2")
    print("Transfer amount: $" + str(amount))
    print("Source balance: $" + str(before[0]))
    print("Crypto balance: $" + str(before[2]))
    print("Expected crypto balance: $" + str(before[2] + amount))
    print(json.dumps(payload, indent=4))

    print("PREVIEW ONLY: No funds transferred.")


if __name__ == "__main__":
    main()
