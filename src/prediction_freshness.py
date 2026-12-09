"""Shared entry and dashboard gate for completed-minute V4 observations."""
import re
from datetime import timedelta
from decimal import Decimal, InvalidOperation

from src.demo_accounting import timestamp

PUBLICATION_DELAY = timedelta(seconds=10)
SERIES = re.compile(r"KXETH15M-[A-Z0-9-]+")


def current_prediction(record, now):
    if (
        record.get("ready") is not True or record.get("prediction_parity_passed") is not True
        or record.get("mode") != "paper" or record.get("live_trading_enabled") is not False
    ):
        return False
    try:
        start, decision, generated, end = (
            timestamp(record[key]) for key in ("contract_start", "decision_time", "timestamp", "contract_end")
        )
        p = Decimal(str(record["probability_combined"]))
        return (
            SERIES.fullmatch(record["ticker"]) is not None and p.is_finite() and 0 <= p <= 1
            and end - start == timedelta(minutes=15)
            and start.minute % 15 == 0 and start.second == start.microsecond == 0
            and start < decision <= generated <= now < end
            and now - generated <= timedelta(seconds=60)
            and decision == (now - PUBLICATION_DELAY).replace(second=0, microsecond=0)
        )
    except (KeyError, TypeError, ValueError, InvalidOperation):
        return False
