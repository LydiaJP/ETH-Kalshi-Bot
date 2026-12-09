"""Inspect the production read-only control plane without transmitting orders."""
import json
import sqlite3

from src.account_exposure import AccountExposureAudit
from src.kalshi_auth import KalshiAuth
from src.live_order_journal import LiveOrderJournal


def report():
    checks = {"production_submission_enabled": False, "production_transfers_enabled": False}
    # This deliberate negative check requires neither key material nor network access.
    adapter = KalshiAuth.__new__(KalshiAuth)
    for method in ("POST", "DELETE"):
        try:
            adapter.create_headers("/trade-api/v2/portfolio/events/orders", method)
        except PermissionError:
            checks[f"production_{method.lower()}_signing_blocked"] = True
        else:
            checks[f"production_{method.lower()}_signing_blocked"] = False
    try:
        journal = LiveOrderJournal().status()
        checks.update(journal_present=True, journal_halted=journal["halted"],
                      unresolved_orders=journal["unresolved_orders"])
    except (OSError, RuntimeError, ValueError, sqlite3.Error):
        checks.update(journal_present=False, journal_halted=None, unresolved_orders=None)
    try:
        audit = AccountExposureAudit().run()
        checks["read_only_account_verified"] = audit["audit_passed"]
        checks["account_checks"] = audit["blockers"]
    except (OSError, RuntimeError, ValueError, KeyError, sqlite3.Error):
        checks["read_only_account_verified"] = False
        checks["account_checks"] = ["READ_ONLY_ACCOUNT_OR_JOURNAL_UNAVAILABLE"]
    return checks


if __name__ == "__main__":
    print(json.dumps(report(), indent=2))
