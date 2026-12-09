
from decimal import Decimal
from src.persistent_fill_reconciliation import (
    PersistentFillReconciliation,
)
from src.fractional_transactions import (
    FractionalTransactions,
)


class PortfolioBridge:

    def __init__(self, journal_path, portfolio_path):
        self.journal = PersistentFillReconciliation(
            journal_path
        )

        self.portfolio = FractionalTransactions(
            portfolio_path
        )

    def apply_purchase(self, client_id, account_id):

        order = self.journal.get(client_id)

        if not order or order["state"] != "RECONCILED":
            raise RuntimeError("ORDER_NOT_RECONCILED")

        if order["action"] != "BUY":
            raise PermissionError("BUY_ONLY")

        if not str(order["exchange_order_id"]).startswith("sim-"):
            raise PermissionError("SIMULATION_ONLY")

        with self.journal.transaction() as db:
            fills = db.execute(
                '''
                SELECT * FROM live_fills
                WHERE client_order_id=?
                ''',
                (client_id,),
            ).fetchall()

        quantity = sum(
            (Decimal(f["quantity"]) for f in fills),
            Decimal(0),
        )

        gross = sum(
            (
                Decimal(f["quantity"])
                * Decimal(f["price"])
                for f in fills
            ),
            Decimal(0),
        )

        fees = sum(
            (Decimal(f["fee"]) for f in fills),
            Decimal(0),
        )

        if quantity == 0:
            return {
                "status": "NO_FILL",
                "mode": "simulation",
            }

        event_id = "journal:" + client_id
        position_id = "position:" + client_id

        with self.portfolio.transaction() as db:
            existing = db.execute(
                '''
                SELECT * FROM fractional_ledger
                WHERE event_id=?
                ''',
                (event_id,),
            ).fetchone()

            if existing:
                if (
                    existing["account_id"] != account_id
                    or existing["position_id"] != position_id
                    or existing["event_type"] != "PURCHASE"
                    or Decimal(existing["quantity"]) != quantity
                    or Decimal(existing["fee"]) != fees
                    or Decimal(existing["cash_change"])
                        != -(gross + fees)
                ):
                    raise RuntimeError("LEDGER_CONFLICT")

                return {
                    "status": "ALREADY_APPLIED",
                    "mode": "simulation",
                }

        result = self.portfolio.purchase(
            event_id,
            account_id,
            position_id,
            order["ticker"],
            order["side"],
            quantity,
            gross / quantity,
            fees,
        )

        audit = self.portfolio.reconcile(account_id)

        if not audit["reconciled"]:
            raise RuntimeError("PORTFOLIO_AUDIT_FAILED")

        return {
            "status": "APPLIED",
            "purchase": result,
            "accounting": audit,
            "mode": "simulation",
            "live_submission_authorized": False,
        }
