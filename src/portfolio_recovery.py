
from pathlib import Path
from decimal import Decimal
from src.portfolio_bridge import PortfolioBridge


class PortfolioRecovery(PortfolioBridge):

    def __init__(self, journal_path, portfolio_path):

        journal_path = Path(journal_path).resolve()
        portfolio_path = Path(portfolio_path).resolve()

        root = Path(__file__).resolve().parents[1]

        for path in (journal_path, portfolio_path):
            if path.is_relative_to(root):
                raise PermissionError(
                    "Isolated simulation databases required"
                )

        if journal_path == portfolio_path:
            raise ValueError("Separate databases required")

        super().__init__(journal_path, portfolio_path)

    def recover(self, account_id):

        self.journal.recover_interrupted()

        unresolved = self.journal.unresolved()

        if unresolved:
            return {
                "ready": False,
                "reason": "UNRESOLVED_ORDERS",
                "unresolved": len(unresolved),
                "live_trading_enabled": False,
            }

        with self.journal.transaction() as db:
            orders = db.execute(
                '''
                SELECT client_order_id
                FROM live_orders
                WHERE state='RECONCILED'
                ORDER BY created_at, client_order_id
                '''
            ).fetchall()

        applied = 0
        existing = 0
        unfilled = 0

        try:
            for order in orders:

                result = self.apply_purchase(
                    order["client_order_id"],
                    account_id,
                )

                status = result["status"]

                if status == "APPLIED":
                    applied += 1
                elif status == "ALREADY_APPLIED":
                    existing += 1
                elif status == "NO_FILL":
                    unfilled += 1
                else:
                    raise RuntimeError(
                        "UNKNOWN_ACCOUNTING_STATUS"
                    )

            audit = self.portfolio.reconcile(account_id)

            if not audit["reconciled"]:
                raise RuntimeError(
                    "ACCOUNTING_RECONCILIATION_FAILED"
                )

            with self.portfolio.transaction() as db:
                open_positions = db.execute(
                    '''
                    SELECT COUNT(*)
                    FROM fractional_positions
                    WHERE account_id=?
                    AND status='OPEN'
                    ''',
                    (account_id,),
                ).fetchone()[0]

            safety = self.journal.status()

            ready = (
                not safety["halted"]
                and safety["unresolved_orders"] == 0
                and open_positions == 0
                and Decimal(audit["available_cash"]) > 0
            )

            return {
                "ready": ready,
                "reason": (
                    "ACCOUNTING_READY"
                    if ready else "ENTRY_BLOCKED"
                ),
                "recovered_purchases": applied,
                "existing_purchases": existing,
                "unfilled_orders": unfilled,
                "available_cash": audit["available_cash"],
                "realized_profit": audit["realized_profit"],
                "open_positions": open_positions,
                "safety_halted": safety["halted"],
                "mode": "isolated_simulation",
                "live_trading_enabled": False,
                "order_placed": False,
            }

        except Exception:
            self.journal.halt(
                "PORTFOLIO_RECOVERY_FAILED"
            )
            raise
