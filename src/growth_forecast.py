
import json
import sqlite3

from pathlib import Path
from datetime import datetime, timezone
from uuid import uuid4


class GrowthForecast:

    ROOT = Path("data/realtime_portfolios")
    DATABASE = ROOT / "portfolios.db"
    OUTPUT = ROOT / "growth_forecast.json"

    TARGETS = [100, 250, 500, 1000]
    MINIMUM_TRADES = 100
    MINIMUM_DAYS = 30
    ALLOCATION = 0.10

    def run(self):

        if not self.DATABASE.exists():
            raise RuntimeError("Portfolio database unavailable")

        connection = sqlite3.connect(
            self.DATABASE.resolve().as_uri() + "?mode=ro",
            uri=True,
            timeout=10,
        )

        connection.row_factory = sqlite3.Row

        reports = []

        try:

            connection.execute("BEGIN")

            accounts = connection.execute(
                "SELECT * FROM fractional_accounts"
            ).fetchall()

            for account in accounts:

                account_id = account["account_id"]

                starting = float(account["starting_cash"])
                cash = float(account["available_cash"])
                profit = float(account["realized_profit"])

                positions = connection.execute(
                    """
                    SELECT *
                    FROM fractional_positions
                    WHERE account_id=?
                    """,
                    (account_id,),
                ).fetchall()

                closed = [
                    p for p in positions
                    if p["status"] == "CLOSED"
                ]

                opened = [
                    p for p in positions
                    if p["status"] == "OPEN"
                ]

                reserved = sum(
                    float(p["remaining_cost_basis"])
                    for p in opened
                )

                profits = [
                    float(p["realized_profit"])
                    for p in closed
                ]

                gross_profit = sum(
                    p for p in profits if p > 0
                )

                gross_loss = abs(sum(
                    p for p in profits if p < 0
                ))

                wins = sum(
                    p > 0 for p in profits
                )

                days = len({
                    p["updated_at"][:10]
                    for p in closed
                })

                equity = cash + reserved

                factor = (
                    gross_profit / gross_loss
                    if gross_loss > 0 else None
                )

                enough_data = (
                    len(closed) >= self.MINIMUM_TRADES
                    and days >= self.MINIMUM_DAYS
                )

                reasons = []

                if len(closed) < self.MINIMUM_TRADES:
                    reasons.append(
                        "Insufficient settled trades"
                    )

                if days < self.MINIMUM_DAYS:
                    reasons.append(
                        "Insufficient trading days"
                    )

                if profit <= 0:
                    reasons.append(
                        "Positive profitability not demonstrated"
                    )

                if factor is None or factor < 1.10:
                    reasons.append(
                        "Profit factor not qualified"
                    )

                milestones = []

                for target in self.TARGETS:

                    milestones.append({
                        "target": target,
                        "progress_pct": (
                            equity / target * 100
                        ),
                        "remaining_amount": max(
                            0, target - equity
                        ),
                        "reached_at_cost": equity >= target,
                        "required_growth_pct": (
                            max(
                                0,
                                (target / equity - 1) * 100
                            )
                            if equity > 0 else None
                        ),
                        "allocation_ceiling_at_target": (
                            target * self.ALLOCATION
                        ),
                        "probability_of_reaching": None,
                        "estimated_days": None,
                    })

                reports.append({
                    "account_id": account_id,
                    "starting_balance": starting,
                    "available_cash": cash,
                    "equity_at_cost": equity,
                    "realized_profit": profit,
                    "return_pct": profit / starting * 100,
                    "closed_trades": len(closed),
                    "open_positions": len(opened),
                    "trading_days": days,
                    "win_rate": (
                        wins / len(closed)
                        if closed else None
                    ),
                    "profit_factor": factor,
                    "allocation_ceiling": (
                        cash * self.ALLOCATION
                    ),
                    "minimum_trades": self.MINIMUM_TRADES,
                    "minimum_days": self.MINIMUM_DAYS,
                    "sample_requirements_met": enough_data,
                    "forecast_status": (
                        "AWAITING_VALIDATION"
                        if enough_data and not reasons
                        else "INSUFFICIENT_EVIDENCE"
                    ),
                    "forecast_available": False,
                    "reasons": reasons,
                    "milestones": milestones,
                    "compound_profits": True,
                    "stop_at_target": False,
                    "live_trading_enabled": False,
                })

        finally:

            connection.close()

        reports.sort(
            key=lambda row: row["return_pct"],
            reverse=True,
        )

        result = {
            "timestamp": datetime.now(
                timezone.utc
            ).isoformat(),
            "portfolio_count": len(reports),
            "closed_trades": sum(
                p["closed_trades"] for p in reports
            ),
            "sample_requirements_met": sum(
                p["sample_requirements_met"]
                for p in reports
            ),
            "forecasts_available": 0,
            "targets": self.TARGETS,
            "portfolios": reports,
            "research_only": True,
            "profitability_verified": False,
            "live_trading_enabled": False,
        }

        temporary = self.ROOT / f"{uuid4().hex}.tmp"

        try:

            temporary.write_text(
                json.dumps(
                    result,
                    indent=2,
                    allow_nan=False,
                ),
                encoding="utf-8",
            )

            temporary.replace(self.OUTPUT)

        finally:

            temporary.unlink(missing_ok=True)

        print("=" * 65)
        print("CAPITAL GROWTH FORECAST")
        print("=" * 65)

        for row in reports:

            print(
                f"{row['account_id']} | "
                f"Equity ${row['equity_at_cost']:.4f} | "
                f"Return {row['return_pct']:+.2f}% | "
                f"Trades {row['closed_trades']} | "
                f"{row['forecast_status']}"
            )

        print("\n=== SUMMARY ===")

        print("Portfolios:", len(reports))
        print("Closed trades:", result["closed_trades"])
        print("Forecasts available:", 0)
        print("Milestones:", self.TARGETS)
        print("Automatic compounding: ENABLED")
        print("Stop at $100: FALSE")
        print("Real-money trading: DISABLED")
        print("Output:", self.OUTPUT)

        return result


if __name__ == "__main__":

    GrowthForecast().run()
