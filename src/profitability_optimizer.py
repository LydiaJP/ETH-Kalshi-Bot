
import json
from pathlib import Path
from itertools import product

import numpy as np
import pandas as pd


class ProfitabilityOptimizer:
    OUTPUT = Path("data/profitability")
    TARGET = 100.0

    CAPITALS = [2.533, 17.0232]
    ALLOCATIONS = [0.02, 0.05, 0.08]
    EDGES = [0.05, 0.075, 0.10, 0.15]

    KELLY = 0.25
    SLIPPAGE = 0.01
    FEE_RATE = 0.07

    MODELS = [
        "raw_market",
        "calibrated_market",
        "eth_only",
        "kalshi_only",
        "combined",
        "market_correction",
        "blend_25",
        "blend_50",
        "blend_75",
    ]

    def load_data(self):
        df = pd.read_csv(
            "data/holdout_predictions_v4.csv"
        )

        for column in [
            "timestamp",
            "contract_end",
        ]:
            df[column] = pd.to_datetime(
                df[column], utc=True
            )

        df = df.sort_values(
            ["timestamp", "ticker"]
        ).reset_index(drop=True)

        df = df.drop_duplicates(
            ["ticker", "timestamp"]
        )

        raw = df["probability_raw_market"]
        combined = df["probability_combined"]

        for weight in [25, 50, 75]:
            w = weight / 100
            df[f"probability_blend_{weight}"] = (
                raw * (1 - w) + combined * w
            )

        df["next_timestamp"] = (
            df.groupby("ticker")["timestamp"].shift(-1)
        )

        for side in ["yes", "no"]:
            column = f"kalshi_{side}_ask"

            df[f"next_{side}_ask"] = (
                df.groupby("ticker")[column].shift(-1)
            )

        valid = (
            df["next_timestamp"] - df["timestamp"]
        ).dt.total_seconds().eq(60)

        df = df[
            valid
            & (
                df["contract_end"]
                - df["next_timestamp"]
            ).dt.total_seconds().gt(60)
        ].copy()

        return df.sort_values(["next_timestamp", "ticker"]).reset_index(drop=True)

    @classmethod
    def fee(cls, quantity, price):
        return np.ceil(
            cls.FEE_RATE
            * quantity
            * price
            * (1 - price)
            * 100
            - 1e-10
        ) / 100

    def size(
        self,
        cash,
        probability,
        price,
        allocation,
        edge,
        daily_remaining,
        total_remaining,
    ):
        if not (
            0 < price < 1
            and 0.5 <= probability <= 1
        ):
            return None

        if probability - price < edge:
            return None

        unit_cost = price + self.fee(1, price)

        if unit_cost >= 1:
            return None

        kelly = max(
            0,
            (probability - unit_cost) / (1 - unit_cost),
        )

        budget = min(
            cash,
            cash * allocation,
            cash * self.KELLY * kelly,
            daily_remaining,
            total_remaining,
        )

        if budget <= 0:
            return None

        units = int(
            np.floor(budget / price * 100)
        )

        while units > 0:
            quantity = units / 100
            fee = self.fee(quantity, price)
            cost = quantity * price + fee
            expected = quantity * probability - cost

            if (
                cost <= budget + 1e-10
                and expected / quantity >= edge
            ):
                return quantity, fee, cost, expected

            units -= 1

        return None

    def simulate(
        self,
        df,
        starting,
        model,
        allocation,
        edge,
        pricing,
    ):
        cash = starting
        peak = starting
        drawdown = 0.0
        exposure_drawdown = 0.0

        floor = starting - min(
            5.0, starting / 3
        )

        daily_limit = min(
            3.0, starting * 0.20
        )

        daily_pnl = {}
        traded = set()
        trades = []

        position = None
        target_days = None
        total_fees = 0.0

        first_time = df["timestamp"].min()
        last_time = df["contract_end"].max()

        def settle():
            nonlocal cash
            nonlocal peak
            nonlocal drawdown
            nonlocal target_days
            nonlocal position

            if position is None:
                return

            payout = (
                position["quantity"]
                if position["won"]
                else 0.0
            )

            profit = payout - position["cost"]
            cash += payout

            day = position["end"].date()

            daily_pnl[day] = (
                daily_pnl.get(day, 0.0) + profit
            )

            peak = max(peak, cash)

            drawdown = max(
                drawdown,
                (peak - cash) / peak,
            )

            position["profit"] = profit
            position["balance_after"] = cash

            trades.append(position)

            if cash >= self.TARGET and target_days is None:
                target_days = (
                    position["end"] - first_time
                ).total_seconds() / 86400

            position = None

        probability_column = f"probability_{model}"

        for row in df.itertuples(index=False):
            now = row.next_timestamp

            if position is not None:
                if now >= position["end"]:
                    settle()
                else:
                    continue

            if row.ticker in traded:
                continue

            if cash <= floor:
                continue

            probability = getattr(
                row, probability_column
            )

            if not np.isfinite(probability):
                continue

            daily_remaining = max(
                0.0,
                min(
                    daily_limit,
                    daily_limit
                    + daily_pnl.get(now.date(), 0.0),
                ),
            )

            total_remaining = max(
                0.0, cash - floor
            )

            candidates = []

            for side in ["yes", "no"]:
                p = (
                    probability
                    if side == "yes"
                    else 1 - probability
                )

                candle_ask = getattr(
                    row, f"kalshi_{side}_ask"
                )

                execution_ask = getattr(
                    row, f"next_{side}_ask"
                )

                if not (
                    np.isfinite(candle_ask)
                    and np.isfinite(execution_ask)
                ):
                    continue

                if pricing == "conservative":
                    price = (
                        max(candle_ask, execution_ask)
                        + self.SLIPPAGE
                    )
                else:
                    price = (
                        execution_ask + self.SLIPPAGE
                    )

                sized = self.size(
                    cash,
                    p,
                    price,
                    allocation,
                    edge,
                    daily_remaining,
                    total_remaining,
                )

                if sized is None:
                    continue

                quantity, fee, cost, expected = sized

                candidates.append({
                    "ticker": row.ticker,
                    "side": side,
                    "quantity": quantity,
                    "price": price,
                    "probability": p,
                    "fee": fee,
                    "cost": cost,
                    "expected_profit": expected,
                    "balance_before": cash,
                    "opened_at": now,
                    "end": row.contract_end,
                    "won": (
                        int(row.target) == 1
                        if side == "yes"
                        else int(row.target) == 0
                    ),
                })

            if not candidates:
                continue

            position = max(
                candidates,
                key=lambda x: x["expected_profit"],
            )

            cash -= position["cost"]
            total_fees += position["fee"]

            exposure_drawdown = max(
                exposure_drawdown,
                (peak - cash) / peak,
            )

            traded.add(row.ticker)

        settle()

        count = len(trades)
        wins = sum(t["won"] for t in trades)

        profits = [
            t["profit"] for t in trades
        ]

        gross_profit = sum(
            p for p in profits if p > 0
        )

        gross_loss = -sum(
            p for p in profits if p < 0
        )

        days = max(
            1,
            (last_time - first_time)
            .total_seconds() / 86400,
        )

        return {
            "starting_balance": starting,
            "model": model,
            "allocation": allocation,
            "minimum_edge": edge,
            "pricing": pricing,
            "ending_balance": cash,
            "net_profit": cash - starting,
            "return_pct": (
                cash / starting - 1
            ) * 100,
            "daily_geometric_return_pct": (
                (cash / starting) ** (1 / days) - 1
            ) * 100,
            "days_observed": days,
            "trades": count,
            "trades_per_day": count / days,
            "win_rate": wins / count if count else 0,
            "maximum_drawdown_pct": drawdown * 100,
            "worst_case_exposure_drawdown_pct": max(
                exposure_drawdown, drawdown
            ) * 100,
            "total_fees": total_fees,
            "profit_factor": (
                gross_profit / gross_loss
                if gross_loss > 0
                else None
            ),
            "average_trade_cost": (
                np.mean([t["cost"] for t in trades])
                if trades else 0
            ),
            "largest_trade_cost": max(
                [t["cost"] for t in trades],
                default=0,
            ),
            "target_reached": target_days is not None,
            "days_to_target": target_days,
            "loss_limit_reached": cash <= floor + 1e-8,
            "live_trading_enabled": False,
        }

    def run(self):
        self.OUTPUT.mkdir(
            parents=True, exist_ok=True
        )

        df = self.load_data()

        if df.empty:
            raise RuntimeError("No valid observations")

        experiments = list(product(
            self.CAPITALS,
            self.MODELS,
            self.ALLOCATIONS,
            self.EDGES,
            ["conservative", "execution_quote"],
        ))

        print("=" * 70)
        print("COMPOUNDED PROFITABILITY OPTIMIZER")
        print("=" * 70)
        print(f"Observations: {len(df):,}")
        print(f"Contracts: {df.ticker.nunique():,}")
        print(f"Experiments: {len(experiments):,}")
        print("Mode: OFFLINE RESEARCH")
        print("Real-money trading: DISABLED")

        results = []

        for i, settings in enumerate(
            experiments, start=1
        ):
            result = self.simulate(df, *settings)
            results.append(result)

            if i % 25 == 0 or i == len(experiments):
                print(
                    f"Completed {i}/{len(experiments)}",
                    flush=True,
                )

        report = pd.DataFrame(results)

        report = report.sort_values(
            "return_pct", ascending=False
        )

        report.to_csv(
            self.OUTPUT / "optimization_results.csv",
            index=False,
        )

        columns = [
            "model",
            "allocation",
            "minimum_edge",
            "pricing",
            "ending_balance",
            "return_pct",
            "trades",
            "win_rate",
            "maximum_drawdown_pct",
            "target_reached",
        ]

        for starting in self.CAPITALS:
            group = report[
                report.starting_balance == starting
            ]

            print(f"\nSTARTING CAPITAL: ${starting}")
            print(group[columns].head(10).to_string(
                index=False
            ))

        summary = {
            "experiments": len(report),
            "profitable": int(
                (report.net_profit > 0).sum()
            ),
            "losing": int(
                (report.net_profit < 0).sum()
            ),
            "no_trades": int(
                (report.trades == 0).sum()
            ),
            "target_reached": int(
                report.target_reached.sum()
            ),
            "research_only": True,
            "live_trading_enabled": False,
        }

        (self.OUTPUT / "summary.json").write_text(
            json.dumps(summary, indent=2),
            encoding="utf-8",
        )

        print("\nSUMMARY")
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    ProfitabilityOptimizer().run()
