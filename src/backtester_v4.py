import math
import time
import numpy as np
import pandas as pd
import yaml

from pathlib import Path


class CapitalBacktesterV4:

    STRATEGIES = {
        "A": {"confidence": 0.65, "edge": 0.02},
        "B": {"confidence": 0.50, "edge": 0.10},
        "C": {"confidence": 0.65, "edge": 0.05},
        "D": {"confidence": 0.50, "edge": 0.08}
    }

    SIZING_METHODS = [
        "single_contract",
        "fixed_budget",
        "adaptive"
    ]

    SLIPPAGE_LEVELS = [
        0.00, 0.01, 0.02, 0.05
    ]

    FEE_RATE = 0.07

    def __init__(self):

        with open("config.yaml", "r") as file:
            config = yaml.safe_load(file)

        self.starting_balance = float(
            config["account"]["starting_balance"]
        )

        self.target_balance = float(
            config["account"]["target_balance"]
        )

        self.stop_at_target = config["account"].get(
            "stop_at_target", True
        )

        self.max_trade = float(
            config["risk"]["max_trade_amount"]
        )

        self.max_daily_loss = float(
            config["risk"]["max_daily_loss"]
        )

        self.max_total_loss = float(
            config["risk"]["max_total_loss"]
        )

        self.minimum_balance = (
            self.starting_balance - self.max_total_loss
        )

        self.directory = Path("data/backtesting_v4")

        self.directory.mkdir(
            parents=True,
            exist_ok=True
        )

    def load_data(self):

        df = pd.read_csv(
            "data/holdout_predictions_v4.csv"
        )

        required = [
            "ticker",
            "timestamp",
            "contract_start",
            "contract_end",
            "settlement_ts",
            "target",
            "probability_market_correction",
            "kalshi_yes_ask",
            "kalshi_no_ask"
        ]

        missing = set(required) - set(df.columns)

        if missing:
            raise RuntimeError(
                f"Missing columns: {missing}"
            )

        for column in [
            "timestamp",
            "contract_start",
            "contract_end",
            "settlement_ts"
        ]:
            df[column] = pd.to_datetime(
                df[column], utc=True
            )

        if df.duplicated(
            ["ticker", "timestamp"]
        ).any():
            raise RuntimeError(
                "Duplicate observations detected."
            )

        if not df["target"].isin([0, 1]).all():
            raise RuntimeError("Invalid targets.")

        df = df[
            (df["timestamp"] > df["contract_start"])
            & (df["timestamp"] < df["contract_end"])
            & (df["settlement_ts"] >= df["contract_end"])
            & df["probability_market_correction"].between(0, 1)
            & df["kalshi_yes_ask"].between(0, 1)
            & df["kalshi_no_ask"].between(0, 1)
        ].copy()

        return df.sort_values(
            "timestamp"
        ).reset_index(drop=True)

    def calculate_fee(self, quantity, price):

        raw_fee = (
            self.FEE_RATE
            * quantity
            * price
            * (1 - price)
        )

        return math.ceil(
            raw_fee * 100 - 1e-10
        ) / 100

    def calculate_quantity(
        self, budget, price, sizing
    ):

        if price <= 0 or price >= 1:
            return 0

        quantity = int(
            math.floor(budget / price)
        )

        if sizing == "single_contract":
            quantity = min(quantity, 1)

        while quantity > 0:

            cost = (
                quantity * price
                + self.calculate_fee(quantity, price)
            )

            if cost <= budget + 1e-9:
                return quantity

            quantity -= 1

        return 0

    def prepare_signals(
        self, df, strategy, slippage
    ):

        confidence = strategy["confidence"]
        minimum_edge = strategy["edge"]

        data = df.copy()

        probability = data[
            "probability_market_correction"
        ]

        yes_ask = data["kalshi_yes_ask"]
        no_ask = data["kalshi_no_ask"]

        yes_fee = np.ceil(
            self.FEE_RATE
            * yes_ask
            * (1 - yes_ask)
            * 100
            - 1e-10
        ) / 100

        no_fee = np.ceil(
            self.FEE_RATE
            * no_ask
            * (1 - no_ask)
            * 100
            - 1e-10
        ) / 100

        yes_edge = probability - yes_ask - yes_fee

        no_edge = (
            1 - probability - no_ask - no_fee
        )

        yes_valid = (
            (probability >= confidence)
            & (yes_edge >= minimum_edge)
            & (yes_ask > 0)
            & (yes_ask < 1)
        )

        no_valid = (
            ((1 - probability) >= confidence)
            & (no_edge >= minimum_edge)
            & (no_ask > 0)
            & (no_ask < 1)
        )

        choose_yes = yes_valid & (
            ~no_valid | (yes_edge >= no_edge)
        )

        choose_no = no_valid & (
            ~yes_valid | (no_edge > yes_edge)
        )

        data["side"] = np.select(
            [choose_yes, choose_no],
            ["YES", "NO"],
            default="NONE"
        )

        data["signal_probability"] = np.where(
            data["side"] == "YES",
            probability,
            1 - probability
        )

        data["signal_price"] = np.where(
            data["side"] == "YES",
            yes_ask,
            no_ask
        )

        data["signal_edge"] = np.where(
            data["side"] == "YES",
            yes_edge,
            no_edge
        )

        signals = data[
            data["side"] != "NONE"
        ].sort_values(
            "timestamp"
        ).drop_duplicates(
            "ticker", keep="first"
        ).copy()

        signals["execution_time"] = (
            signals["timestamp"]
            + pd.Timedelta(minutes=1)
        )

        quotes = df[[
            "ticker",
            "timestamp",
            "kalshi_yes_ask",
            "kalshi_no_ask"
        ]].rename(columns={
            "timestamp": "execution_time",
            "kalshi_yes_ask": "execution_yes_ask",
            "kalshi_no_ask": "execution_no_ask"
        })

        signals = signals.merge(
            quotes,
            on=["ticker", "execution_time"],
            how="left",
            validate="one_to_one"
        )

        signals["execution_quote"] = np.where(
            signals["side"] == "YES",
            signals["execution_yes_ask"],
            signals["execution_no_ask"]
        )

        signals["entry_price"] = (
            signals["execution_quote"] + slippage
        )

        signals["execution_fee"] = np.ceil(
            self.FEE_RATE
            * signals["entry_price"]
            * (1 - signals["entry_price"])
            * 100
            - 1e-10
        ) / 100

        signals["execution_edge"] = (
            signals["signal_probability"]
            - signals["entry_price"]
            - signals["execution_fee"]
        )

        signals = signals[
            (signals["execution_time"] < signals["contract_end"])
            & (signals["execution_quote"] > 0)
            & (signals["execution_quote"] < 1)
            & (signals["entry_price"] > 0)
            & (signals["entry_price"] < 1)
            & (signals["execution_edge"] >= minimum_edge)
        ].copy()

        return signals.sort_values(
            "execution_time"
        ).reset_index(drop=True)

    def get_budget(
        self,
        balance,
        probability,
        price,
        sizing,
        daily_remaining
    ):

        total_remaining = max(
            0,
            balance - self.minimum_balance
        )

        budget = min(
            balance,
            self.max_trade,
            daily_remaining,
            total_remaining
        )

        if sizing == "adaptive":

            # Conservative quarter-Kelly estimate.
            # This is a research heuristic, not
            # a guarantee of optimal position sizing.

            unit_cost = (
                price + self.calculate_fee(1, price)
            )

            if unit_cost >= 1:
                return 0

            kelly = max(
                0,
                (probability - unit_cost)
                / (1 - unit_cost)
            )

            adaptive_budget = balance * min(
                0.25 * kelly,
                0.05
            )

            budget = min(
                budget,
                adaptive_budget
            )

        return max(0, budget)

    def simulate(
        self,
        signals,
        strategy_name,
        sizing,
        slippage
    ):

        balance = self.starting_balance
        peak_balance = balance

        maximum_drawdown = 0.0
        maximum_drawdown_pct = 0.0

        winning_streak = 0
        losing_streak = 0

        longest_winning_streak = 0
        longest_losing_streak = 0

        daily_pnl = {}
        daily_start_balance = {}

        next_available_time = None

        ledger = []

        skipped_capital = 0
        skipped_daily_limit = 0
        skipped_open_position = 0
        skipped_edge = 0

        stop_reason = "End of historical dataset"

        minimum_edge = self.STRATEGIES[
            strategy_name
        ]["edge"]

        for row in signals.itertuples(index=False):

            if (
                self.stop_at_target
                and balance >= self.target_balance
            ):
                stop_reason = "Target reached"
                break

            if balance <= self.minimum_balance + 1e-9:
                stop_reason = "Maximum total loss reached"
                break

            if (
                next_available_time is not None
                and row.execution_time < next_available_time
            ):
                skipped_open_position += 1
                continue

            # Daily P&L uses UTC settlement dates.
            # Reserve the full potential loss before entry.

            day = row.settlement_ts.date()

            if day not in daily_pnl:
                daily_pnl[day] = 0.0
                daily_start_balance[day] = balance

            daily_remaining = min(
                self.max_daily_loss,
                max(
                    0,
                    self.max_daily_loss + daily_pnl[day]
                )
            )

            if daily_remaining <= 1e-9:
                skipped_daily_limit += 1
                continue

            price = float(row.entry_price)

            probability = float(
                row.signal_probability
            )

            budget = self.get_budget(
                balance,
                probability,
                price,
                sizing,
                daily_remaining
            )

            quantity = self.calculate_quantity(
                budget,
                price,
                sizing
            )

            if quantity < 1:
                skipped_capital += 1
                continue

            fee = self.calculate_fee(
                quantity, price
            )

            cost = quantity * price + fee

            actual_edge = (
                probability
                - price
                - fee / quantity
            )

            if actual_edge < minimum_edge:
                skipped_edge += 1
                continue

            won = (
                row.target == 1
                if row.side == "YES"
                else row.target == 0
            )

            payout = float(quantity) if won else 0.0

            profit = payout - cost

            balance_before = balance

            # No new trade is permitted until
            # the current position has settled.

            balance = round(
                balance + profit, 8
            )

            next_available_time = row.settlement_ts

            daily_pnl[day] += profit

            peak_balance = max(
                peak_balance, balance
            )

            drawdown = peak_balance - balance

            drawdown_pct = (
                drawdown / peak_balance
                if peak_balance > 0
                else 0
            )

            maximum_drawdown = max(
                maximum_drawdown,
                drawdown
            )

            maximum_drawdown_pct = max(
                maximum_drawdown_pct,
                drawdown_pct
            )

            if won:

                winning_streak += 1
                losing_streak = 0

            else:

                losing_streak += 1
                winning_streak = 0

            longest_winning_streak = max(
                longest_winning_streak,
                winning_streak
            )

            longest_losing_streak = max(
                longest_losing_streak,
                losing_streak
            )

            ledger.append({

                "strategy": strategy_name,
                "sizing": sizing,
                "slippage": slippage,
                "ticker": row.ticker,
                "signal_time": row.timestamp,
                "execution_time": row.execution_time,
                "settlement_time": row.settlement_ts,
                "side": row.side,
                "probability": probability,
                "signal_price": row.signal_price,
                "entry_price": price,
                "expected_edge": actual_edge,
                "quantity": quantity,
                "fee": fee,
                "cost": cost,
                "payout": payout,
                "won": won,
                "profit": profit,
                "balance_before": balance_before,
                "balance_after": balance,
                "drawdown": drawdown,
                "drawdown_pct": drawdown_pct,
                "minutes_remaining": (
                    row.contract_end
                    - row.execution_time
                ).total_seconds() / 60
            })

        trades = pd.DataFrame(ledger)

        if balance >= self.target_balance:
            stop_reason = "Target reached"

        elif balance <= self.minimum_balance + 1e-9:
            stop_reason = "Maximum total loss reached"

        total_trades = len(trades)

        if total_trades:

            wins = int(trades["won"].sum())

            total_fees = trades["fee"].sum()

            total_cost = trades["cost"].sum()

            total_contracts = int(
                trades["quantity"].sum()
            )

            gross_profit = trades.loc[
                trades["profit"] > 0,
                "profit"
            ].sum()

            gross_loss = -trades.loc[
                trades["profit"] < 0,
                "profit"
            ].sum()

            profit_factor = (
                gross_profit / gross_loss
                if gross_loss > 0
                else np.inf
            )

            average_trade_cost = (
                trades["cost"].mean()
            )

            average_edge = (
                trades["expected_edge"].mean()
            )

            average_capital_utilization = (
                trades["cost"]
                / trades["balance_before"]
            ).mean()

        else:

            wins = 0
            total_fees = 0.0
            total_cost = 0.0
            total_contracts = 0
            profit_factor = 0.0
            average_trade_cost = 0.0
            average_edge = 0.0
            average_capital_utilization = 0.0

        net_profit = (
            balance - self.starting_balance
        )

        summary = {

            "strategy": strategy_name,
            "sizing": sizing,
            "confidence": self.STRATEGIES[
                strategy_name
            ]["confidence"],
            "minimum_edge": minimum_edge,
            "slippage": slippage,
            "starting_balance": self.starting_balance,
            "ending_balance": balance,
            "net_profit": net_profit,
            "account_roi": (
                net_profit / self.starting_balance
            ),
            "eligible_signals": len(signals),
            "trades": total_trades,
            "contracts_purchased": total_contracts,
            "wins": wins,
            "losses": total_trades - wins,
            "win_rate": (
                wins / total_trades
                if total_trades else 0
            ),
            "total_fees": total_fees,
            "total_cost": total_cost,
            "profit_factor": profit_factor,
            "maximum_drawdown": maximum_drawdown,
            "maximum_drawdown_pct": maximum_drawdown_pct,
            "longest_winning_streak": longest_winning_streak,
            "longest_losing_streak": longest_losing_streak,
            "average_trade_cost": average_trade_cost,
            "average_expected_edge": average_edge,
            "average_capital_utilization": (
                average_capital_utilization
            ),
            "profitable_days": sum(
                pnl > 0 for pnl in daily_pnl.values()
            ),
            "losing_days": sum(
                pnl < 0 for pnl in daily_pnl.values()
            ),
            "skipped_capital": skipped_capital,
            "skipped_daily_limit": skipped_daily_limit,
            "skipped_open_position": skipped_open_position,
            "skipped_edge": skipped_edge,
            "target_reached": (
                balance >= self.target_balance
            ),
            "stop_reason": stop_reason
        }

        daily_records = []

        for day, pnl in daily_pnl.items():

            daily_records.append({

                "strategy": strategy_name,
                "sizing": sizing,
                "slippage": slippage,
                "date": day,
                "starting_balance": daily_start_balance[day],
                "daily_profit": pnl,
                "ending_balance": (
                    daily_start_balance[day] + pnl
                )
            })

        return (
            summary,
            trades,
            pd.DataFrame(daily_records)
        )

    def run(self):

        started = time.time()

        print("=" * 65)
        print("ETH KALSHI BOT - V4 CAPITAL BACKTEST")
        print("=" * 65)

        df = self.load_data()

        print(f"Observations: {len(df):,}")

        print(
            f"Historical contracts: "
            f"{df['ticker'].nunique():,}"
        )

        print(f"Starting balance: ${self.starting_balance:.2f}")
        print(f"Target balance: ${self.target_balance:.2f}")
        print(f"Maximum trade cost: ${self.max_trade:.2f}")
        print(f"Maximum daily loss: ${self.max_daily_loss:.2f}")
        print(f"Maximum total loss: ${self.max_total_loss:.2f}")

        summaries = []
        all_trades = []
        all_daily = []

        total_scenarios = (
            len(self.STRATEGIES)
            * len(self.SIZING_METHODS)
            * len(self.SLIPPAGE_LEVELS)
        )

        completed = 0

        print("\nRUNNING CAPITAL SIMULATIONS")
        print("=" * 65)

        for name, strategy in self.STRATEGIES.items():

            for slippage in self.SLIPPAGE_LEVELS:

                signals = self.prepare_signals(
                    df, strategy, slippage
                )

                for sizing in self.SIZING_METHODS:

                    summary, trades, daily = self.simulate(
                        signals,
                        name,
                        sizing,
                        slippage
                    )

                    summaries.append(summary)

                    if not trades.empty:
                        all_trades.append(trades)

                    if not daily.empty:
                        all_daily.append(daily)

                    completed += 1

                    print(
                        f"{completed:02d}/{total_scenarios} | "
                        f"Strategy {name} | "
                        f"{sizing:16s} | "
                        f"Slippage {slippage:.2f} | "
                        f"Trades {summary['trades']:3d} | "
                        f"Balance ${summary['ending_balance']:.2f}"
                    )

        results = pd.DataFrame(summaries)

        results = results.sort_values(
            "ending_balance",
            ascending=False
        )

        results.to_csv(
            self.directory / "capital_results.csv",
            index=False
        )

        if all_trades:

            trade_history = pd.concat(
                all_trades,
                ignore_index=True
            )

            trade_history.to_csv(
                self.directory / "all_trades.csv",
                index=False
            )

        if all_daily:

            pd.concat(
                all_daily,
                ignore_index=True
            ).to_csv(
                self.directory / "daily_results.csv",
                index=False
            )

        eligible = results[
            results["trades"] >= 30
        ].copy()

        eligible.to_csv(
            self.directory / "ranked_strategies.csv",
            index=False
        )

        columns = [
            "strategy",
            "sizing",
            "slippage",
            "trades",
            "ending_balance",
            "net_profit",
            "account_roi",
            "win_rate",
            "profit_factor",
            "maximum_drawdown"
        ]

        print("\nTOP 20 CAPITAL-CONSTRAINED STRATEGIES")
        print("=" * 65)

        print(
            eligible[columns]
            .head(20)
            .round(4)
            .to_string(index=False)
        )

        print("\nPOSITION SIZING COMPARISON")
        print("=" * 65)

        sizing_summary = results.groupby(
            "sizing"
        ).agg(

            scenarios=("strategy", "count"),

            average_ending_balance=(
                "ending_balance", "mean"
            ),

            best_ending_balance=(
                "ending_balance", "max"
            ),

            worst_ending_balance=(
                "ending_balance", "min"
            ),

            average_drawdown=(
                "maximum_drawdown", "mean"
            ),

            profitable_scenarios=(
                "net_profit",
                lambda x: int((x > 0).sum())
            )
        )

        print(
            sizing_summary.round(4).to_string()
        )

        sizing_summary.to_csv(
            self.directory / "sizing_comparison.csv"
        )

        print("\nSLIPPAGE ROBUSTNESS")
        print("=" * 65)

        robustness = results.groupby(
            "slippage"
        ).agg(

            scenarios=("strategy", "count"),

            profitable_scenarios=(
                "net_profit",
                lambda x: int((x > 0).sum())
            ),

            average_balance=(
                "ending_balance", "mean"
            ),

            best_balance=(
                "ending_balance", "max"
            ),

            worst_balance=(
                "ending_balance", "min"
            )
        )

        print(
            robustness.round(4).to_string()
        )

        robustness.to_csv(
            self.directory / "slippage_robustness.csv"
        )

        print("\nBEST ELIGIBLE STRATEGY DETAILS")
        print("=" * 65)

        if not eligible.empty:

            best = eligible.iloc[0]

            for key, value in best.items():

                if isinstance(value, (float, np.floating)):
                    print(f"{key}: {value:.6f}")
                else:
                    print(f"{key}: {value}")

            if all_trades:

                best_trades = trade_history[
                    (trade_history["strategy"] == best["strategy"])
                    & (trade_history["sizing"] == best["sizing"])
                    & (trade_history["slippage"] == best["slippage"])
                ]

                best_trades.to_csv(
                    self.directory / "best_strategy_trades.csv",
                    index=False
                )

        print("\nOVERALL RISK SUMMARY")
        print("=" * 65)

        print(f"Total scenarios: {len(results)}")

        print(
            f"Profitable scenarios: "
            f"{(results['net_profit'] > 0).sum()}"
        )

        print(
            f"Losing scenarios: "
            f"{(results['net_profit'] < 0).sum()}"
        )

        print(
            f"Breakeven scenarios: "
            f"{(results['net_profit'] == 0).sum()}"
        )

        print(
            f"Target reached: "
            f"{results['target_reached'].sum()}"
        )

        print(
            f"Maximum total loss reached: "
            f"{(results['stop_reason'] == 'Maximum total loss reached').sum()}"
        )

        print("\nFILES SAVED")
        print("=" * 65)

        for path in sorted(
            self.directory.glob("*.csv")
        ):
            print(path)

        print(
            f"\nRuntime: {time.time() - started:.2f} seconds"
        )

        print("Live trading approved: False")
        print("V4 capital backtesting complete.")


if __name__ == "__main__":

    backtester = CapitalBacktesterV4()

    backtester.run()
