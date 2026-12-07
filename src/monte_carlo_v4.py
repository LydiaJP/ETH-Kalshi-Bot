import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


class MonteCarloV4:

    RANDOM_SEED = 42
    SIMULATIONS = 10000
    HORIZON_DAYS = 17
    FEE_RATE = 0.07

    CANDIDATES = {
        "B1": ("B", "adaptive", 0.01),
        "B2": ("B", "fixed_budget", 0.01),
        "B3": ("B", "single_contract", 0.01),
        "A1": ("A", "adaptive", 0.01)
    }

    STRATEGIES = {
        "A": {"confidence": 0.65, "edge": 0.02},
        "B": {"confidence": 0.50, "edge": 0.10}
    }

    STRESS_LEVELS = {
        "baseline": 0.00,
        "moderate": 0.05,
        "severe": 0.10
    }

    def __init__(self):

        with open("config.yaml", "r") as file:
            config = yaml.safe_load(file)

        self.starting_balance = float(
            config["account"]["starting_balance"]
        )

        self.target_balance = float(
            config["account"]["target_balance"]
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

        self.stop_floor = (
            self.starting_balance
            - self.max_total_loss
        )

        self.directory = Path(
            "data/monte_carlo_v4"
        )

        self.directory.mkdir(
            parents=True,
            exist_ok=True
        )

        self.rng = np.random.default_rng(
            self.RANDOM_SEED
        )

    def load_opportunities(self):

        # Reuse the V4 backtester to recover
        # eligible opportunities, including those
        # skipped because of historical capital.

        from src.backtester_v4 import (
            CapitalBacktesterV4
        )

        backtester = CapitalBacktesterV4()

        df = backtester.load_data()

        dates = pd.date_range(
            df["timestamp"].min().normalize(),
            df["timestamp"].max().normalize(),
            freq="D"
        )

        candidates = {}

        for name, settings in self.CANDIDATES.items():

            strategy, sizing, slippage = settings

            signals = backtester.prepare_signals(
                df,
                self.STRATEGIES[strategy],
                slippage
            )

            signals = signals.sort_values(
                "execution_time"
            ).copy()

            signals["won"] = np.where(
                signals["side"] == "YES",
                signals["target"] == 1,
                signals["target"] == 0
            )

            signals["day"] = (
                signals["settlement_ts"]
                .dt.normalize()
            )

            # Preserve the original order of
            # opportunities within each day.

            blocks = []

            for day in dates:

                block = signals[
                    signals["day"] == day
                ]

                rows = []

                for row in block.itertuples(
                    index=False
                ):

                    rows.append((
                        float(row.entry_price),
                        float(row.signal_probability),
                        bool(row.won),
                        int(
                            row.execution_time.timestamp()
                            - day.timestamp()
                        ),
                        int(
                            row.settlement_ts.timestamp()
                            - day.timestamp()
                        )
                    ))

                blocks.append(rows)

            candidates[name] = {
                "strategy": strategy,
                "sizing": sizing,
                "slippage": slippage,
                "blocks": blocks,
                "opportunities": len(signals)
            }

        return candidates

    def calculate_fee(self, quantity, price):

        raw_fee = (
            self.FEE_RATE
            * quantity
            * price
            * (1 - price)
        )

        return np.ceil(
            raw_fee * 100 - 1e-10
        ) / 100

    def calculate_budget(
        self,
        balance,
        daily_pnl,
        probability,
        price,
        sizing
    ):

        daily_remaining = min(
            self.max_daily_loss,
            max(
                0.0,
                self.max_daily_loss + daily_pnl
            )
        )

        total_remaining = max(
            0.0,
            balance - self.stop_floor
        )

        budget = min(
            balance,
            self.max_trade,
            daily_remaining,
            total_remaining
        )

        if sizing == "adaptive":

            unit_cost = (
                price
                + self.calculate_fee(1, price)
            )

            if unit_cost >= 1:
                return 0.0

            kelly = max(
                0.0,
                (probability - unit_cost)
                / (1 - unit_cost)
            )

            fraction = min(
                0.25 * kelly,
                0.05
            )

            budget = min(
                budget,
                balance * fraction
            )

        return max(0.0, budget)

    def calculate_quantity(
        self,
        budget,
        price,
        sizing
    ):

        if not 0 < price < 1:
            return 0

        quantity = int(budget / price)

        if sizing == "single_contract":
            quantity = min(quantity, 1)

        while quantity > 0:

            fee = self.calculate_fee(
                quantity, price
            )

            cost = quantity * price + fee

            if cost <= budget + 1e-9:
                return quantity

            quantity -= 1

        return 0

    def simulate_path(
        self,
        candidate,
        sampled_days,
        stress,
        keep_path=False
    ):

        balance = self.starting_balance
        peak = balance
        minimum_balance = balance

        maximum_drawdown = 0.0
        maximum_drawdown_pct = 0.0

        trades = 0
        wins = 0

        losing_streak = 0
        longest_losing_streak = 0

        total_fees = 0.0

        target_reached = False
        floor_reached = False
        near_floor = False

        path = [balance]

        sizing = candidate["sizing"]

        minimum_edge = self.STRATEGIES[
            candidate["strategy"]
        ]["edge"]

        next_available_time = -np.inf

        for day_number, block_index in enumerate(
            sampled_days
        ):

            daily_pnl = 0.0

            block = candidate["blocks"][
                block_index
            ]

            for (
                price,
                probability,
                original_won,
                execution_offset,
                settlement_offset
            ) in block:

                if balance >= self.target_balance:

                    target_reached = True
                    break

                if balance <= self.stop_floor + 1e-9:

                    floor_reached = True
                    break

                execution_time = (
                    day_number * 86400
                    + execution_offset
                )

                settlement_time = (
                    day_number * 86400
                    + settlement_offset
                )

                if execution_time < next_available_time:
                    continue

                budget = self.calculate_budget(
                    balance,
                    daily_pnl,
                    probability,
                    price,
                    sizing
                )

                quantity = self.calculate_quantity(
                    budget,
                    price,
                    sizing
                )

                if quantity < 1:
                    continue

                fee = self.calculate_fee(
                    quantity,
                    price
                )

                actual_edge = (
                    probability
                    - price
                    - fee / quantity
                )

                if actual_edge < minimum_edge:
                    continue

                # Stress testing randomly converts
                # a fraction of historical wins
                # into losses.

                won = original_won

                if won and stress > 0:

                    if self.rng.random() < stress:
                        won = False

                cost = quantity * price + fee

                payout = (
                    quantity if won else 0.0
                )

                profit = payout - cost

                balance = round(
                    balance + profit,
                    8
                )

                daily_pnl += profit

                next_available_time = (
                    settlement_time
                )

                trades += 1
                total_fees += fee

                if won:

                    wins += 1
                    losing_streak = 0

                else:

                    losing_streak += 1

                longest_losing_streak = max(
                    longest_losing_streak,
                    losing_streak
                )

                peak = max(peak, balance)

                minimum_balance = min(
                    minimum_balance,
                    balance
                )

                drawdown = peak - balance

                maximum_drawdown = max(
                    maximum_drawdown,
                    drawdown
                )

                maximum_drawdown_pct = max(
                    maximum_drawdown_pct,
                    drawdown / peak
                )

                if balance <= self.stop_floor + 0.25:

                    near_floor = True

                if balance <= self.stop_floor + 1e-9:

                    floor_reached = True
                    break

                if balance >= self.target_balance:

                    target_reached = True
                    break

            if keep_path:
                path.append(balance)

            if target_reached or floor_reached:
                break

        if keep_path:

            while len(path) < self.HORIZON_DAYS + 1:

                path.append(balance)

        result = {
            "ending_balance": balance,
            "net_profit": (
                balance - self.starting_balance
            ),
            "roi": (
                balance / self.starting_balance - 1
            ),
            "minimum_balance": minimum_balance,
            "maximum_drawdown": maximum_drawdown,
            "maximum_drawdown_pct": (
                maximum_drawdown_pct
            ),
            "trades": trades,
            "wins": wins,
            "win_rate": (
                wins / trades if trades else 0
            ),
            "longest_losing_streak": (
                longest_losing_streak
            ),
            "total_fees": total_fees,
            "target_reached": target_reached,
            "floor_reached": floor_reached,
            "near_floor": near_floor
        }

        return result, path

    def summarize(
        self,
        results,
        candidate_name,
        stress_name
    ):

        ending = results["ending_balance"]

        return {
            "candidate": candidate_name,
            "stress": stress_name,
            "simulations": len(results),
            "mean_balance": ending.mean(),
            "median_balance": ending.median(),
            "p01_balance": ending.quantile(0.01),
            "p05_balance": ending.quantile(0.05),
            "p25_balance": ending.quantile(0.25),
            "p75_balance": ending.quantile(0.75),
            "p95_balance": ending.quantile(0.95),
            "p99_balance": ending.quantile(0.99),
            "minimum_balance": ending.min(),
            "maximum_balance": ending.max(),
            "probability_profit": (
                ending > self.starting_balance
            ).mean(),
            "probability_loss": (
                ending < self.starting_balance
            ).mean(),
            "probability_floor": (
                results["floor_reached"].mean()
            ),
            "probability_near_floor": (
                results["near_floor"].mean()
            ),
            "probability_target": (
                results["target_reached"].mean()
            ),
            "average_drawdown": (
                results["maximum_drawdown"].mean()
            ),
            "p95_drawdown": (
                results["maximum_drawdown"]
                .quantile(0.95)
            ),
            "p95_drawdown_pct": (
                results["maximum_drawdown_pct"]
                .quantile(0.95)
            ),
            "median_trades": (
                results["trades"].median()
            ),
            "median_losing_streak": (
                results["longest_losing_streak"]
                .median()
            ),
            "p95_losing_streak": (
                results["longest_losing_streak"]
                .quantile(0.95)
            )
        }

    def run(self):

        started = time.time()

        print("=" * 65)
        print("ETH KALSHI BOT - V4 MONTE CARLO")
        print("=" * 65)

        candidates = self.load_opportunities()

        summaries = []
        all_results = []
        all_paths = []

        print(
            f"Starting balance: "
            f"${self.starting_balance:.2f}"
        )

        print(
            f"Target balance: "
            f"${self.target_balance:.2f}"
        )

        print(
            f"Stop floor: "
            f"${self.stop_floor:.2f}"
        )

        print(
            f"Simulations per scenario: "
            f"{self.SIMULATIONS:,}"
        )

        print(
            f"Simulation horizon: "
            f"{self.HORIZON_DAYS} days"
        )

        print(
            f"Stress levels: "
            f"{len(self.STRESS_LEVELS)}"
        )

        print(
            f"Total simulations: "
            f"{len(candidates) * len(self.STRESS_LEVELS) * self.SIMULATIONS:,}"
        )

        for name, candidate in candidates.items():

            print(
                f"\nCANDIDATE {name}"
            )

            print("=" * 65)

            print(
                f"Strategy: "
                f"{candidate['strategy']}"
            )

            print(
                f"Sizing: "
                f"{candidate['sizing']}"
            )

            print(
                f"Historical opportunities: "
                f"{candidate['opportunities']}"
            )

            print(
                f"Historical day blocks: "
                f"{len(candidate['blocks'])}"
            )

            # Reuse the same sampled day sequences
            # across stress levels for comparison.

            sampled = self.rng.integers(
                0,
                len(candidate["blocks"]),
                size=(
                    self.SIMULATIONS,
                    self.HORIZON_DAYS
                )
            )

            for stress_name, stress in (
                self.STRESS_LEVELS.items()
            ):

                records = []
                paths = []

                for i in range(self.SIMULATIONS):

                    result, path = self.simulate_path(
                        candidate,
                        sampled[i],
                        stress,
                        keep_path=True
                    )

                    result["candidate"] = name
                    result["stress"] = stress_name
                    result["simulation"] = i

                    records.append(result)
                    paths.append(path)

                results = pd.DataFrame(records)

                summary = self.summarize(
                    results,
                    name,
                    stress_name
                )

                summaries.append(summary)
                all_results.append(results)

                path_array = np.asarray(paths)

                for day in range(
                    self.HORIZON_DAYS + 1
                ):

                    balances = path_array[:, day]

                    all_paths.append({
                        "candidate": name,
                        "stress": stress_name,
                        "day": day,
                        "p05": np.quantile(
                            balances, 0.05
                        ),
                        "p25": np.quantile(
                            balances, 0.25
                        ),
                        "median": np.quantile(
                            balances, 0.50
                        ),
                        "p75": np.quantile(
                            balances, 0.75
                        ),
                        "p95": np.quantile(
                            balances, 0.95
                        )
                    })

                print(
                    f"{stress_name:10s} | "
                    f"Median ${summary['median_balance']:.2f} | "
                    f"Profit {summary['probability_profit']:.2%} | "
                    f"Near floor {summary['probability_near_floor']:.2%}"
                )

        summary_df = pd.DataFrame(summaries)

        summary_df.to_csv(
            self.directory
            / "simulation_summary.csv",
            index=False
        )

        pd.concat(
            all_results,
            ignore_index=True
        ).to_csv(
            self.directory
            / "simulation_results.csv",
            index=False
        )

        pd.DataFrame(all_paths).to_csv(
            self.directory
            / "balance_percentiles.csv",
            index=False
        )

        baseline = summary_df[
            summary_df["stress"] == "baseline"
        ]

        print("\nBASELINE MONTE CARLO RESULTS")
        print("=" * 65)

        columns = [
            "candidate",
            "mean_balance",
            "median_balance",
            "p05_balance",
            "p95_balance",
            "probability_profit",
            "probability_near_floor",
            "probability_target"
        ]

        print(
            baseline[columns]
            .round(4)
            .to_string(index=False)
        )

        print("\nSTRESS TEST RESULTS")
        print("=" * 65)

        columns = [
            "candidate",
            "stress",
            "median_balance",
            "p05_balance",
            "probability_profit",
            "probability_near_floor",
            "probability_target"
        ]

        print(
            summary_df[columns]
            .round(4)
            .to_string(index=False)
        )

        print("\nDRAWDOWN AND LOSING STREAKS")
        print("=" * 65)

        columns = [
            "candidate",
            "stress",
            "average_drawdown",
            "p95_drawdown",
            "p95_drawdown_pct",
            "median_trades",
            "median_losing_streak",
            "p95_losing_streak"
        ]

        print(
            summary_df[columns]
            .round(4)
            .to_string(index=False)
        )

        print("\nFILES SAVED")
        print("=" * 65)

        for path in sorted(
            self.directory.glob("*.csv")
        ):
            print(path)

        print(
            f"\nRuntime: "
            f"{time.time() - started:.2f} seconds"
        )

        print("Live trading approved: False")
        print("Monte Carlo simulation complete.")


if __name__ == "__main__":

    simulator = MonteCarloV4()

    simulator.run()
