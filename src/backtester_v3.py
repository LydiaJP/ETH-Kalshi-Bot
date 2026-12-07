import math
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from sklearn.metrics import (
    log_loss,
    brier_score_loss,
    accuracy_score,
    roc_auc_score
)


class KalshiBacktester:

    MODELS = {
        "Statistical": "probability_statistical",
        "Logistic": "probability_logistic_regression",
        "XGBoost": "probability_xgboost",
        "Ensemble": "probability_ensemble"
    }

    # Experimental research parameters.
    CONFIDENCE_LEVELS = [0.50, 0.65, 0.80, 0.90, 0.95]
    EDGE_LEVELS = [0.02, 0.05, 0.08, 0.10]
    SLIPPAGE_LEVELS = [0.00, 0.01, 0.02, 0.05]

    # Assumed quadratic taker fee.
    # Verify against the applicable Kalshi fee schedule.
    FEE_RATE = 0.07

    def __init__(self):

        self.directory = Path("data/backtesting")
        self.directory.mkdir(
            parents=True,
            exist_ok=True
        )

        with open(
            "config.yaml",
            encoding="utf-8"
        ) as file:

            config = yaml.safe_load(file)

        self.starting_balance = float(
            config["account"]["starting_balance"]
        )

        self.target_balance = float(
            config["account"]["target_balance"]
        )

        self.max_trade_amount = float(
            config["risk"]["max_trade_amount"]
        )

        self.max_daily_loss = float(
            config["risk"]["max_daily_loss"]
        )

        self.max_total_loss = float(
            config["risk"]["max_total_loss"]
        )

        self.stop_at_target = config[
            "account"
        ].get("stop_at_target", True)

    def load_data(self):

        df = pd.read_csv(
            "data/kalshi/pricing/"
            "holdout_predictions_with_prices.csv"
        )

        for column in [
            "timestamp",
            "contract_start",
            "contract_end",
            "settlement_ts"
        ]:

            df[column] = pd.to_datetime(
                df[column],
                utc=True
            )

        df = df.sort_values("timestamp")

        if df.duplicated(
            ["ticker", "timestamp"]
        ).any():

            raise RuntimeError(
                "Duplicate prediction records."
            )

        df = df[
            df["price_matched"].eq(True)
            & df["valid_quote"].eq(True)
            & (df["timestamp"] < df["contract_end"])
        ].copy()

        required = list(self.MODELS.values()) + [
            "target",
            "yes_ask_close",
            "no_ask_close",
            "market_midpoint"
        ]

        df = df.dropna(subset=required)

        if not df["target"].isin([0, 1]).all():

            raise RuntimeError(
                "Invalid settlement outcomes."
            )

        for column in self.MODELS.values():

            if not df[column].between(0, 1).all():

                raise RuntimeError(
                    f"Invalid probabilities: {column}"
                )

        if not (
            df["settlement_ts"] >= df["contract_end"]
        ).all():

            raise RuntimeError(
                "Invalid settlement timestamps."
            )

        return df

    def trading_fee(self, quantity, price):

        raw_fee = (
            self.FEE_RATE
            * quantity
            * price
            * (1 - price)
        )

        return math.ceil(
            raw_fee * 100 - 1e-10
        ) / 100

    def calculate_quantity(self, budget, price):

        if not 0 < price < 1:

            return 0, 0.0, 0.0

        quantity = int(
            math.floor(budget / price)
        )

        while quantity > 0:

            fee = self.trading_fee(
                quantity,
                price
            )

            cost = round(
                quantity * price + fee,
                6
            )

            if cost <= budget + 1e-9:

                return quantity, fee, cost

            quantity -= 1

        return 0, 0.0, 0.0

    def compare_market_probabilities(self, df):

        print("\nMODEL VS MARKET PROBABILITIES")
        print("=" * 65)

        probabilities = {
            **self.MODELS,
            "Market midpoint": "market_midpoint"
        }

        results = []

        for name, column in probabilities.items():

            p = df[column].to_numpy()

            target = df["target"].to_numpy()

            prediction = (p >= 0.5).astype(int)

            result = {
                "model": name,
                "accuracy": accuracy_score(
                    target,
                    prediction
                ),
                "roc_auc": roc_auc_score(
                    target,
                    p
                ),
                "log_loss": log_loss(
                    target,
                    np.clip(p, 1e-6, 1 - 1e-6),
                    labels=[0, 1]
                ),
                "brier_score": brier_score_loss(
                    target,
                    p
                )
            }

            results.append(result)

        report = pd.DataFrame(results)

        report = report.sort_values("log_loss")

        print(
            report.round(4).to_string(index=False)
        )

        report.to_csv(
            self.directory /
            "model_vs_market.csv",
            index=False
        )

        return report

    def prepare_signals(
        self,
        df,
        model_name,
        min_confidence,
        min_edge,
        slippage
    ):

        probability = df[
            self.MODELS[model_name]
        ].to_numpy()

        yes_price = (
            df["yes_ask_close"].to_numpy()
            + slippage
        )

        no_price = (
            df["no_ask_close"].to_numpy()
            + slippage
        )

        # Preliminary one-contract fee estimate.
        yes_fee = np.ceil(
            self.FEE_RATE
            * yes_price
            * (1 - yes_price)
            * 100 - 1e-10
        ) / 100

        no_fee = np.ceil(
            self.FEE_RATE
            * no_price
            * (1 - no_price)
            * 100 - 1e-10
        ) / 100

        yes_edge = (
            probability - yes_price - yes_fee
        )

        no_edge = (
            1 - probability - no_price - no_fee
        )

        yes_valid = (
            df["valid_yes_entry"].eq(True).to_numpy()
            & (yes_price > 0)
            & (yes_price < 1)
            & (probability >= min_confidence)
            & (yes_edge >= min_edge)
        )

        no_valid = (
            df["valid_no_entry"].eq(True).to_numpy()
            & (no_price > 0)
            & (no_price < 1)
            & ((1 - probability) >= min_confidence)
            & (no_edge >= min_edge)
        )

        yes_edge = np.where(
            yes_valid,
            yes_edge,
            -np.inf
        )

        no_edge = np.where(
            no_valid,
            no_edge,
            -np.inf
        )

        choose_yes = yes_edge >= no_edge

        valid = yes_valid | no_valid

        signals = df.loc[
            valid,
            [
                "timestamp",
                "ticker",
                "contract_end",
                "settlement_ts",
                "target"
            ]
        ].copy()

        signals["side"] = np.where(
            choose_yes[valid],
            "YES",
            "NO"
        )

        signals["probability"] = np.where(
            choose_yes[valid],
            probability[valid],
            1 - probability[valid]
        )

        signals["entry_price"] = np.where(
            choose_yes[valid],
            yes_price[valid],
            no_price[valid]
        )

        signals["estimated_edge"] = np.maximum(
            yes_edge[valid],
            no_edge[valid]
        )

        return signals.sort_values("timestamp")

    def simulate(
        self,
        signals,
        model_name,
        min_confidence,
        min_edge,
        slippage
    ):

        balance = self.starting_balance

        peak_balance = balance

        max_drawdown = 0.0

        max_drawdown_pct = 0.0

        daily_pnl = {}

        trades = []

        traded_contracts = set()

        next_available_time = None

        stop_reason = "End of dataset"

        for row in signals.itertuples(index=False):

            if (
                self.stop_at_target
                and balance >= self.target_balance
            ):

                stop_reason = "Target reached"
                break

            total_loss = (
                self.starting_balance - balance
            )

            if total_loss >= self.max_total_loss:

                stop_reason = "Maximum total loss"
                break

            if (
                next_available_time is not None
                and row.timestamp <= next_available_time
            ):

                continue

            if row.ticker in traded_contracts:

                continue

            entry_day = row.timestamp.date()

            # Assign daily P&L by entry date in UTC.
            day_pnl = daily_pnl.get(
                entry_day,
                0.0
            )

            if day_pnl <= -self.max_daily_loss:

                continue

            daily_risk_remaining = max(
                0.0,
                self.max_daily_loss + day_pnl
            )

            total_risk_remaining = max(
                0.0,
                self.max_total_loss - total_loss
            )

            budget = min(
                balance,
                self.max_trade_amount,
                daily_risk_remaining,
                total_risk_remaining
            )

            quantity, fee, cost = (
                self.calculate_quantity(
                    budget,
                    row.entry_price
                )
            )

            if quantity == 0:

                continue

            # Recalculate edge using the actual
            # simulated order quantity and fee.
            net_edge = (
                row.probability
                - row.entry_price
                - fee / quantity
            )

            if net_edge < min_edge:

                continue

            won = (
                (row.side == "YES" and row.target == 1)
                or
                (row.side == "NO" and row.target == 0)
            )

            payout = (
                float(quantity) if won else 0.0
            )

            pnl = round(
                payout - cost,
                6
            )

            balance_before = balance

            balance = round(
                balance + pnl,
                6
            )

            daily_pnl[entry_day] = round(
                day_pnl + pnl,
                6
            )

            peak_balance = max(
                peak_balance,
                balance
            )

            drawdown = (
                peak_balance - balance
            )

            max_drawdown = max(
                max_drawdown,
                drawdown
            )

            max_drawdown_pct = max(
                max_drawdown_pct,
                drawdown / peak_balance
            )

            traded_contracts.add(row.ticker)

            # Do not permit another entry before
            # this contract has officially settled.
            next_available_time = row.settlement_ts

            trades.append({
                "timestamp": row.timestamp,
                "settlement_ts": row.settlement_ts,
                "ticker": row.ticker,
                "side": row.side,
                "probability": row.probability,
                "entry_price": row.entry_price,
                "net_edge": net_edge,
                "quantity": quantity,
                "fee": fee,
                "cost": cost,
                "payout": payout,
                "won": won,
                "pnl": pnl,
                "balance_before": balance_before,
                "balance_after": balance
            })

        ledger = pd.DataFrame(trades)

        if (
            self.stop_at_target
            and balance >= self.target_balance
        ):

            stop_reason = "Target reached"

        elif (
            self.starting_balance - balance
            >= self.max_total_loss - 1e-8
        ):

            stop_reason = "Maximum total loss"

        if ledger.empty:

            gross_profit = 0.0
            gross_loss = 0.0
            win_rate = 0.0
            fees = 0.0
            total_cost = 0.0
            average_edge = 0.0
            average_price = 0.0
            wins = 0
            losses = 0
            max_win_streak = 0
            max_loss_streak = 0

        else:

            gross_profit = ledger.loc[
                ledger["pnl"] > 0,
                "pnl"
            ].sum()

            gross_loss = abs(
                ledger.loc[
                    ledger["pnl"] < 0,
                    "pnl"
                ].sum()
            )

            wins = int(
                ledger["won"].sum()
            )

            losses = len(ledger) - wins

            win_rate = ledger["won"].mean()

            fees = ledger["fee"].sum()

            total_cost = ledger["cost"].sum()

            average_edge = ledger["net_edge"].mean()

            average_price = ledger["entry_price"].mean()

            win_streak = 0
            loss_streak = 0
            max_win_streak = 0
            max_loss_streak = 0

            for won in ledger["won"]:

                if won:

                    win_streak += 1
                    loss_streak = 0

                else:

                    loss_streak += 1
                    win_streak = 0

                max_win_streak = max(
                    max_win_streak,
                    win_streak
                )

                max_loss_streak = max(
                    max_loss_streak,
                    loss_streak
                )

        net_profit = (
            balance - self.starting_balance
        )

        profit_factor = (
            gross_profit / gross_loss
            if gross_loss > 0
            else np.inf if gross_profit > 0
            else np.nan
        )

        result = {
            "model": model_name,
            "min_confidence": min_confidence,
            "min_edge": min_edge,
            "slippage": slippage,
            "starting_balance": self.starting_balance,
            "final_balance": balance,
            "net_profit": net_profit,
            "roi": (
                net_profit / self.starting_balance
            ),
            "trades": len(ledger),
            "wins": wins,
            "losses": losses,
            "win_rate": win_rate,
            "gross_profit": gross_profit,
            "gross_loss": gross_loss,
            "profit_factor": profit_factor,
            "total_fees": fees,
            "total_cost": total_cost,
            "average_edge": average_edge,
            "average_entry_price": average_price,
            "max_drawdown": max_drawdown,
            "max_drawdown_pct": max_drawdown_pct,
            "max_win_streak": max_win_streak,
            "max_loss_streak": max_loss_streak,
            "stop_reason": stop_reason
        }

        return result, ledger

    def run_default_strategies(self, df):

        print("\nDEFAULT STRATEGY RESULTS")
        print("=" * 65)

        results = []

        for model_name in self.MODELS:

            signals = self.prepare_signals(
                df,
                model_name,
                min_confidence=0.65,
                min_edge=0.05,
                slippage=0.01
            )

            result, ledger = self.simulate(
                signals,
                model_name,
                min_confidence=0.65,
                min_edge=0.05,
                slippage=0.01
            )

            results.append(result)

            name = model_name.lower().replace(
                " ", "_"
            )

            ledger.to_csv(
                self.directory /
                f"default_{name}_trades.csv",
                index=False
            )

            print(f"\n{model_name.upper()}")
            print("-" * 40)

            print(
                f"Final balance: "
                f"${result['final_balance']:.2f}"
            )

            print(
                f"Net profit: "
                f"${result['net_profit']:+.2f}"
            )

            print(
                f"ROI: {result['roi']:.2%}"
            )

            print(
                f"Trades: {result['trades']}"
            )

            print(
                f"Wins: {result['wins']} | "
                f"Losses: {result['losses']}"
            )

            print(
                f"Win rate: "
                f"{result['win_rate']:.2%}"
            )

            print(
                f"Fees: "
                f"${result['total_fees']:.2f}"
            )

            print(
                f"Maximum drawdown: "
                f"${result['max_drawdown']:.2f}"
            )

            print(
                f"Profit factor: "
                f"{result['profit_factor']:.3f}"
            )

            print(
                f"Stop reason: "
                f"{result['stop_reason']}"
            )

        report = pd.DataFrame(results)

        report.to_csv(
            self.directory /
            "default_strategy_results.csv",
            index=False
        )

        return report

    def run_parameter_research(self, df):

        print("\nPARAMETER SENSITIVITY RESEARCH")
        print("=" * 65)

        results = []

        total = (
            len(self.MODELS)
            * len(self.CONFIDENCE_LEVELS)
            * len(self.EDGE_LEVELS)
            * len(self.SLIPPAGE_LEVELS)
        )

        completed = 0

        for model_name in self.MODELS:

            for confidence in self.CONFIDENCE_LEVELS:

                for edge in self.EDGE_LEVELS:

                    for slippage in self.SLIPPAGE_LEVELS:

                        signals = self.prepare_signals(
                            df,
                            model_name,
                            confidence,
                            edge,
                            slippage
                        )

                        result, _ = self.simulate(
                            signals,
                            model_name,
                            confidence,
                            edge,
                            slippage
                        )

                        results.append(result)

                        completed += 1

                        if (
                            completed % 40 == 0
                            or completed == total
                        ):

                            print(
                                f"Completed "
                                f"{completed}/{total}"
                            )

        report = pd.DataFrame(results)

        report.to_csv(
            self.directory /
            "parameter_research.csv",
            index=False
        )

        return report

    def report_research(self, report):

        columns = [
            "model",
            "min_confidence",
            "min_edge",
            "slippage",
            "trades",
            "win_rate",
            "final_balance",
            "net_profit",
            "roi",
            "max_drawdown"
        ]

        print("\nTOP HISTORICAL SCENARIOS")
        print("=" * 65)

        eligible = report[
            report["trades"] >= 30
        ].copy()

        ranked = eligible.sort_values(
            "net_profit",
            ascending=False
        )

        print(
            ranked[columns]
            .head(15)
            .round(4)
            .to_string(index=False)
        )

        ranked.to_csv(
            self.directory /
            "ranked_research_scenarios.csv",
            index=False
        )

        print("\nSLIPPAGE SENSITIVITY")
        print("=" * 65)

        summary = report.groupby(
            ["model", "slippage"]
        ).agg(
            scenarios=("net_profit", "size"),
            average_profit=("net_profit", "mean"),
            median_profit=("net_profit", "median"),
            profitable_fraction=(
                "net_profit",
                lambda x: (x > 0).mean()
            )
        )

        print(
            summary.round(4).to_string()
        )

        summary.to_csv(
            self.directory /
            "slippage_sensitivity.csv"
        )

        print("\nRESEARCH SUMMARY")
        print("=" * 65)

        print(
            f"Scenarios tested: {len(report)}"
        )

        print(
            f"Profitable scenarios: "
            f"{(report['net_profit'] > 0).sum()}"
        )

        print(
            f"Losing scenarios: "
            f"{(report['net_profit'] < 0).sum()}"
        )

        print(
            f"Target reached: "
            f"{(report['stop_reason'] == 'Target reached').sum()}"
        )

        print(
            f"Maximum loss reached: "
            f"{(report['stop_reason'] == 'Maximum total loss').sum()}"
        )

        print(
            "\nResearch results are exploratory, "
            "not independent validation."
        )

    def run(self):

        df = self.load_data()

        print("\nBACKTEST DATASET")
        print("=" * 65)

        print(f"Observations: {len(df):,}")

        print(
            f"Contracts: {df['ticker'].nunique():,}"
        )

        print(
            f"First observation: "
            f"{df['timestamp'].min()}"
        )

        print(
            f"Last observation: "
            f"{df['timestamp'].max()}"
        )

        print(
            f"Starting balance: "
            f"${self.starting_balance:.2f}"
        )

        print(
            f"Target balance: "
            f"${self.target_balance:.2f}"
        )

        print(
            f"Assumed fee coefficient: "
            f"{self.FEE_RATE}"
        )

        self.compare_market_probabilities(df)

        self.run_default_strategies(df)

        research = self.run_parameter_research(df)

        self.report_research(research)

        print("\nFILES SAVED")
        print("=" * 65)

        for path in sorted(
            self.directory.glob("*.csv")
        ):

            print(path)

        print(
            "\nHistorical profitability "
            "backtesting complete."
        )

        print(
            "Live trading approved: FALSE"
        )


if __name__ == "__main__":

    print("=" * 65)
    print("ETH KALSHI BOT - V3 PROFITABILITY BACKTEST")
    print("=" * 65)

    backtester = KalshiBacktester()

    backtester.run()
