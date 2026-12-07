import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.metrics import log_loss, brier_score_loss


class MarketEdgeAnalysis:

    MODELS = {
        "Calibrated Market": "probability_calibrated_market",
        "ETH Only": "probability_eth_only",
        "Kalshi Only": "probability_kalshi_only",
        "Combined": "probability_combined",
        "Market Correction": "probability_market_correction"
    }

    THRESHOLDS = [
        0.01, 0.02, 0.03, 0.05,
        0.08, 0.10, 0.15
    ]

    FEE_RATE = 0.07

    def __init__(self):

        self.directory = Path(
            "data/market_edge_v4"
        )

        self.directory.mkdir(
            parents=True,
            exist_ok=True
        )

    def load_data(self):

        df = pd.read_csv(
            "data/holdout_predictions_v4.csv"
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

        df = df.sort_values(
            "timestamp"
        ).reset_index(drop=True)

        df = df[
            df["timestamp"] < df["contract_end"]
        ].copy()

        required = [
            "ticker",
            "target",
            "probability_raw_market",
            "kalshi_yes_ask",
            "kalshi_no_ask",
            *self.MODELS.values()
        ]

        if not set(required).issubset(df.columns):

            missing = set(required) - set(df.columns)

            raise RuntimeError(
                f"Missing columns: {missing}"
            )

        if df.duplicated(
            ["ticker", "timestamp"]
        ).any():

            raise RuntimeError(
                "Duplicate observations."
            )

        if not df["target"].isin([0, 1]).all():

            raise RuntimeError(
                "Invalid outcomes."
            )

        return df

    @staticmethod
    def clip_probability(probability):

        return np.clip(
            probability,
            0.0001,
            0.9999
        )

    def calculate_fee(self, price):

        return np.ceil(
            self.FEE_RATE
            * price
            * (1 - price)
            * 100
            - 1e-10
        ) / 100

    def analyze_disagreement(self, df):

        records = []

        for name, column in self.MODELS.items():

            data = df.copy()

            data["model_probability"] = data[column]

            data["market_probability"] = data[
                "probability_raw_market"
            ]

            data["disagreement"] = (
                data["model_probability"]
                - data["market_probability"]
            ).abs()

            for threshold in self.THRESHOLDS:

                selected = data[
                    data["disagreement"] >= threshold
                ].drop_duplicates(
                    "ticker",
                    keep="first"
                )

                if selected.empty:

                    continue

                y = selected["target"]

                model_p = self.clip_probability(
                    selected["model_probability"]
                )

                market_p = self.clip_probability(
                    selected["market_probability"]
                )

                model_loss = log_loss(
                    y,
                    model_p,
                    labels=[0, 1]
                )

                market_loss = log_loss(
                    y,
                    market_p,
                    labels=[0, 1]
                )

                records.append({

                    "model": name,

                    "threshold": threshold,

                    "contracts": len(selected),

                    "coverage": (
                        len(selected)
                        / df["ticker"].nunique()
                    ),

                    "model_accuracy": (
                        (model_p >= 0.5) == y
                    ).mean(),

                    "market_accuracy": (
                        (market_p >= 0.5) == y
                    ).mean(),

                    "model_log_loss": model_loss,

                    "market_log_loss": market_loss,

                    "log_loss_improvement": (
                        market_loss - model_loss
                    ),

                    "model_brier": brier_score_loss(
                        y, model_p
                    ),

                    "market_brier": brier_score_loss(
                        y, market_p
                    ),

                    "average_disagreement": (
                        selected["disagreement"].mean()
                    ),

                    "average_minutes_remaining": (
                        selected[
                            "contract_minutes_remaining"
                        ].mean()
                    )
                })

        return pd.DataFrame(records)

    def analyze_delayed_execution(self, df):

        records = []

        # Quotes from the following minute.
        # These are used only to simulate execution,
        # never to create the original signal.

        quotes = df[[
            "ticker",
            "timestamp",
            "kalshi_yes_ask",
            "kalshi_no_ask"
        ]].copy()

        quotes = quotes.rename(columns={
            "timestamp": "execution_time",
            "kalshi_yes_ask": "execution_yes_ask",
            "kalshi_no_ask": "execution_no_ask"
        })

        data = df.copy()

        data["execution_time"] = (
            data["timestamp"]
            + pd.Timedelta(minutes=1)
        )

        data = data.merge(
            quotes,
            on=["ticker", "execution_time"],
            how="left",
            validate="one_to_one"
        )

        data = data[
            data["execution_time"]
            < data["contract_end"]
        ].copy()

        for name, column in self.MODELS.items():

            for confidence in [
                0.50, 0.65, 0.80, 0.90, 0.95
            ]:

                for minimum_edge in [
                    0.02, 0.05, 0.08, 0.10
                ]:

                    for slippage in [
                        0.00, 0.01, 0.02
                    ]:

                        sample = data.copy()

                        p = sample[column]

                        yes_ask = sample[
                            "kalshi_yes_ask"
                        ]

                        no_ask = sample[
                            "kalshi_no_ask"
                        ]

                        yes_edge = (
                            p
                            - yes_ask
                            - self.calculate_fee(yes_ask)
                        )

                        no_edge = (
                            1 - p
                            - no_ask
                            - self.calculate_fee(no_ask)
                        )

                        yes_valid = (
                            (p >= confidence)
                            & (yes_edge >= minimum_edge)
                            & (yes_ask > 0)
                            & (yes_ask < 1)
                        )

                        no_valid = (
                            ((1 - p) >= confidence)
                            & (no_edge >= minimum_edge)
                            & (no_ask > 0)
                            & (no_ask < 1)
                        )

                        choose_yes = yes_valid & (
                            ~no_valid
                            | (yes_edge >= no_edge)
                        )

                        choose_no = no_valid & (
                            ~yes_valid
                            | (no_edge > yes_edge)
                        )

                        sample["side"] = np.select(
                            [choose_yes, choose_no],
                            ["YES", "NO"],
                            default="NONE"
                        )

                        signals = sample[
                            sample["side"] != "NONE"
                        ].sort_values(
                            "timestamp"
                        ).drop_duplicates(
                            "ticker",
                            keep="first"
                        ).copy()

                        if signals.empty:

                            continue

                        # Freeze the original side and
                        # probability at signal time.

                        signals["probability"] = np.where(
                            signals["side"] == "YES",
                            signals[column],
                            1 - signals[column]
                        )

                        signals["signal_ask"] = np.where(
                            signals["side"] == "YES",
                            signals["kalshi_yes_ask"],
                            signals["kalshi_no_ask"]
                        )

                        signals["entry_price"] = np.where(
                            signals["side"] == "YES",
                            signals["execution_yes_ask"],
                            signals["execution_no_ask"]
                        ) + slippage

                        signals["fee"] = (
                            self.calculate_fee(
                                signals["entry_price"]
                            )
                        )

                        signals["execution_edge"] = (
                            signals["probability"]
                            - signals["entry_price"]
                            - signals["fee"]
                        )

                        # Cancel if the opportunity
                        # disappears before execution.

                        trades = signals[
                            (signals["entry_price"] > 0)
                            & (signals["entry_price"] < 1)
                            & (
                                signals["execution_edge"]
                                >= minimum_edge
                            )
                        ].copy()

                        if trades.empty:

                            continue

                        trades["won"] = np.where(
                            trades["side"] == "YES",
                            trades["target"] == 1,
                            trades["target"] == 0
                        )

                        trades["cost"] = (
                            trades["entry_price"]
                            + trades["fee"]
                        )

                        trades["profit"] = (
                            trades["won"].astype(int)
                            - trades["cost"]
                        )

                        total_cost = trades["cost"].sum()

                        total_profit = (
                            trades["profit"].sum()
                        )

                        gross_profit = trades.loc[
                            trades["profit"] > 0,
                            "profit"
                        ].sum()

                        gross_loss = -trades.loc[
                            trades["profit"] < 0,
                            "profit"
                        ].sum()

                        records.append({

                            "model": name,

                            "confidence": confidence,

                            "minimum_edge": minimum_edge,

                            "slippage": slippage,

                            "delay_minutes": 1,

                            "signals": len(signals),

                            "trades": len(trades),

                            "canceled": (
                                len(signals) - len(trades)
                            ),

                            "win_rate": (
                                trades["won"].mean()
                            ),

                            "average_entry_price": (
                                trades["entry_price"].mean()
                            ),

                            "average_execution_edge": (
                                trades["execution_edge"].mean()
                            ),

                            "average_minutes_remaining": (
                                (
                                    trades["contract_end"]
                                    - trades["execution_time"]
                                ).dt.total_seconds()
                                / 60
                            ).mean(),

                            "total_fees": (
                                trades["fee"].sum()
                            ),

                            "total_cost": total_cost,

                            "total_profit": total_profit,

                            "profit_per_trade": (
                                total_profit / len(trades)
                            ),

                            "roi": (
                                total_profit / total_cost
                            ),

                            "profit_factor": (
                                gross_profit / gross_loss
                                if gross_loss > 0
                                else np.inf
                            )
                        })

        return pd.DataFrame(records)

    def run(self):

        df = self.load_data()

        print("=" * 65)
        print("ETH KALSHI BOT - V4 MARKET EDGE ANALYSIS")
        print("=" * 65)

        print(f"Observations: {len(df):,}")

        print(
            f"Contracts: {df['ticker'].nunique():,}"
        )

        print("\nPROBABILITY DISAGREEMENT")
        print("=" * 65)

        disagreement = self.analyze_disagreement(df)

        disagreement.to_csv(
            self.directory
            / "probability_disagreement.csv",
            index=False
        )

        if not disagreement.empty:

            columns = [
                "model",
                "threshold",
                "contracts",
                "model_accuracy",
                "market_accuracy",
                "log_loss_improvement"
            ]

            print(
                disagreement[columns]
                .round(6)
                .to_string(index=False)
            )

        print("\nDELAYED EXECUTION RESEARCH")
        print("=" * 65)

        results = self.analyze_delayed_execution(df)

        results.to_csv(
            self.directory
            / "delayed_execution_results.csv",
            index=False
        )

        if results.empty:

            print("No qualifying trades.")

            return

        eligible = results[
            results["trades"] >= 30
        ].copy()

        ranked = eligible.sort_values(
            "total_profit",
            ascending=False
        )

        ranked.to_csv(
            self.directory
            / "ranked_research_scenarios.csv",
            index=False
        )

        columns = [
            "model",
            "confidence",
            "minimum_edge",
            "slippage",
            "trades",
            "win_rate",
            "total_profit",
            "roi",
            "profit_factor"
        ]

        print("\nTOP 20 RESEARCH SCENARIOS")
        print("=" * 65)

        print(
            ranked[columns]
            .head(20)
            .round(6)
            .to_string(index=False)
        )

        print("\nSTRATEGY ROBUSTNESS SUMMARY")
        print("=" * 65)

        for slippage in [0.00, 0.01, 0.02]:

            subset = eligible[
                eligible["slippage"] == slippage
            ]

            profitable = subset[
                subset["total_profit"] > 0
            ]

            print(
                f"Slippage {slippage:.2f}: "
                f"{len(profitable)} profitable / "
                f"{len(subset)} eligible scenarios"
            )

        print("\nFILES SAVED")
        print("=" * 65)

        for path in sorted(
            self.directory.glob("*.csv")
        ):

            print(path)

        print("\nLive trading approved: False")
        print("Market edge analysis complete.")


if __name__ == "__main__":

    analyzer = MarketEdgeAnalysis()

    analyzer.run()
