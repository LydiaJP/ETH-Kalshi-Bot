
import json
from itertools import product
from pathlib import Path

import pandas as pd

from src.profitability_optimizer import ProfitabilityOptimizer


class ProfitabilityValidation(ProfitabilityOptimizer):

    OUTPUT = Path("data/profitability/validation")

    def run(self):
        self.OUTPUT.mkdir(parents=True, exist_ok=True)

        df = self.load_data()

        contracts = (
            df.groupby("ticker")["contract_end"]
            .max()
            .sort_values()
        )

        cutoff = contracts.iloc[int(len(contracts) * 0.60)]

        train = df[df["contract_end"] < cutoff].copy()
        test = df[df["timestamp"] >= cutoff].copy()

        print("Development contracts:", train.ticker.nunique())
        print("Validation contracts:", test.ticker.nunique())
        print("Cutoff:", cutoff)

        assert not set(train.ticker).intersection(test.ticker)

        experiments = list(product(
            self.CAPITALS,
            self.MODELS,
            self.ALLOCATIONS,
            self.EDGES,
            ["conservative", "execution_quote"],
        ))

        results = []

        self.SLIPPAGE = 0.01

        for i, settings in enumerate(experiments, 1):
            result = self.simulate(train, *settings)
            results.append(result)

            if i % 50 == 0:
                print(f"Selection: {i}/{len(experiments)}")

        selection = pd.DataFrame(results)

        selection.to_csv(
            self.OUTPUT / "development_results.csv",
            index=False,
        )

        eligible = selection[
            (selection["net_profit"] > 0)
            & (selection["trades"] >= 20)
            & (selection["profit_factor"] >= 1.10)
            & (selection["maximum_drawdown_pct"] <= 25)
        ].copy()

        eligible["score"] = (
            eligible["return_pct"]
            / (1 + eligible["maximum_drawdown_pct"])
        )

        finalists = (
            eligible.sort_values("score", ascending=False)
            .groupby("starting_balance")
            .head(5)
        )

        print("\nSelected strategies:", len(finalists))

        validation = []

        for row in finalists.itertuples(index=False):

            settings = (
                row.starting_balance,
                row.model,
                row.allocation,
                row.minimum_edge,
                row.pricing,
            )

            for slippage in [0.01, 0.02, 0.03, 0.05]:

                self.SLIPPAGE = slippage

                result = self.simulate(test, *settings)

                result["slippage"] = slippage
                result["development_return"] = row.return_pct
                result["development_trades"] = row.trades

                result["screening_passed"] = bool(
                    result["net_profit"] > 0
                    and result["trades"] >= 20
                    and result["profit_factor"] is not None
                    and result["profit_factor"] >= 1.30
                    and result["maximum_drawdown_pct"] <= 25
                )

                validation.append(result)

        report = pd.DataFrame(validation)

        report.to_csv(
            self.OUTPUT / "validation_results.csv",
            index=False,
        )

        summary = {
            "development_contracts": int(train.ticker.nunique()),
            "validation_contracts": int(test.ticker.nunique()),
            "experiments": len(experiments),
            "selected_strategies": len(finalists),
            "stress_scenarios": len(validation),
            "screening_passed": sum(
                r["screening_passed"] for r in validation
            ),
            "previously_examined_dataset": True,
            "independent_forward_validation_required": True,
            "research_only": True,
            "live_trading_enabled": False,
        }

        if not report.empty:

            columns = [
                "starting_balance",
                "model",
                "allocation",
                "minimum_edge",
                "pricing",
                "slippage",
                "ending_balance",
                "return_pct",
                "trades",
                "profit_factor",
                "maximum_drawdown_pct",
                "screening_passed",
            ]

            print("\n=== VALIDATION RESULTS ===")
            print(report[columns].to_string(index=False))

        else:
            print("\nNO STRATEGIES QUALIFIED")

        (self.OUTPUT / "summary.json").write_text(
            json.dumps(summary, indent=2),
            encoding="utf-8",
        )

        print("\n=== SUMMARY ===")
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    ProfitabilityValidation().run()
