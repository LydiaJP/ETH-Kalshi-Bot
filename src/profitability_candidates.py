
import json
from pathlib import Path

import pandas as pd

from src.profitability_optimizer import (
    ProfitabilityOptimizer,
)


class CandidateResearch(ProfitabilityOptimizer):

    OUTPUT = Path("data/profitability/candidates")

    CANDIDATES = [
        (
            "Small Capital",
            2.533,
            "market_correction",
            0.05,
            0.10,
            "conservative",
        ),
        (
            "Full Capital A",
            17.0232,
            "market_correction",
            0.02,
            0.075,
            "execution_quote",
        ),
        (
            "Full Capital B",
            17.0232,
            "market_correction",
            0.02,
            0.10,
            "execution_quote",
        ),
    ]

    def run(self):

        self.OUTPUT.mkdir(
            parents=True,
            exist_ok=True,
        )

        df = self.load_data()

        contracts = (
            df.groupby("ticker")["contract_end"]
            .max()
            .sort_values()
        )

        cutoff = contracts.iloc[
            int(len(contracts) * 0.60)
        ]

        periods = {
            "development": df[
                df["contract_end"] < cutoff
            ].copy(),

            "validation": df[
                df["timestamp"] >= cutoff
            ].copy(),
        }

        assert not set(
            periods["development"].ticker
        ).intersection(
            periods["validation"].ticker
        )

        results = []

        for candidate in self.CANDIDATES:

            name, *settings = candidate

            for period, dataset in periods.items():

                for slippage in [
                    0.01,
                    0.02,
                    0.03,
                    0.05,
                ]:

                    self.SLIPPAGE = slippage

                    result = self.simulate(
                        dataset,
                        *settings,
                    )

                    result["candidate"] = name
                    result["period"] = period
                    result["slippage"] = slippage

                    factor = result["profit_factor"]

                    result["screening_passed"] = (
                        result["net_profit"] > 0
                        and result["trades"] >= 20
                        and factor is not None
                        and factor >= 1.30
                        and result[
                            "maximum_drawdown_pct"
                        ] <= 25
                    )

                    results.append(result)

        report = pd.DataFrame(results)

        report.to_csv(
            self.OUTPUT / "candidate_results.csv",
            index=False,
        )

        columns = [
            "candidate",
            "period",
            "slippage",
            "ending_balance",
            "return_pct",
            "trades",
            "profit_factor",
            "maximum_drawdown_pct",
            "worst_case_exposure_drawdown_pct",
            "screening_passed",
        ]

        print("\n=== CANDIDATE COMPARISON ===")

        print(
            report[columns].to_string(
                index=False
            )
        )

        validation = report[
            report["period"] == "validation"
        ]

        baseline = validation[
            validation["slippage"] == 0.01
        ]

        summary = {
            "candidates": len(self.CANDIDATES),
            "experiments": len(report),
            "profitable_validation_scenarios": int(
                (validation["net_profit"] > 0).sum()
            ),
            "baseline_screening_passed": int(
                baseline["screening_passed"].sum()
            ),
            "stress_screening_passed": int(
                validation["screening_passed"].sum()
            ),
            "independent_validation": False,
            "research_only": True,
            "live_trading_enabled": False,
        }

        (self.OUTPUT / "summary.json").write_text(
            json.dumps(summary, indent=2),
            encoding="utf-8",
        )

        print("\n=== SUMMARY ===")
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    CandidateResearch().run()
