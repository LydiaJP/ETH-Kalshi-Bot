"""Isolated paper replay; never connects to Kalshi or writes trading DB."""

import argparse
import json
from pathlib import Path
import pandas as pd
from src.risk_engine import RiskEngine
from src.edge_analysis import prepare, replay


class AdaptiveResearchRisk(RiskEngine):
    def __init__(self, edge, fraction, cap):
        super().__init__()
        self.MINIMUM_EDGE = edge
        self.fraction = fraction
        self.cap = cap
        self.max_trade = min(self.max_trade, 1.0)

    def get_budget(self, balance, probability, price, sizing, daily_remaining):
        if sizing != "adaptive":
            return super().get_budget(
                balance, probability, price, sizing, daily_remaining
            )
        unit = price + self.calculate_fee(1, price)
        if not 0 < unit < 1:
            return 0.0
        kelly = max(0.0, (probability - unit) / (1 - unit))
        return max(
            0.0,
            min(
                balance,
                self.max_trade,
                daily_remaining,
                balance - self.minimum_balance,
                balance * self.cap,
                balance * self.fraction * kelly,
            ),
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--test", action="store_true")
    a = p.parse_args()
    if a.test:
        r = AdaptiveResearchRisk(0.05, 0.25, 0.08)
        low = r.get_budget(15, 0.55, 0.45, "adaptive", 3)
        high = r.get_budget(15, 0.80, 0.45, "adaptive", 3)
        assert 0 < low < high <= 1
        assert r.get_budget(15, 0.4, 0.45, "adaptive", 3) == 0
        assert r.get_budget(10.1, 0.9, 0.45, "adaptive", 3) <= 0.100000001
        assert r.get_budget(15, 0.9, 0.45, "adaptive", 0.2) <= 0.2
        assert r.get_budget(15, 0.9, 0.45, "adaptive", 0) == 0
        print("PASS: five sizing and risk checks")
        return
    source = Path("data/forward_evaluation/evaluated_predictions.csv")
    d = prepare(pd.read_csv(source))
    windows = (
        d.groupby("ticker")
        .agg(start=("contract_start", "min"), end=("contract_end", "max"))
        .sort_values("start")
    )
    if (windows.start.iloc[1:].to_numpy() < windows.end.iloc[:-1].to_numpy()).any():
        raise ValueError("Overlapping contracts unsupported")
    summaries = []
    trades = []
    for strategy in ("S01", "S05", "S06", "S07", "S09", "S10"):
        for edge in (0.05, 0.075, 0.10):
            for fraction, cap in ((0.125, 0.04), (0.25, 0.05), (0.25, 0.08)):
                risk = AdaptiveResearchRisk(edge, fraction, cap)
                s, t, _ = replay(d, risk, strategy, "B1")
                label = f"{strategy}-{edge}-{fraction}-{cap}"
                meta = dict(
                    experiment=label,
                    min_edge=edge,
                    kelly_fraction=fraction,
                    balance_cap=cap,
                )
                summaries.append(dict(s, **meta))
                trades.extend(dict(x, **meta) for x in t)
    out = Path("data/adaptive_research")
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(summaries).sort_values("net_profit", ascending=False)
    df.to_csv(out / "metrics.csv", index=False)
    pd.DataFrame(trades).to_csv(out / "trades.csv", index=False)
    (out / "summary.json").write_text(
        json.dumps(
            dict(
                contracts=int(d.ticker.nunique()),
                observations=len(d),
                experiments=len(df),
                profitable=int((df.net_profit > 0).sum()),
                live_trading_enabled=False,
                promotion_approved=False,
                limitations=[
                    "reused exploratory sample",
                    "recorded quotes, no depth",
                    "settlement at contract end",
                    "no independent validation",
                ],
            ),
            indent=2,
        )
    )
    print(
        df[["experiment", "trades", "ending_balance", "net_profit", "max_drawdown"]]
        .head(15)
        .to_string(index=False)
    )
    print("Research only; no orders placed.")


if __name__ == "__main__":
    main()
