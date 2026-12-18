"""Paired synthetic execution stress test. No trained model or production DB access."""

from contextlib import closing
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from statistics import mean, pstdev
from src import team, wallet


def proposal(asset, i, t):
    ask = (0.61 if asset == "ETH" else 0.63) + 0.01 * (i % 3)
    return dict(
        ticker=f"KX{asset}15M-SIM{i}",
        start=t - 300,
        end=t + 600,
        quoted=t,
        predicted=t,
        bar=t - 80,
        UP=ask,
        DOWN=round(1.02 - ask, 2),
        UPDepth=2 + i % 6,
        DOWNDepth=12,
        spread=0.02,
        regime="Sideways",
        side="UP",
        price=ask + 0.01,
        fee=0.02,
        n=1,
        prob=0.81,
        edge=0.81 - ask - 0.03,
        chief=True,
        cross=dict(recent=0.85, correlation=0.78),
    )


def compare(count):
    k = team.read("team.json")
    k["max_positions"] = count
    # Same tape and future clock for both runs. Outcomes are applied after entries.
    tape = [
        (1, 1),
        (1, 0),
        (0, 1),
        (1, 1),
        (0, 0),
        (1, 1),
        (1, 0),
        (1, 1),
        (0, 1),
        (1, 1),
        (1, 1),
        (1, 1),
    ]
    utilization = []
    returns = []
    joint = 0
    stops = 0
    with TemporaryDirectory() as d, closing(team.connect(Path(d))) as db:
        for i, outcomes in enumerate(tape):
            t = 2209032300 + i * 900
            items = {a: proposal(a, i, t) for a in ("BTC", "ETH")}
            before = wallet.state(db, k, t)["cash"]
            team.decide(db, items, k, t)
            s = wallet.state(db, k, t)
            utilization.append(s["exposure"] / s["equity"])
            for (a, x), won in zip(items.items(), outcomes):
                # One intermediate quote. Thin losing bids may fill only part.
                wallet.mark(
                    db,
                    x["ticker"],
                    {"yes_dollars": [[0.76 if won else 0.26, 10 if won else 1]]},
                    t + 240,
                    t + 240,
                    k,
                )
            with db:
                for x, won in zip(items.values(), outcomes):
                    wallet.settle(db, x["ticker"], won, t + 601, k)
            s = wallet.state(db, k, t + 601)
            joint += int(sum(r["realized"] < 0 for r in s["rows"] if r["t"] == t) == 2)
            returns.append((s["cash"] - before) / before)
        pnl = [r["realized"] for r in s["rows"]]
        loss = -sum(min(0, x) for x in pnl)
        wins = sum(x > 0 for x in pnl)
        stops = db.execute(
            "select count(*) from exits where reason='Stop-loss'"
        ).fetchone()[0]
        return dict(
            slots=count,
            trades=len(pnl),
            net_usd=sum(pnl) / 100,
            fees_usd=s["fees"] / 100,
            win_rate=wins / len(pnl) if pnl else None,
            max_drawdown=s["worst"],
            profit_factor=sum(max(0, x) for x in pnl) / loss if loss else None,
            mean_trade_return=(
                mean(
                    r["realized"]
                    / (r["cost"] + wallet.fee(r["n"], round(r["entry"] * 100), k))
                    for r in s["rows"]
                )
                if pnl
                else None
            ),
            mean_entry_utilization=mean(utilization),
            joint_loss_windows=joint,
            skipped=2 * len(tape) - len(pnl),
            stop_fills=stops,
            mean_over_volatility=(
                mean(returns) / pstdev(returns) if pstdev(returns) else None
            ),
        )


if __name__ == "__main__":
    print("Synthetic matched windows only. No evidence of model profitability.")
    print(json.dumps([compare(n) for n in (1, 4)], indent=2))
