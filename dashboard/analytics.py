"""Read-only paper trading analytics."""

import math
import pandas as pd
from dashboard.data_loader import load_accounts, load_trades, portfolio_query


def ratio(a, b):
    return float(a / b) if b else None


def streaks(profits):
    win = loss = best_win = best_loss = 0
    for p in profits:
        win = win + 1 if p > 0 else 0
        loss = loss + 1 if p < 0 else 0
        best_win = max(best_win, win)
        best_loss = max(best_loss, loss)
    return best_win, best_loss


def settled_trades(trades):
    t = trades.loc[trades["status"].eq("SETTLED")].copy()
    t["settled_at"] = pd.to_datetime(
        t["settled_at"], utc=True, errors="raise", format="mixed"
    )
    t["profit"] = pd.to_numeric(t["profit"], errors="raise")
    if t["settled_at"].isna().any() or not t["profit"].map(math.isfinite).all():
        raise ValueError("Invalid settled trade records")
    return t.sort_values(["settled_at", "trade_id"])


def calculate_metrics(account, trades):
    t = settled_trades(trades)
    p = t["profit"]
    wins, losses = p[p > 0], p[p < 0]
    gross_profit, gross_loss = float(wins.sum()), float(-losses.sum())
    start = float(account["starting_balance"])
    equity = pd.Series([start] + (start + p.cumsum()).tolist())
    peak = equity.cummax()
    dd = peak - equity
    max_dd = float(dd.max())
    max_dd_pct = float((dd / peak.where(peak > 0) * 100).max())
    net = float(p.sum())
    ws, ls = streaks(p)
    target = float(account["target_balance"])
    current = float(equity.iloc[-1])
    return dict(
        account_id=account["account_id"],
        strategy=account["strategy_name"],
        starting_balance=start,
        realized_equity=current,
        net_profit=net,
        gross_profit=gross_profit,
        gross_loss=gross_loss,
        return_pct=ratio(net * 100, start),
        settled_trades=len(t),
        wins=len(wins),
        losses=len(losses),
        breakeven=int((p == 0).sum()),
        win_rate=ratio(len(wins), len(t)),
        profit_factor=ratio(gross_profit, gross_loss),
        average_win=float(wins.mean()) if len(wins) else None,
        average_loss=float(-losses.mean()) if len(losses) else None,
        expectancy=ratio(net, len(t)),
        max_drawdown=max_dd,
        max_drawdown_pct=max_dd_pct,
        recovery_factor=ratio(net, max_dd),
        longest_win_streak=ws,
        longest_loss_streak=ls,
        settled_fees=float(t["fee"].sum()),
        total_fees=float(account["total_fees"]),
        available_cash=float(account["available_cash"]),
        reserved_capital=float(account["reserved_capital"]),
        exposure_pct=ratio(
            float(account["reserved_capital"]) * 100, float(account["equity_at_cost"])
        ),
        target_balance=target,
        target_progress=ratio(current, target),
        remaining_to_target=max(0, target - current),
    )


def load_strategy_analytics():
    accounts = load_accounts()
    trades = load_trades()
    return pd.DataFrame(
        [
            calculate_metrics(a, trades.loc[trades["account_id"].eq(a["account_id"])])
            for a in accounts.to_dict("records")
        ]
    )


def load_execution_analytics():
    attempts = portfolio_query(
        "SELECT account_id, approved, reason FROM execution_attempts"
    )
    rows = []
    for account_id in load_accounts()["account_id"]:
        a = attempts.loc[attempts["account_id"].eq(account_id)]
        approved = int(a["approved"].eq(1).sum())
        rows.append(
            dict(
                account_id=account_id,
                attempts=len(a),
                approved=approved,
                rejected=int(a["approved"].eq(0).sum()),
                approval_rate=ratio(approved, len(a)),
            )
        )
    rejected = attempts.loc[attempts["approved"].eq(0)]
    reasons = (
        rejected.groupby(["account_id", "reason"]).size().reset_index(name="count")
    )
    return pd.DataFrame(rows), reasons


def load_daily_performance():
    t = settled_trades(load_trades())
    t["date"] = t["settled_at"].dt.floor("D")
    return (
        t.groupby(["account_id", "date"])
        .agg(
            net_profit=("profit", "sum"),
            trades=("trade_id", "count"),
            fees=("fee", "sum"),
        )
        .reset_index()
    )


def load_model_quality():
    # Only executed, settled signals. Probability is for the purchased side.
    t = settled_trades(load_trades())
    t = t.loc[t["account_id"].isin(["B1", "B2", "B3"])].copy()
    if t.empty:
        return {
            "sample_size": 0,
            "brier_score": None,
            "calibration": pd.DataFrame(
                columns=[
                    "bin",
                    "observations",
                    "mean_probability",
                    "observed_frequency",
                ]
            ),
        }
    if (
        not t["side"].isin(["YES", "NO"]).all()
        or not t["outcome"].isin(["YES", "NO"]).all()
    ):
        raise ValueError("Invalid settlement side/outcome")
    t["yes_probability"] = pd.to_numeric(t["probability"], errors="raise").where(
        t["side"].eq("YES"), 1 - pd.to_numeric(t["probability"], errors="raise")
    )
    if not t["yes_probability"].between(0, 1).all():
        raise ValueError("Invalid probability")
    for _, group in t.groupby("ticker"):
        if (
            group["outcome"].nunique() != 1
            or group["yes_probability"].max() - group["yes_probability"].min() > 1e-8
        ):
            raise ValueError("Inconsistent shared contract predictions or outcomes")
    t = t.drop_duplicates("ticker").copy()
    t["actual"] = t["outcome"].eq("YES").astype(int)
    t["bin"] = pd.cut(
        t["yes_probability"], bins=[i / 10 for i in range(11)], include_lowest=True
    )
    calibration = (
        t.groupby("bin", observed=True)
        .agg(
            observations=("actual", "size"),
            mean_probability=("yes_probability", "mean"),
            observed_frequency=("actual", "mean"),
        )
        .reset_index()
    )
    calibration["bin"] = calibration["bin"].astype(str)
    return {
        "sample_size": len(t),
        "brier_score": float(((t["yes_probability"] - t["actual"]) ** 2).mean()),
        "calibration": calibration,
    }


def self_test():
    a = dict(
        account_id="TEST",
        strategy_name="Synthetic",
        starting_balance=15,
        target_balance=100,
        total_fees=0.06,
        available_cash=15.5,
        reserved_capital=0,
        equity_at_cost=15.5,
    )
    t = pd.DataFrame(
        dict(
            status=["SETTLED"] * 3,
            settled_at=[
                "2026-01-01T00:01:00Z",
                "2026-01-01T00:02:00Z",
                "2026-01-01T00:03:00Z",
            ],
            trade_id=[1, 2, 3],
            profit=[0.5, -0.75, 0.75],
            fee=[0.02] * 3,
        )
    )
    m = calculate_metrics(a, t)
    checks = {
        "net profit": m["net_profit"] == 0.5,
        "profit factor": math.isclose(m["profit_factor"], 1.25 / 0.75),
        "drawdown": m["max_drawdown"] == 0.75,
        "win rate": math.isclose(m["win_rate"], 2 / 3),
        "expectancy": math.isclose(m["expectancy"], 0.5 / 3),
        "streaks": streaks([1, 1, -1, -1, -1, 0, 1]) == (2, 3),
        "empty history": calculate_metrics(a, t.iloc[:0])["win_rate"] is None,
        "zero denominator": ratio(1, 0) is None,
    }
    for name, ok in checks.items():
        print(f"{'PASS' if ok else 'FAIL'} | {name}")
    assert all(checks.values())
    print("\nPAPER STRATEGIES")
    print(load_strategy_analytics().to_string(index=False))
    print("\nEXECUTION")
    print(load_execution_analytics()[0].to_string(index=False))
    print("\nMODEL QUALITY")
    print(load_model_quality())
    print("\nDAILY PERFORMANCE")
    print(load_daily_performance())
    print("\nAnalytics validation: PASS | Database access: READ ONLY")


if __name__ == "__main__":
    self_test()
