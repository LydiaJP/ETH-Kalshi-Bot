"""Paper entry settings. Never rewrite the user's JSON or saved portfolio."""

from decimal import Decimal, InvalidOperation
import math

# Integral bounds denote counters or seconds. Other ranges accept fractions.
LIMITS = {
    "paper_cash": (0.01, 1_000_000),
    "size_pct": (0.01, 100),
    "stop_pct": (0.01, 100),
    "drawdown_pct": (0.01, 100),
    "portfolio_pct": (0.01, 100),
    "asset_pct": (0.01, 100),
    "correlated_pct": (0.01, 100),
    "max_per_asset": (1, 20),
    "daily_loss": (0.01, 1_000_000),
    "total_loss": (0.01, 1_000_000),
    "loss_streak": (1, 100),
    "daily_orders": (1, 500),
    "max_positions": (1, 20),
    "min_seconds": (1, 899),
    "max_age": (1, 60),
    "prediction_age": (1, 120),
    "max_spread": (0.0, 1),
    "slippage": (0.0, 0.5),
    "fee_rate": (0.0, 1),
}
THRESHOLDS = {"probability": (0.5, 1), "edge": (0.0, 1)}


def normalize_fields(values, fields):
    for key, (lo, hi) in fields.items():
        value = values.get(key)
        if type(value) not in (float, int, str):
            continue
        try:
            n = Decimal(str(value))
            if not n.is_finite() or not Decimal(str(lo)) <= n <= hi:
                continue
            if type(lo) is int:
                if n == n.to_integral_value():
                    values[key] = int(n)
            elif Decimal(str(float(n))) == n:
                values[key] = float(n)
        except InvalidOperation:
            continue


def normalize(k):
    normalize_fields(k, LIMITS)
    normalize_fields(k, {"exposure": (0.01, 1000000)})
    normalize_fields(k, {"news_seconds": (60, 3600), "refresh_seconds": (2, 30)})
    for cfg in k["assets"].values():
        normalize_fields(cfg, THRESHOLDS)
    return k


def errors(k):
    for key in ("compound", "news_enabled"):
        if type(k.get(key)) is not bool:
            yield key + " must be boolean"
    if (
        k.get("mode", "paper") != "paper"
        or k.get("live_trading_enabled", False) is not False
    ):
        yield "paper mode required with live trading disabled"
    yield from check(k, LIMITS)
    if "exposure" in k:
        yield from check(k, {"exposure": (0.01, 1000000)})
    for asset, cfg in k["assets"].items():
        if type(cfg.get("enabled")) is not bool:
            yield asset + ".enabled must be boolean"
        yield from check(cfg, THRESHOLDS, asset + ".")


def check(values, fields, prefix=""):
    for key, (lo, hi) in fields.items():
        value = values.get(key)
        types = (int,) if type(lo) is int else (int, float)
        if type(value) not in types or not lo <= value <= hi:
            kind = "integer" if type(lo) is int else "number"
            yield f"{prefix}{key} expected {kind} in [{lo}, {hi}], got {type(value).__name__}"


def legacy_rejections(k):
    """Reproduce the pre-fix veto for local diagnosis without printing values."""
    for key, v in k.items():
        if key in ("assets", "compound", "news_enabled"):
            continue
        if (
            type(v) not in (int, float)
            or not math.isfinite(v)
            or v < 0
            or (key == "loss_streak" and (type(v) is not int or v < 1))
        ):
            yield key
