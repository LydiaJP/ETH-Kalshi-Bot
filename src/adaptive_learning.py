"""Forward-only calibration, policy selection and official-outcome learning."""
import json
import math
import sqlite3
from collections import defaultdict
from contextlib import closing
from statistics import mean, stdev

import numpy as np
from sklearn.linear_model import LogisticRegression

from src.demo_accounting import timestamp
from src.demo_policy import MIN_EDGE
from src.reliable_io import atomic_json, read_json

MODELS = ("combined", "eth_only", "kalshi_only", "market_correction", "calibrated_market")
BASELINE = {"id": "v4-combined", "kind": "baseline", "edge_buffer": 0.0, "early_stop": 0.50}
MIN_TRAIN = 240
MIN_FORWARD = 120
MIN_DAY_BLOCKS = 8
MIN_TRADES = 30
RETRAIN_AFTER = 120


def scores(prediction):
    result = {}
    for name in MODELS:
        value = prediction.get("probability_" + name)
        if value is not None and math.isfinite(float(value)) and 0 <= float(value) <= 1:
            result[name] = float(value)
    return result


def model_probability(model, values, regime, news):
    base = values["combined"]
    if model["kind"] == "baseline":
        return base
    if model["kind"] == "news":
        base = model_probability(model["technical"], values, regime, 0)
        logit = math.log(max(0.005, base) / max(0.005, 1 - base))
        p = 1 / (1 + math.exp(-(logit + model["news_weight"] * news)))
        return max(0.005, min(0.995, p))
    weights, slope, bias = model["regimes"].get(regime, model["global"])
    if any(name not in values for name in weights):
        return base
    blend = sum(values[name] * weight for name, weight in weights.items())
    blend = max(0.005, min(0.995, blend))
    calibrated = 1 / (1 + math.exp(-(slope * math.log(blend / (1 - blend)) + bias)))
    return max(0.005, min(0.995, (calibrated + blend) / 2))


def fit_technical(rows, model_id):
    def fit(group):
        # Weight by Brier loss with shrinkage toward equal weights and recent settled samples.
        y = np.array([row["outcome"] for row in group])
        keys = [name for name in MODELS if all(name in row["models"] for row in group)]
        x = np.array([[row["models"][name] for name in keys] for row in group])
        recent = np.exp(np.linspace(-1.0, 0.0, len(group)))
        brier = np.average((x - y[:, None]) ** 2, weights=recent, axis=0)
        weights = 1 / (0.10 + brier)
        weights /= weights.sum()
        blend = np.clip(x @ weights, 0.005, 0.995)
        logit = np.log(blend / (1 - blend))
        calibrator = LogisticRegression(C=0.25).fit(logit.reshape(-1, 1), y, sample_weight=recent)
        return [dict(zip(keys, weights.tolist())), float(np.clip(calibrator.coef_[0, 0], 0.5, 2)),
                float(np.clip(calibrator.intercept_[0], -0.75, 0.75))]

    regime_sets = defaultdict(list)
    for row in rows:
        regime_sets[row["regime"]].append(row)
    model = {
        "id": model_id, "kind": "technical", "global": fit(rows),
        "regimes": {
            key: fit(group) for key, group in regime_sets.items()
            if len(group) >= 100 and min(sum(row["outcome"] for row in group),
                                         sum(1 - row["outcome"] for row in group)) >= 20
        },
    }
    # The options are predeclared, and this fit slice is never used for promotion evidence.
    candidates = [{**model, "edge_buffer": edge, "early_stop": stop}
                  for edge in (0.0, 0.025) for stop in (0.50, 0.40)]
    return max(candidates, key=lambda candidate: performance(candidate, rows)["pnl"])


def fit_news(rows, technical, model_id):
    eligible = [row for row in rows if abs(row["news"]) >= 0.05]
    count_yes = sum(row["outcome"] for row in eligible)
    if len(eligible) < 100 or min(count_yes, len(eligible) - count_yes) < 20:
        return None
    x = np.array([
        [math.log(p / (1 - p)), row["news"]] for row in eligible
        for p in [np.clip(model_probability(technical, row["models"], row["regime"], 0), 0.005, 0.995)]
    ])
    y = [row["outcome"] for row in eligible]
    fitted = LogisticRegression(C=0.15).fit(x, y)
    return {
        "id": model_id, "kind": "news", "technical": technical, "news_weight": float(np.clip(fitted.coef_[0, 1], -1, 1)),
        "edge_buffer": technical["edge_buffer"], "early_stop": technical["early_stop"],
    }


def replay(model, row, probability):
    """One contract with displayed coverage. Use the next observed quote after a stop."""
    fee_rate = row["fee_rate"]
    options = []
    for side, p in (("YES", probability), ("NO", 1 - probability)):
        ask = row["quotes"].get(side + "_ask")
        if ask is None or ask[1] < 1:
            continue
        # The spread is already paid in the observed ask. Add a further tick for execution uncertainty.
        price = min(0.999, ask[0] + 0.01)
        bound_price = min(price, 0.5)
        cost = price + fee_rate * bound_price * (1 - bound_price) + 0.0201
        edge = p - cost
        if p >= 0.50 and edge >= float(MIN_EDGE) + model["edge_buffer"]:
            options.append((edge, side, cost))
    if not options:
        return None
    _, side, cost = max(options)
    latched = False
    for snapshot in row["exit_quotes"]:
        bid = snapshot.get(side + "_bid")
        if bid is None:
            continue
        if latched and bid[1] >= 1:
            price = max(0, bid[0] - 0.01)
            proceeds = price - fee_rate * price * (1 - price) - 0.0201
            if proceeds > 0:
                return proceeds - cost
        if bid[0] <= cost * (1 - model["early_stop"]):
            latched = True
    return (float((side == "YES") == bool(row["outcome"]))) - cost


def performance(model, rows):
    pairs = []
    pnl, wins, losses = 0.0, 0, 0
    calibration = defaultdict(list)
    for row in rows:
        p = model_probability(model, row["models"], row["regime"], row["news"])
        calibration[min(int(p * 10), 9)].append((p, row["outcome"]))
        result = replay(model, row, p)
        if result is not None:
            pnl += result
            wins += int(result > 0)
            losses += int(result <= 0)
        pairs.append({"day": row["time"][:10], "loss": (p - row["outcome"]) ** 2,
                      "correct": (p >= 0.50) == bool(row["outcome"]), "pnl": result or 0.0})
    return {
        "brier": mean(row["loss"] for row in pairs), "accuracy": mean(row["correct"] for row in pairs),
        "calibration_error": sum(
            abs(mean(p for p, _ in bucket) - mean(y for _, y in bucket)) * len(bucket)
            for bucket in calibration.values()
        ) / len(pairs),
        "pnl": pnl, "trades": wins + losses, "wins": wins, "losses": losses,
        "skipped": len(rows) - wins - losses, "pairs": pairs,
    }


def economic_lower_bound(challenger, incumbent):
    blocks = defaultdict(float)
    for candidate, baseline in zip(challenger["pairs"], incumbent["pairs"]):
        blocks[candidate["day"]] += candidate["pnl"] - baseline["pnl"]
    if len(blocks) < MIN_DAY_BLOCKS:
        return None
    values = list(blocks.values())
    return mean(values) - 2.5 * stdev(values) / math.sqrt(len(values))


def wins_forward(candidate, baseline):
    lower = economic_lower_bound(candidate, baseline)
    return (
        candidate["trades"] >= MIN_TRADES and candidate["pnl"] > 0
        and candidate["brier"] <= baseline["brier"] - 0.001
        and candidate["calibration_error"] <= baseline["calibration_error"] + 0.01
        and lower is not None and lower > 0
    )


def should_roll_back(active, previous):
    lower = economic_lower_bound(previous, active)
    return (
        active["trades"] >= MIN_TRADES and lower is not None and lower > 0
        and (active["pnl"] < 0 or active["brier"] > previous["brier"] + 0.01)
    )


class AdaptiveLearning:
    def __init__(self, root):
        self.report_path = root / "learning_status.json"
        root.mkdir(parents=True, exist_ok=True)
        self.path = root / "learning.db"
        with closing(sqlite3.connect(self.path)) as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS observations (
                    ticker TEXT PRIMARY KEY, time TEXT NOT NULL, close_time TEXT NOT NULL,
                    sample TEXT NOT NULL, outcome INTEGER, resolved_at TEXT, checked_at TEXT
                );
                CREATE TABLE IF NOT EXISTS exit_quotes (
                    ticker TEXT NOT NULL, time TEXT NOT NULL, quotes TEXT NOT NULL,
                    PRIMARY KEY (ticker, time)
                );
                CREATE INDEX IF NOT EXISTS unresolved_contracts
                    ON observations (outcome, close_time);
            """)

    def observe(self, sample):
        ticker = sample["ticker"]
        at = timestamp(sample["time"])
        if at >= timestamp(sample["close_time"]):
            return
        # One decision per contract for validation, with subsequent one-minute bid snapshots for exit replay.
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("""INSERT OR IGNORE INTO observations
                (ticker, time, close_time, sample) VALUES (?, ?, ?, ?)""",
                       (ticker, sample["time"], sample["close_time"], json.dumps(sample, allow_nan=False)))
            db.execute("INSERT OR IGNORE INTO exit_quotes VALUES (?, ?, ?)",
                       (ticker, at.replace(second=0, microsecond=0).isoformat(),
                        json.dumps(sample["quotes"], allow_nan=False)))

    def pending(self, now, limit=3):
        with closing(sqlite3.connect(self.path)) as db, db:
            rows = db.execute(
                """SELECT ticker, sample FROM observations WHERE outcome IS NULL AND close_time < ?
                   ORDER BY checked_at, close_time DESC LIMIT ?""", (now.isoformat(), limit),
            ).fetchall()
            db.executemany("UPDATE observations SET checked_at = ? WHERE ticker = ?",
                           ((now.isoformat(), ticker) for ticker, _ in rows))
            return rows

    def label(self, ticker, outcome, now):
        if outcome not in ("yes", "no"):
            return
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(
                "UPDATE observations SET outcome = ?, resolved_at = ? WHERE ticker = ? AND outcome IS NULL",
                (int(outcome == "yes"), now.isoformat(), ticker),
            )

    def recent(self, limit=1600):
        with closing(sqlite3.connect(self.path)) as db:
            events = db.execute("""
                SELECT ticker, sample, outcome, resolved_at FROM observations
                WHERE outcome IS NOT NULL ORDER BY time DESC LIMIT ?
            """, (limit,)).fetchall()
            quotes = defaultdict(list)
            if events:
                for ticker, at, quote in db.execute(
                    "SELECT ticker, time, quotes FROM exit_quotes WHERE time >= ? ORDER BY time",
                    (timestamp(json.loads(events[-1][1])["time"]).replace(second=0, microsecond=0).isoformat(),),
                ):
                    quotes[ticker].append((at, json.loads(quote)))
            count = db.execute("SELECT COUNT(*) FROM observations").fetchone()[0]
        rows = []
        for ticker, sample, outcome, resolved in reversed(events):
            row = json.loads(sample)
            rows.append({**row, "outcome": outcome, "resolved_at": resolved,
                         "exit_quotes": [quote for at, quote in quotes[ticker] if at > row["time"]]})
        return rows, count

    def refresh(self, now):
        rows, count = self.recent()
        rows = [row for row in rows if timestamp(row["resolved_at"]) <= now]
        try:
            report = read_json(self.report_path)
        except FileNotFoundError:
            report = {"technical": BASELINE, "news_champion": None, "history": []}
        history = report["history"]
        active = report["technical"]
        since = now.isoformat()

        def summary(metrics):
            return {key: value for key, value in metrics.items() if key != "pairs"}

        def event(name, **details):
            history.append({"time": since, "event": name, **details})

        if report.get("previous"):
            forward = [row for row in rows if row.get("prediction_at", row["time"]) > report["promoted_at"]]
            if len(forward) >= MIN_FORWARD:
                old, new = performance(report["previous"], forward), performance(active, forward)
                if should_roll_back(new, old):
                    report["technical"] = active = report.pop("previous")
                    report["news_champion"] = None
                    report["candidate"] = None
                    event("technical_rollback", champion=active["id"])
        if report.get("news_champion"):
            forward = [row for row in rows if row.get("prediction_at", row["time"]) > report["news_promoted_at"]]
            if len(forward) >= MIN_FORWARD:
                fresh, technical = performance(report["news_champion"], forward), performance(active, forward)
                if should_roll_back(fresh, technical):
                    report["news_champion"] = None
                    event("news_rollback", champion=active["id"])

        candidate = report.get("candidate")
        if candidate:
            forward = [row for row in rows if row.get("prediction_at", row["time"]) > candidate["fit_at"]]
            report["forward_contracts"] = len(forward)
            if len(forward) >= MIN_FORWARD and len({row["time"][:10] for row in forward}) >= MIN_DAY_BLOCKS:
                incumbent = performance(active, forward)
                test = performance(candidate["technical"], forward)
                report["latest_validation"] = {"technical": summary(test), "incumbent": summary(incumbent)}
                if wins_forward(test, incumbent):
                    report.update(previous=active, technical=candidate["technical"], promoted_at=since,
                                  news_champion=None)
                    active = report["technical"]
                    event("technical_promoted", champion=active["id"], contracts=len(forward))
                shadow = candidate.get("news")
                if shadow and shadow["technical"]["id"] == active["id"]:
                    shadow_result = performance(shadow, forward)
                    comparator = performance(report["news_champion"] or active, forward)
                    report["latest_validation"]["news"] = summary(shadow_result)
                    if wins_forward(shadow_result, comparator) and wins_forward(shadow_result, performance(active, forward)):
                        report.update(news_champion=shadow, news_promoted_at=since)
                        event("news_promoted", champion=shadow["id"], contracts=len(forward))
                report["candidate"] = None
                event("forward_validation_finished", contracts=len(forward))

        last_fit = report.get("last_fit", "")
        new_labels = sum(row["resolved_at"] > last_fit for row in rows)
        if not report.get("candidate") and len(rows) >= MIN_TRAIN and new_labels >= RETRAIN_AFTER:
            fit = rows[-720:]
            positives = sum(row["outcome"] for row in fit)
            if min(positives, len(fit) - positives) >= 40:
                report["candidate"] = {
                    "fit_at": since, "technical": fit_technical(fit, "technical-" + since),
                    "news": fit_news(fit, active, "news-" + since),
                }
                report.update(last_fit=since, forward_contracts=0)
                event("challengers_frozen", training_contracts=len(fit))

        groupings = defaultdict(list)
        for row in rows[-720:]:
            for key in [row["regime"], *row.get("patterns", [])]:
                groupings[key].append(row)
        patterns = []
        for name, group in groupings.items():
            if len(group) >= 20:
                result = performance(active, group)
                patterns.append({
                    "pattern": name, "settled": len(group), "yes_rate": mean(row["outcome"] for row in group),
                    **summary(result),
                })

        drift = None
        if len(rows) >= 120:
            losses = performance(active, rows[-120:])["pairs"]
            previous_brier = mean(row["loss"] for row in losses[:60])
            recent_brier = mean(row["loss"] for row in losses[60:])
            drift = {"recent_brier": recent_brier, "previous_brier": previous_brier,
                     "detected": recent_brier > previous_brier + 0.05}
        report.update(updated_at=since, observed=count, settled=len(rows), patterns=patterns,
                      drift=drift, history=history[-100:])
        if report.get("candidate") and rows:
            latest = rows[-1]
            candidate = report["candidate"]
            shadow = candidate.get("news")
            if shadow:
                report["news_shadow_probability"] = model_probability(
                    shadow, latest["models"], latest["regime"], latest["news"],
                )
        atomic_json(self.report_path, report)
        return report
