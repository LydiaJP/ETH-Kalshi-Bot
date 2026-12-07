
"""Read-only shadow execution reports from one published batch."""

import json
import re
from pathlib import Path
from datetime import datetime, timezone

import pandas as pd


ROOT = (
    Path(__file__).resolve().parents[1]
    / "data/shadow_evaluation"
)

TABLES = (
    "shadow_decisions",
    "shadow_strategy_metrics",
    "shadow_disagreements",
    "shadow_signal_metrics",
    "shadow_reconciliation",
)


def load_batch(root=ROOT):

    def read(path):
        return json.loads(
            path.read_text(encoding="utf-8")
        )

    pointer = read(root / "current_batch.json")
    name = pointer["batch"]

    if not re.fullmatch(r"[a-f0-9]{32}", name):
        raise ValueError("Invalid batch ID")

    folder = root / "batches" / name

    a = read(folder / "shadow_summary.json")

    r = read(
        folder / "shadow_reconciliation_summary.json"
    )

    tables = {
        k: pd.read_csv(folder / (k + ".csv"))
        for k in TABLES
    }

    for k in (
        "evaluations",
        "unique_signals",
        "invalid_lines",
        "conflicting_duplicates",
    ):
        if a[k] != r[k]:
            raise ValueError("Report mismatch: " + k)

    for k in (
        "shadow_decisions",
        "shadow_reconciliation",
    ):
        if len(tables[k]) != a["evaluations"]:
            raise ValueError("Row count mismatch: " + k)

    if (
        len(tables["shadow_signal_metrics"])
        != a["unique_signals"]
        or sum(r["statuses"].values())
        != a["evaluations"]
    ):
        raise ValueError(
            "Signal or status count mismatch"
        )

    for report in (a, r):

        if (
            report["live_trading_enabled"] is not False
            or report["execution_promotion_approved"]
            is not False
        ):
            raise ValueError("Unexpected safety flags")

    age = (
        datetime.now(timezone.utc)
        - datetime.fromisoformat(pointer["published_at"])
    ).total_seconds()

    try:
        status = read(
            root / "coordinator_status.json"
        )

    except (OSError, ValueError):
        status = {}

    return pointer, a, r, tables, age, status


def render_execution_intelligence():

    import streamlit as st

    st.header("Execution Intelligence")

    st.caption(
        "REST vs WebSocket · shadow research · read-only"
    )

    try:
        p, a, r, t, age, status = load_batch()

    except (OSError, ValueError, KeyError, TypeError) as exc:

        st.warning(
            f"Shadow reports unavailable: {exc}"
        )

        return

    st.caption(
        f"Published {p['published_at']} · "
        f"Batch {p['batch'][:8]} · Age {age:.1f}s"
    )

    if (
        not 0 <= age <= 150
        or status.get("status") != "READY"
        or status.get("batch") != p["batch"]
    ):
        st.warning(
            "Latest saved batch shown; coordinator "
            "freshness or readiness is not confirmed."
        )

    else:
        st.caption(
            "Recent publication · coordinator READY"
        )

    def fmt(v, pattern):
        return "—" if v is None else format(v, pattern)

    def metrics(items):

        for col, (label, value) in zip(
            st.columns(len(items)),
            items,
        ):
            col.metric(label, value)

    metrics([
        (
            "Coverage",
            fmt(a["comparison_coverage"], ".1%"),
        ),
        (
            "Approval agreement",
            fmt(a["approval_agreement"], ".1%"),
        ),
        (
            "Quantity agreement",
            fmt(a["quantity_agreement"], ".1%"),
        ),
        (
            "Mean book age",
            fmt(a["mean_book_age_ms"], ".2f") + " ms",
        ),
    ])

    st.caption(
        f"Compared: {a['compared']} · "
        f"Quantity comparisons: "
        f"{a['quantity_comparisons']} · "
        f"Blocked: {a['blocked']} · "
        f"Max book age: "
        f"{fmt(a['max_book_age_ms'], '.2f')} ms. "
        "Book age is receipt freshness, "
        "not execution latency."
    )

    st.subheader("Settled paired performance")

    metrics([
        (
            "REST paper profit",
            "$" + fmt(r["paired_actual_profit"], ",.2f")
            if r["paired_actual_profit"] is not None
            else "—",
        ),
        (
            "WebSocket hypothetical profit",
            "$" + fmt(r["paired_shadow_profit"], ",.2f")
            if r["paired_shadow_profit"] is not None
            else "—",
        ),
        (
            "Paired difference",
            "$" + fmt(r["paired_profit_delta"], "+.2f")
            if r["paired_profit_delta"] is not None
            else "—",
        ),
    ])

    st.caption(
        f"Paired settled account evaluations: "
        f"{r['paired_settled']}. "
        "Separate experimental accounts share signals; "
        "totals are not a single portfolio. "
        "WebSocket-only approvals are not included "
        "in paired settlement profits."
    )

    st.subheader("Observation gate")

    for label, n, d in [
        (
            "Complete signals",
            a["complete_signals"],
            a["target_signals"],
        ),
        (
            "Account evaluations",
            a["evaluations"],
            a["target_evaluations"],
        ),
    ]:

        st.progress(
            min(1, max(0, n / d)),
            text=f"{label}: {n} / {d}",
        )

    st.info(
        "Initial observation gate met; "
        "promotion still locked."
        if a["initial_observation_gate_met"]
        else
        "Promotion locked — "
        "initial observation gate not met."
    )

    st.caption(
        f"Invalid records: {a['invalid_lines']} · "
        f"Conflicting duplicates: "
        f"{a['conflicting_duplicates']} · "
        f"Invalid-age approvals: "
        f"{a['approved_invalid_age']}"
    )

    st.subheader("Database reconciliation")

    st.dataframe(
        pd.DataFrame(
            list(r["statuses"].items()),
            columns=["Status", "Count"],
        ),
        hide_index=True,
    )

    tabs = st.tabs([
        "Accounts",
        "Decisions",
        "Differences",
        "Reconciliation",
        "Signals",
    ])

    for tab, key in zip(tabs, (
        "shadow_strategy_metrics",
        "shadow_decisions",
        "shadow_disagreements",
        "shadow_reconciliation",
        "shadow_signal_metrics",
    )):

        with tab:

            st.dataframe(
                t[key],
                hide_index=True,
                use_container_width=True,
            )

    st.caption(
        "Live trading disabled. No execution promotion "
        "is authorized by this page."
    )
