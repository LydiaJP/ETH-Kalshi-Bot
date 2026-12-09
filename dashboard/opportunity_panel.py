import streamlit as st
import pandas as pd

from dashboard.data_loader import (
    LIVE,
    read_json,
    timestamp_age,
    load_latest_prediction,
)


def render_opportunity_panel():

    st.subheader("Opportunity Intelligence")

    st.caption("B5 Capital-Aware AI · Experimental shadow evaluation")

    result = read_json(LIVE / "opportunities" / "latest_opportunity.json")

    if not result:
        st.info("Waiting for opportunity analysis.")
        return

    age = timestamp_age(result.get("timestamp"))
    prediction_age = timestamp_age(result.get("decision_time"))

    prediction = load_latest_prediction()

    if (
        age is None
        or age > 10
        or prediction_age is None
        or prediction_age > 30
        or result.get("status") != "READY"
        or not prediction.get("is_current")
        or result.get("ticker") != prediction.get("ticker")
    ):
        st.warning(
            "Waiting for fresh opportunity data: "
            + str(result.get("reason") or "Data not current")
        )
        return

    best = result.get("best_opportunity")

    if not best:
        st.info("No qualifying opportunity.")
        return

    action = best.get("action", "WAIT")

    if action == "ENTRY_CANDIDATE":
        st.success("ENTER — Experimental opportunity identified")
    elif action == "WAIT":
        st.warning("WAIT — Entry requirements not satisfied")
    else:
        st.info("SKIP — Opportunity rejected")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Opportunity Score", f"{best['score']:.1f}/100")

    c2.metric("Direction", best["side"])

    c3.metric("Probability", f"{best['probability']:.1%}")

    c4.metric("Proposed Investment", f"${best['cost']:.2f}")

    st.progress(max(0.0, min(1.0, best["score"] / 100)))

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Expected Profit", f"${best['expected_profit']:+.3f}")

    c2.metric("Expected ROI", f"{best['expected_roi']:.1%}")

    c3.metric("Net Edge", f"{best['net_edge'] * 100:.2f}¢")

    c4.metric("Contract Quantity", best["quantity"])

    st.caption(
        f"Decision: {best.get('reason', 'Unavailable')} · Updated {age:.1f}s ago"
    )

    with st.expander("Compare YES and NO opportunities"):
        st.dataframe(
            pd.DataFrame(result.get("opportunities", [])),
            hide_index=True,
            use_container_width=True,
        )

    st.caption(
        "Expected returns are model estimates, not guaranteed "
        "profits. This panel does not place orders."
    )
