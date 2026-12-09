import streamlit as st

from dashboard.demo_panel import ROOT, load_status, seconds_since


def render_research_panel():
    root = ROOT / "data" / "live" / "research"
    learning = load_status(root / "learning_status.json")
    news = load_status(root / "news_status.json")
    health = load_status(root / "research_health.json")
    shadow = load_status(root / "shadow_predictions.json")
    st.header("Learning & News")
    st.caption("Paper uses the fixed V4 Combined model. The public research worker evaluates challengers in shadow.")
    model_tab, news_tab = st.tabs(("Adaptive learning", "News intelligence"))
    with model_tab:
        champion = learning.get("technical", {}).get("id", "v4-combined")
        news_model = learning.get("news_champion") or {}
        c1, c2, c3 = st.columns(3)
        c1.metric("Observed contracts", learning.get("observed", 0))
        c2.metric("Recent settled labels", learning.get("settled", 0))
        c3.metric("Forward contracts in current test", learning.get("forward_contracts", 0))
        st.caption(f"Technical champion: {champion} · News: {news_model.get('id', 'shadow')}")
        if not 0 <= seconds_since(learning.get("updated_at")) <= 600:
            st.warning("Learning telemetry is unavailable or stale. Trading uses the base technical prediction.")
        drift = learning.get("drift")
        if drift:
            if drift["detected"]:
                st.warning("Recent Brier loss increased. Forward validation remains required.")
            st.caption(f"Recent Brier loss {drift['recent_brier']:.4f} · Prior window {drift['previous_brier']:.4f}")
        validation = learning.get("latest_validation", {})
        if validation:
            st.subheader("Last forward evaluation")
            st.dataframe([{"model": key, **value} for key, value in validation.items()], hide_index=True)
        if shadow:
            st.subheader("Latest parallel prediction")
            st.json(shadow)
        if learning.get("patterns"):
            st.subheader("Historical regime and pattern matches")
            st.dataframe(learning["patterns"], hide_index=True)
        with st.expander("Adaptation history"):
            st.dataframe(learning.get("history", [])[::-1], hide_index=True)
        if health and seconds_since(health.get("at")) <= 600:
            st.caption(f"Recent research error: {health['stage']} · {health['error']}")

    with news_tab:
        st.caption("Source-weighted headline sentiment · A news model remains in shadow until it passes forward validation.")
        if not 0 <= seconds_since(news.get("updated_at")) <= 300:
            st.warning("News intelligence is unavailable or stale.")
        c1, c2 = st.columns(2)
        tone = news.get("sentiment")
        c1.metric("Decayed headline sentiment", f"{tone:+.2f}" if tone is not None else "—")
        btc = news.get("bitcoin_correlation")
        c2.metric("Recent ETH/BTC return correlation", f"{btc['return_correlation']:.2f}" if btc else "—")
        if news.get("unexpected_impact"):
            st.info("Recent high-impact item · " + news["unexpected_impact"])
        st.subheader("Upcoming economic events")
        st.dataframe(news.get("events", []), hide_index=True)
        st.subheader("Relevant headlines")
        st.dataframe([{
            "headline": row["headline"], "source": row["source"], "category": row["category"],
            "sentiment": {-1: "Negative", 0: "Neutral", 1: "Positive"}[row["sentiment"]],
            "impact": row["impact"], "published_utc": row["published"], "first_seen_utc": row["ingested"],
        } for row in news.get("headlines", [])], hide_index=True)
        st.subheader("Observed ETH reactions")
        st.dataframe(news.get("reactions", []), hide_index=True)
        st.caption("Correlations are descriptive. Each horizon needs at least 30 distinct observation windows.")
        with st.expander("Feed health"):
            st.json(news.get("sources", {}))
