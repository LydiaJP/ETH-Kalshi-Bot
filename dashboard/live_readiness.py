import streamlit as st

from src.account_exposure import AccountExposureAudit
from src.live_order_journal import LiveOrderJournal


def render_live_readiness():
    st.markdown("### Live Execution Readiness")

    try:
        journal = LiveOrderJournal()
        state = journal.status()

    except Exception as exc:
        st.error(f"Live journal unavailable: {exc}")
        return

    try:
        audit = AccountExposureAudit().run()

    except Exception as exc:
        audit = None
        st.warning(f"Account verification unavailable: {exc}")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Live execution",
        "LOCKED",
    )

    c2.metric(
        "Live safety lock",
        "ACTIVE" if state["halted"] else "UNLOCKED",
    )

    c3.metric(
        "Unresolved orders",
        state["unresolved_orders"],
    )

    st.caption("Safety reason: " + state["halt_reason"])

    if audit is not None:
        st.markdown("#### Actual Kalshi Capital")

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Total account cash",
            f"${float(audit['total_cash']):.2f}",
        )

        c2.metric(
            "Exchange cash",
            f"${float(audit['exchange_cash']):.2f}",
        )

        c3.metric(
            "Maximum allocation",
            f"${float(audit['exchange_cash']) * 0.10:.2f}",
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Active positions",
            len(audit["active_positions"]),
        )

        c2.metric(
            "Active orders",
            len(audit["active_orders"]),
        )

        c3.metric(
            "Snapshot age",
            f"{audit['snapshot_age_seconds']:.1f}s",
        )

        if audit["audit_passed"]:
            st.success("Account exposure audit passed.")
        else:
            st.error("Account exposure audit blocked.")

            for blocker in audit["blockers"]:
                st.warning(blocker)

        st.caption(
            "Exchange-specific capital is used conservatively. "
            "Cross-exchange spending is not verified."
        )

    st.markdown("#### Execution Safety Checklist")

    checks = {
        "Account exposure verified": (audit is not None and audit["audit_passed"]),
        "No unresolved local orders": (state["unresolved_orders"] == 0),
        "Persistent safety lock active": state["halted"],
        "Authenticated submission validated": False,
        "Actual exchange fills reconciled": False,
        "Production activation authorized": False,
    }

    for label, passed in checks.items():
        if passed:
            st.markdown(f"✅ {label}")
        else:
            st.markdown(f"⏳ {label}")

    with st.expander("Unresolved order journal"):
        orders = journal.unresolved()

        if orders:
            columns = [
                "client_order_id",
                "ticker",
                "side",
                "action",
                "state",
                "reserved_amount",
                "updated_at",
            ]

            st.dataframe(
                [{key: order.get(key) for key in columns} for order in orders],
                hide_index=True,
                use_container_width=True,
            )
        else:
            st.info("No unresolved live orders.")

    with st.expander("Order state summary"):
        if state["order_counts"]:
            st.json(state["order_counts"])
        else:
            st.info("No live order records.")

    st.warning(
        "Production execution is disabled. "
        "Passing local checks does not authorize real orders."
    )
