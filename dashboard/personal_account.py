import json
import math
from pathlib import Path
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
ACCOUNT = ROOT / 'data/live/account'

def read(name):
    try:
        data = json.loads((ACCOUNT / name).read_text(encoding='utf-8'))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}

def age(value):
    try:
        seconds = (pd.Timestamp.now(tz='UTC') - pd.Timestamp(value)).total_seconds()
        return seconds if math.isfinite(seconds) and seconds >= 0 else float('inf')
    except (TypeError, ValueError):
        return float('inf')

def money(value):
    try:
        n = float(value) / 100
        return f'${n:,.2f}' if math.isfinite(n) else '—'
    except (ValueError, TypeError):
        return '—'

def rows(snapshot, section, field):
    group = snapshot.get(section, {})
    data = group.get(field, []) if isinstance(group, dict) else []
    return pd.DataFrame(data) if isinstance(data, list) else pd.DataFrame()

def render_personal_account():
    st.subheader('Personal Kalshi account')
    st.caption('PRODUCTION ACCOUNT · READ ONLY · NO AUTOMATED ORDERS')
    snapshot = read('account_snapshot.json')
    status = read('account_status.json')
    if not snapshot:
        st.info('Waiting for account_sync to publish its first snapshot.')
        return
    current = (status.get('status') == 'CONNECTED' and status.get('connected') is True
               and snapshot.get('connected') is True and age(snapshot.get('timestamp')) <= 30
               and age(status.get('timestamp')) <= 30 and status.get('last_success') == snapshot.get('timestamp')
               and snapshot.get('live_trading_enabled') is False)
    if current:
        st.success('Account monitor connected · recent snapshot')
    else:
        st.warning('Account snapshot stale or monitor unavailable. Values below are last recorded, not live.')
    st.caption(f"Last snapshot: {snapshot.get('timestamp', 'Unknown')} · UTC")
    balance = snapshot.get('balance', {})
    c1,c2,c3 = st.columns(3)
    c1.metric('Available cash', money(balance.get('balance')))
    c2.metric('Reported portfolio value', money(balance.get('portfolio_value')))
    c3.metric('Access mode', 'Read-only')
    positions = rows(snapshot, 'positions', 'market_positions')
    events = rows(snapshot, 'positions', 'event_positions')
    orders = rows(snapshot, 'orders', 'orders')
    fills = rows(snapshot, 'fills', 'fills')
    settlements = rows(snapshot, 'settlements', 'settlements')
    qty = next((x for x in ('position_fp','position') if x in positions), None)
    active = positions.iloc[0:0] if positions.empty else None
    if qty:
        numeric = pd.to_numeric(positions[qty], errors='coerce')
        if numeric.notna().all():
            active = positions[numeric.ne(0)]
    resting = orders.iloc[0:0] if orders.empty else (orders[orders['status'].eq('resting')] if 'status' in orders else None)
    c1,c2,c3,c4 = st.columns(4)
    c1.metric('Nonzero market positions', len(active) if active is not None else 'Unknown')
    c2.metric('Resting orders', len(resting) if resting is not None else 'Unknown')
    c3.metric('Fill records', len(fills))
    c4.metric('Settlement records', len(settlements))
    for section in ('positions','orders','fills','settlements'):
        if snapshot.get(section, {}).get('complete') is not True:
            st.warning(f'{section.title()} pagination incomplete or unverified.')
    tabs = st.tabs(['Positions','Orders','Fills','Settlements','Performance'])
    def table(df):
        if df.empty:
            st.info('No records returned.')
        else:
            st.dataframe(df, hide_index=True, use_container_width=True)
    with tabs[0]:
        st.markdown('**Nonzero positions**')
        if active is None: st.info('Position quantity schema not recognized.')
        else: table(active)
        with st.expander('All market and event position records'):
            table(positions); table(events)
    with tabs[1]:
        st.markdown('**Resting orders**')
        if resting is None: st.info('Order status schema not recognized.')
        else: table(resting)
        st.markdown('**All returned orders**'); table(orders)
    with tabs[2]: table(fills)
    with tabs[3]: table(settlements)
    with tabs[4]:
        st.info('Historical P&L, fees, win rate and equity curve require transaction reconciliation. No lifetime return is inferred from cash or settlement counts.')
        st.caption('Returned history may exclude archived transactions. Account endpoints are sampled sequentially, not atomically.')
