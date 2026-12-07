from html import escape
import pandas as pd
import streamlit as st
from dashboard.data_loader import load_latest_prediction, bot_is_running

@st.fragment(run_every=1)
def render_contract_timer():
    p = load_latest_prediction()
    try:
        now = pd.Timestamp.now(tz='UTC')
        start = pd.Timestamp(p['contract_start'])
        end = pd.Timestamp(p['contract_end'])
        duration = (end-start).total_seconds()
        if duration <= 0 or not start <= now < end or not bot_is_running():
            raise ValueError('No active confirmed window')
        remaining = max(0, int((end-now).total_seconds()))
        color = '#2DD4BF' if remaining > 300 else '#FBBF24' if remaining > 60 else '#F87171'
        progress = min(100,max(0,100*(1-(end-now).total_seconds()/duration)))
        ticker = escape(str(p.get('ticker','Unknown')))
        eastern = end.tz_convert('America/New_York').strftime('%I:%M:%S %p %Z')
        st.html(f'''<div style="background:#131D2D;border:1px solid #233044;border-radius:16px;padding:20px;text-align:center;margin-bottom:12px"><div style="color:#94A3B8;font-size:13px;letter-spacing:2px">CONTRACT COUNTDOWN · {ticker}</div><div style="font-size:64px;font-weight:700;font-variant-numeric:tabular-nums;color:{color};line-height:1.2">{remaining//60:02d}:{remaining%60:02d}</div><div style="color:#94A3B8">Closes {eastern} · recorded contract window</div><div style="background:#233044;border-radius:8px;height:7px;margin-top:16px"><div style="width:{progress:.2f}%;background:{color};height:7px;border-radius:8px"></div></div></div>''')
    except (KeyError, TypeError, ValueError, OverflowError):
        st.info('Contract countdown: waiting for a confirmed active contract window.')


def render_stream_timer(snapshot):
    """Render only the confirmed streaming contract, from the shared snapshot."""
    import math
    from dashboard.stream_health import health
    h = health(snapshot)
    start, end = snapshot.get('contract_start'), snapshot.get('contract_end')
    now = pd.Timestamp.now(tz='UTC')
    if not h['connected'] or not snapshot.get('market_data_ready') or not start or not end or not start <= now < end:
        st.info('Contract countdown: waiting for confirmed streaming contract.')
        return
    duration = (end-start).total_seconds()
    remaining = max(0, math.ceil((end-now).total_seconds()))
    progress = min(100,max(0,100*(now-start).total_seconds()/duration))
    color = '#2DD4BF' if remaining > 300 else '#FBBF24' if remaining > 60 else '#F87171'
    ticker = escape(str(snapshot.get('ticker','Unknown')))
    eastern = pd.Timestamp(end).tz_convert('America/New_York').strftime('%I:%M:%S %p %Z')
    st.html(f'''<div style="background:#131D2D;border:1px solid #233044;border-radius:16px;padding:20px;text-align:center;margin-bottom:12px"><div style="color:#94A3B8;font-size:13px;letter-spacing:2px">CONTRACT COUNTDOWN · {ticker}</div><div style="font-size:64px;font-weight:700;font-variant-numeric:tabular-nums;color:{color};line-height:1.2">{remaining//60:02d}:{remaining%60:02d}</div><div style="color:#94A3B8">Closes {eastern} · streaming contract</div><div style="background:#233044;border-radius:8px;height:7px;margin-top:16px"><div style="width:{progress:.2f}%;background:{color};height:7px;border-radius:8px"></div></div></div>''')
