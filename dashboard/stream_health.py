"""Read-only connection indicators, using the validated stream snapshot."""
from datetime import datetime, timezone
from dashboard.stream_data import load_stream, age


def health(snapshot, now=None):
    now = now or datetime.now(timezone.utc)
    status = snapshot.get('status') or {}
    heartbeat = age(status.get('timestamp'), now)
    current = heartbeat is not None and 0 <= heartbeat <= 3
    connected = current and status.get('connected') is True
    ready = connected and snapshot.get('market_data_ready') is True
    execution = ready and snapshot.get('execution_ready') is True
    reason = snapshot.get('reason', 'UNAVAILABLE')
    if not current:
        label = 'Heartbeat unavailable or stale'
    elif not connected:
        label = 'Transitioning' if status.get('status') in ('ROLLOVER','CONNECTING','WAITING_FOR_CONTRACT') else 'Disconnected'
    elif execution:
        label = 'Market data ready'
    elif ready:
        label = 'Limited liquidity or readiness'
    else:
        label = 'Connected — data unavailable'
    return dict(label=label, connected=connected, ready=ready, execution=execution,
                heartbeat=heartbeat, current=current, reason=reason,
                subscriptions=len(set(status.get('subscriptions') or []) & {'ticker','fill','orderbook_delta'}),
                rollovers=status.get('rollovers'), reconnects=status.get('reconnects'),
                read_only=status.get('mode')=='read_only' and status.get('live_trading_enabled') is False)


def render_stream_health(snapshot=None):
    import streamlit as st
    s = load_stream() if snapshot is None else snapshot
    h = health(s)
    if h['execution'] and h['read_only']:
        st.success(h['label']+' · Read-only')
    else:
        st.warning(h['label']+' · '+str(h['reason']))
    a,b,c,d = st.columns(4)
    a.metric('Subscriptions', f"{h['subscriptions']}/3" if h['connected'] else '—')
    b.metric('Rollovers', h['rollovers'] if h['current'] and h['rollovers'] is not None else '—')
    c.metric('Reconnects', h['reconnects'] if h['current'] and h['reconnects'] is not None else '—')
    d.metric('Heartbeat age', f"{h['heartbeat']*1000:.0f} ms" if h['current'] else '—')
    st.caption('Execution readiness describes market data only; it does not authorize orders. Counters are for the current coordinator session.')
    if not h['read_only']:
        st.error('Read-only mode not verified.')


def test():
    from datetime import timedelta
    now=datetime.now(timezone.utc)
    status=dict(timestamp=now.isoformat(),connected=True,mode='read_only',live_trading_enabled=False,subscriptions=['ticker','fill','orderbook_delta'])
    s=dict(status=status,market_data_ready=True,execution_ready=True,reason='READY')
    assert health(s,now)['execution']; print('PASS healthy stream')
    assert not health(dict(s,execution_ready=False),now)['execution']; print('PASS limited liquidity')
    assert not health(dict(s,market_data_ready=False),now)['ready']; print('PASS unavailable market data')
    assert not health(dict(s,status=dict(status,timestamp=(now-timedelta(seconds=4)).isoformat())),now)['connected']; print('PASS stale heartbeat')
    assert health(dict(s,status=dict(status,connected=False,status='ROLLOVER')),now)['label']=='Transitioning'; print('PASS rollover')
    assert not health(dict(s,status=dict(status,live_trading_enabled=True)),now)['read_only']; print('PASS unsafe mode warning')

if __name__=='__main__':
    import sys,json
    if '--test' in sys.argv: test()
    else: print(json.dumps(health(load_stream()),indent=2))
