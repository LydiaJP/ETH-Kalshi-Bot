"""Read-only market overview; no order submission or account access."""
import math
from dashboard.stream_data import load_stream
from dashboard.stream_charts import build_orderbook_chart, build_depth_chart


def price(value):
    return '—' if value is None else f'{value*100:.2f}¢'


def quantity(value):
    return '—' if value is None else f'{value:,.2f}'


def countdown(seconds):
    if seconds is None:
        return '—'
    n = max(0, math.ceil(seconds))
    return f'{n//60:02d}:{n%60:02d}'


def render_stream_panel(snapshot=None):
    import streamlit as st
    s = load_stream() if snapshot is None else snapshot
    st.subheader('Live Kalshi market')
    st.caption(f"{s.get('ticker') or 'Waiting for contract'} · Read-only WebSocket data")
    ready = s.get('market_data_ready') is True
    if not ready:
        st.warning(f"Market data unavailable: {s.get('reason', 'UNKNOWN')}")
        return
    if not s.get('execution_ready'):
        st.warning('One-sided liquidity or execution readiness unavailable. Missing quotes are not zero.')
    q = s.get('quotes', {})
    a,b,c = st.columns(3)
    a.metric('YES ask', price(q.get('yes_ask')))
    b.metric('NO ask', price(q.get('no_ask')))
    c.metric('Spread', price(q.get('spread')))
    a.caption('YES bid: '+price(q.get('yes_bid')))
    b.caption('NO bid: '+price(q.get('no_bid')))
    a,b,c = st.columns(3)
    a.metric('YES bid depth (top 10)', quantity(s.get('yes_depth_10')))
    b.metric('NO bid depth (top 10)', quantity(s.get('no_depth_10')))
    imbalance = s.get('imbalance')
    c.metric('Depth imbalance', '—' if imbalance is None else f'{imbalance:+.2%}')
    if s.get('ticker_ready'):
        t = s.get('ticker_data', {})
        a,b,c = st.columns(3)
        a.metric('Last trade', price(t.get('price_dollars')))
        b.metric('Volume', quantity(t.get('volume_fp')))
        c.metric('Open interest', quantity(t.get('open_interest_fp')))
    else:
        st.caption('Ticker statistics unavailable or stale.')
    a,b = st.columns(2)
    a.plotly_chart(build_orderbook_chart(s), use_container_width=True, key='stream_book')
    b.plotly_chart(build_depth_chart(s), use_container_width=True, key='stream_depth')
    age = s.get('book_age_seconds')
    st.caption('Book receipt age: '+('—' if age is None else f'{age*1000:.0f} ms')+' · Depth is not a directional prediction.')


def test():
    assert price(.001)=='0.10¢' and price(None)=='—'
    assert quantity(.08)=='0.08' and quantity(None)=='—'
    assert countdown(284.7)=='04:45' and countdown(0)=='00:00'
    print('PASS quote formatting, missing values, fractional depth and countdown')

if __name__=='__main__':
    test()
