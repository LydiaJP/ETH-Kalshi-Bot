"""Read-only dashboard adapter for the local streaming coordinator."""
import json
import math
from datetime import datetime, timezone
from pathlib import Path

STREAM = Path(__file__).resolve().parents[1] / 'data/live/stream'
MAX_AGE = 2.0


def read_snapshot(name, root=STREAM):
    try:
        value = json.loads((Path(root) / name).read_text(encoding='utf-8'))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def stamp(value):
    try:
        result = datetime.fromisoformat(value.replace('Z', '+00:00'))
        return result if result.tzinfo else None
    except (AttributeError, ValueError, TypeError):
        return None


def age(value, now):
    t = stamp(value)
    return (now-t).total_seconds() if t else None


def fresh(value, now, limit=MAX_AGE):
    a = age(value, now)
    return a is not None and 0 <= a <= limit


def number(value):
    try:
        if isinstance(value, bool):
            return None
        n = float(value)
        return n if math.isfinite(n) else None
    except (ValueError, TypeError, OverflowError):
        return None


def levels(value):
    if not isinstance(value, list):
        raise ValueError('Missing depth')
    result = []
    seen = set()
    for row in value:
        if not isinstance(row, (list, tuple)) or len(row) != 2:
            raise ValueError('Invalid depth row')
        p, q = map(number, row)
        if p is None or q is None or not 0 < p < 1 or q <= 0 or p in seen:
            raise ValueError('Invalid depth value')
        seen.add(p)
        result.append((p,q))
    return sorted(result, reverse=True)


def load_stream(root=STREAM, now=None):
    status = read_snapshot('stream_status.json', root)
    book = read_snapshot('latest_orderbook.json', root)
    ticker = read_snapshot('latest_ticker.json', root)
    now = now or datetime.now(timezone.utc)
    symbol = status.get('ticker')
    end = stamp(status.get('contract_end'))
    start = stamp(status.get('contract_start'))
    result = dict(ticker=symbol, contract_start=start, contract_end=end,
                  seconds_remaining=max(0,(end-now).total_seconds()) if end else None,
                  market_data_ready=False, execution_ready=False, ticker_ready=False,
                  reason='UNAVAILABLE', quotes={}, yes_levels=[], no_levels=[],
                  ticker_data={}, status=status, book_age_seconds=age(book.get('updated_at'),now),
                  live_trading_enabled=False)
    def fail(reason):
        result['reason'] = reason
        return result
    if not status or not book:
        return fail('MISSING_SNAPSHOT')
    if not fresh(status.get('timestamp'),now,3):
        return fail('STALE_HEARTBEAT')
    if status.get('connected') is not True or book.get('connected') is not True:
        return fail('DISCONNECTED')
    if not symbol or book.get('ticker') != symbol or stamp(book.get('contract_end')) != end:
        return fail('ROLLOVER_PENDING')
    if not start or not end or not start <= now < end:
        return fail('CONTRACT_INACTIVE')
    if any(x.get('live_trading_enabled') is not False for x in (status,book)):
        return fail('UNSAFE_MODE')
    if not {'ticker','orderbook_delta','fill'}.issubset(status.get('subscriptions') or []):
        return fail('SUBSCRIPTION_PENDING')
    if book.get('book_valid') is not True or book.get('market_data_ready') is not True:
        return fail(book.get('readiness_reason','BOOK_NOT_READY'))
    if not fresh(book.get('timestamp'),now) or not fresh(book.get('updated_at'),now):
        return fail('STALE_ORDERBOOK')
    try:
        yes,no = levels(book.get('yes_levels')),levels(book.get('no_levels'))
    except ValueError:
        return fail('INVALID_DEPTH')
    y,n = yes[0][0] if yes else None,no[0][0] if no else None
    if y is None and n is None:
        return fail('EMPTY_ORDERBOOK')
    if y is not None and n is not None and y+n > 1+1e-9:
        return fail('CROSSED_ORDERBOOK')
    quotes = dict(yes_bid=y,no_bid=n,yes_ask=1-n if n is not None else None,
                  no_ask=1-y if y is not None else None,
                  spread=max(0,1-y-n) if y is not None and n is not None else None)
    yd,nd=sum(q for _,q in yes[:10]),sum(q for _,q in no[:10])
    two = y is not None and n is not None
    result.update(market_data_ready=True,execution_ready=two and book.get('execution_ready') is True,
                  reason='READY' if two and book.get('execution_ready') is True else 'ONE_SIDED_LIQUIDITY' if not two else 'EXECUTION_NOT_READY',
                  quotes=quotes,yes_levels=yes,no_levels=no,yes_depth_10=yd,no_depth_10=nd,
                  imbalance=(yd-nd)/(yd+nd) if yd+nd else None)
    raw=ticker.get('data')
    if (isinstance(raw,dict) and ticker.get('ticker')==symbol and raw.get('market_ticker')==symbol
        and stamp(ticker.get('contract_end'))==end and ticker.get('ready') is True
        and ticker.get('connected') is True and ticker.get('live_trading_enabled') is False
        and fresh(ticker.get('timestamp'),now) and fresh(raw.get('time'),now)):
        result.update(ticker_ready=True,ticker_data={k:number(raw.get(k)) for k in ('price_dollars','volume_fp','open_interest_fp','last_trade_size_fp')})
    return result


if __name__ == '__main__':
    import sys
    import tempfile
    from datetime import timedelta
    if '--test' not in sys.argv:
        print(json.dumps(load_stream(),default=str,indent=2))
    else:
        now=datetime.now(timezone.utc); t=now.isoformat(); end=(now+timedelta(minutes=5)).isoformat()
        s=dict(timestamp=t,ticker='TEST',contract_start=(now-timedelta(minutes=10)).isoformat(),contract_end=end,connected=True,live_trading_enabled=False,subscriptions=['ticker','orderbook_delta','fill'])
        b=dict(timestamp=t,updated_at=t,ticker='TEST',contract_end=end,connected=True,live_trading_enabled=False,book_valid=True,market_data_ready=True,execution_ready=True,yes_levels=[['.60','10']],no_levels=[['.39','20']])
        with tempfile.TemporaryDirectory() as d:
            def check(label, changes, expected, status_changes=None):
                for name,obj in [('stream_status.json',dict(s,**(status_changes or {}))),('latest_orderbook.json',dict(b,**changes))]:
                    (Path(d)/name).write_text(json.dumps(obj))
                actual=load_stream(d,now)['reason']; assert actual==expected,(label,actual); print('PASS',label)
            check('two-sided',{},'READY')
            check('one-sided',{'no_levels':[]},'ONE_SIDED_LIQUIDITY')
            check('crossed',{'no_levels':[['.50','20']]},'CROSSED_ORDERBOOK')
            check('stale',{'updated_at':(now-timedelta(seconds=3)).isoformat()},'STALE_ORDERBOOK')
            check('future',{'updated_at':(now+timedelta(seconds=1)).isoformat()},'STALE_ORDERBOOK')
            check('rollover mismatch',{'ticker':'OLD'},'ROLLOVER_PENDING')
            check('disconnected',{'connected':False},'DISCONNECTED')
            check('invalid depth',{'yes_levels':[['.6','-1']]},'INVALID_DEPTH')
            check('unsafe mode',{'live_trading_enabled':True},'UNSAFE_MODE')
            check('stale heartbeat',{},'STALE_HEARTBEAT',{'timestamp':(now-timedelta(seconds=4)).isoformat()})
