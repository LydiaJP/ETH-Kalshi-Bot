"""Read-only streaming quote adapter; never submits or simulates orders."""
import json
from datetime import datetime, timezone, timedelta
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / 'data/live/stream'

class StreamUnavailable(ValueError):
    pass

def timestamp(value):
    t = datetime.fromisoformat(value.replace('Z', '+00:00'))
    if t.tzinfo is None:
        raise ValueError('Naive timestamp')
    return t

def require(condition, reason):
    if not condition:
        raise StreamUnavailable(reason)

def levels(raw):
    require(isinstance(raw, list) and bool(raw), 'EMPTY_SIDE')
    result = {}
    for p, q in raw:
        p, q = Decimal(str(p)), Decimal(str(q))
        require(p.is_finite() and q.is_finite() and 0 < p < 1 and q > 0 and p not in result, 'INVALID_DEPTH')
        result[p] = q
    return sorted(result.items(), reverse=True)

def validate(book, status, ticker, contract_end, now):
    try:
        end = timestamp(contract_end)
        start = timestamp(status['contract_start'])
        require(start <= now < end and end-start == timedelta(minutes=15), 'CONTRACT_WINDOW')
        for obj in (book, status):
            require(obj['ticker'] == ticker and timestamp(obj['contract_end']) == end, 'CONTRACT_MISMATCH')
            require(obj.get('live_trading_enabled') is False, 'UNSAFE_MODE')
            require(obj.get('status') == 'STREAMING' and all(obj.get(k) is True for k in ('connected','book_valid','fresh','two_sided_liquidity','market_data_ready','execution_ready')), 'NOT_READY')
        require(status.get('mode') == 'read_only', 'UNSAFE_MODE')
        require({'ticker','orderbook_delta','fill'}.issubset(status['subscriptions']), 'SUBSCRIPTIONS')
        heartbeat = (now-timestamp(status['timestamp'])).total_seconds()
        updated = timestamp(book['updated_at'])
        published = timestamp(book['timestamp'])
        age = (now-updated).total_seconds()
        require(0 <= heartbeat <= 3, 'STALE_HEARTBEAT')
        require(start <= updated <= published <= now and 0 <= age <= 2, 'STALE_BOOK')
        require(type(book['sequence']) is int and book['sequence'] >= 0, 'INVALID_SEQUENCE')
        y,n = levels(book['yes_levels']),levels(book['no_levels'])
        yb,nb = y[0][0],n[0][0]
        ya,na = 1-nb,1-yb
        require(yb <= ya, 'CROSSED_BOOK')
        for k,v in [('yes_bid',yb),('no_bid',nb),('yes_ask',ya),('no_ask',na),('spread',ya-yb)]:
            require(abs(Decimal(str(book[k]))-v) <= Decimal('0.00000001'), 'QUOTE_MISMATCH')
        return dict(ticker=ticker, received_at=updated.isoformat(), validated_at=now.isoformat(), source='websocket', sequence=book['sequence'], book_age_seconds=age, heartbeat_age_seconds=heartbeat, yes_bid=float(yb), no_bid=float(nb), yes_ask=float(ya), no_ask=float(na), spread=float(ya-yb), yes_asks=[(1-p,q) for p,q in n], no_asks=[(1-p,q) for p,q in y])
    except StreamUnavailable:
        raise
    except (ValueError, TypeError, KeyError, ArithmeticError, AttributeError) as exc:
        raise StreamUnavailable('INVALID_SNAPSHOT') from exc

def read_book(ticker, contract_end, root=ROOT):
    try:
        status = json.loads((root/'stream_status.json').read_text(encoding='utf-8'))
        book = json.loads((root/'latest_orderbook.json').read_text(encoding='utf-8'))
    except (OSError, ValueError) as exc:
        raise StreamUnavailable('FILES_UNAVAILABLE') from exc
    return validate(book,status,ticker,contract_end,datetime.now(timezone.utc))

def self_test():
    from copy import deepcopy
    now=datetime.now(timezone.utc); end=(now+timedelta(minutes=5)).isoformat(); start=(now-timedelta(minutes=10)).isoformat()
    common=dict(ticker='KXETH15M-TEST',contract_end=end, timestamp=now.isoformat(),status='STREAMING',live_trading_enabled=False, **{k:True for k in ('connected','book_valid','fresh','two_sided_liquidity','market_data_ready','execution_ready')})
    s=dict(common,mode='read_only',contract_start=start,subscriptions=['ticker','orderbook_delta','fill'])
    b=dict(common,updated_at=now.isoformat(),sequence=1,yes_levels=[['.61','2.5']],no_levels=[['.38','3.25']],yes_bid=.61,no_bid=.38,yes_ask=.62,no_ask=.39,spread=.01)
    r=validate(b,s,b['ticker'],end,now)
    assert r['yes_asks']==[(Decimal('.62'),Decimal('3.25'))] and r['no_asks']==[(Decimal('.39'),Decimal('2.5'))]
    print('PASS complementary asks and fractional depth')
    for name, target, key, value in [('stale book','b','updated_at',(now-timedelta(seconds=3)).isoformat()),('future book','b','updated_at',(now+timedelta(seconds=1)).isoformat()),('stale heartbeat','s','timestamp',(now-timedelta(seconds=4)).isoformat()),('wrong contract','b','ticker','OTHER'),('one sided','b','no_levels',[]),('crossed','b','no_levels',[['.5','1']]),('negative depth','b','yes_levels',[['.61','-1']]),('duplicate depth','b','yes_levels',[['.61','1'],['.61','2']]),('unsafe mode','s','live_trading_enabled',True),('missing subscription','s','subscriptions',[]),('quote mismatch','b','yes_ask',.7),('disconnected','s','connected',False),('expired','s','contract_start',(now-timedelta(minutes=20)).isoformat())]:
        bb,ss=deepcopy(b),deepcopy(s); (bb if target=='b' else ss)[key]=value
        try: validate(bb,ss,b['ticker'],end,now)
        except StreamUnavailable: print('PASS '+name)
        else: raise AssertionError(name)

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(); parser.add_argument('--test',action='store_true'); args=parser.parse_args()
    if args.test: self_test()
    else:
        try:
            s=json.loads((ROOT/'stream_status.json').read_text(encoding='utf-8'))
            result=read_book(s['ticker'],s['contract_end'])
            print(json.dumps({**result,'yes_asks':result['yes_asks'][:5],'no_asks':result['no_asks'][:5]},default=str,indent=2))
        except (StreamUnavailable,OSError,ValueError,KeyError) as exc:
            print('BLOCKED:',exc)
            raise SystemExit(1)
