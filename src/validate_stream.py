import argparse
import csv
import json
import math
import statistics
import time
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

from src.kalshi_client import KalshiClient

ROOT = Path(__file__).resolve().parents[1]
BOOK = ROOT / 'data/live/stream/latest_orderbook.json'
OUTPUT = ROOT / 'data/stream_validation'
FIELDS = ('yes_bid', 'yes_ask', 'no_bid', 'no_ask')
MAX_AGE = 2.0


def now():
    return datetime.now(timezone.utc)


def age(book):
    return (now() - datetime.fromisoformat(book['updated_at'])).total_seconds()


def classify(book):
    if not book.get('connected'):
        return 'DISCONNECTED'
    if now() >= datetime.fromisoformat(book['contract_end']):
        return 'CONTRACT_EXPIRED'
    reason = book.get('readiness_reason', 'UNKNOWN')
    if reason in ('READY', 'ONE_SIDED_LIQUIDITY', 'EMPTY_ORDERBOOK'):
        if not 0 <= age(book) <= MAX_AGE:
            return 'STALE_ORDERBOOK'
    return reason


def rest_quotes(response):
    book = response['orderbook_fp']
    def bid(side):
        levels = []
        for p, q in book[side + '_dollars'] or []:
            p, q = Decimal(str(p)), Decimal(str(q))
            if not p.is_finite() or not q.is_finite() or not 0 < p < 1 or q < 0:
                raise ValueError('Invalid REST level')
            if q > 0:
                levels.append(p)
        return max(levels, default=None)
    y, n = bid('yes'), bid('no')
    if y is not None and n is not None and y+n > 1:
        raise ValueError('Crossed REST book')
    return dict(yes_bid=y, no_bid=n, yes_ask=None if n is None else 1-n, no_ask=None if y is None else 1-y)


def stats(values):
    if not values:
        return None
    return dict(minimum=min(values), median=statistics.median(values), mean=statistics.mean(values), p95=sorted(values)[math.ceil(.95*len(values))-1], maximum=max(values))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--samples', type=int, default=100)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error('Samples must be positive')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    client = KalshiClient()
    rows = []
    try:
        for i in range(args.samples):
            start = time.monotonic()
            row = dict(timestamp=now().isoformat(), sample=i+1)
            try:
                a = json.loads(BOOK.read_text(encoding='utf-8'))
                row.update(ticker=a.get('ticker'), readiness=classify(a))
                if row['readiness'] in ('READY','ONE_SIDED_LIQUIDITY','EMPTY_ORDERBOOK'):
                    row['ws_age_ms'] = age(a)*1000
                    t = time.perf_counter()
                    r = rest_quotes(client.get_orderbook(a['ticker']))
                    row['rest_latency_ms'] = (time.perf_counter()-t)*1000
                    b = json.loads(BOOK.read_text(encoding='utf-8'))
                    if a['ticker'] != b.get('ticker'):
                        row['comparison'] = 'ROLLOVER'
                    elif classify(b) not in ('READY','ONE_SIDED_LIQUIDITY','EMPTY_ORDERBOOK'):
                        row['comparison'] = 'BOOK_CHANGED_HEALTH'
                    elif b['sequence'] < a['sequence']:
                        row['comparison'] = 'SEQUENCE_RESET'
                    else:
                        row['comparison'] = 'COMPARED'
                        for f in FIELDS:
                            x, y, z = a.get(f), b.get(f), r[f]
                            row[f+'_rest'] = None if z is None else float(z)
                            row[f+'_before'] = x
                            row[f+'_after'] = y
                            row[f+'_presence_match'] = (y is None) == (z is None)
                            errors = [float(abs(Decimal(str(v))-z)*100) for v in (x,y) if v is not None and z is not None]
                            row[f+'_nearest_error_cents'] = min(errors) if errors else None
                else:
                    row['comparison'] = 'NOT_AVAILABLE'
            except Exception as exc:
                row['comparison'] = 'ERROR'
                row['error'] = f'{type(exc).__name__}: {exc}'
            rows.append(row)
            print(f"{i+1}/{args.samples} | {row.get('readiness','UNKNOWN')} | {row['comparison']}", flush=True)
            time.sleep(max(0,1-(time.monotonic()-start)))
    finally:
        client.session.close()
    counts = Counter(r.get('readiness','UNKNOWN') for r in rows)
    compared = [r for r in rows if r['comparison']=='COMPARED']
    summary = dict(requested_samples=len(rows), readiness_counts=dict(counts), comparison_counts=dict(Counter(r['comparison'] for r in rows)), market_data_coverage_pct=100*(counts['READY']+counts['ONE_SIDED_LIQUIDITY'])/len(rows), execution_readiness_pct=100*counts['READY']/len(rows), ws_age_ms=stats([r['ws_age_ms'] for r in rows if 'ws_age_ms' in r]), rest_latency_ms=stats([r['rest_latency_ms'] for r in rows if 'rest_latency_ms' in r]), quote_errors={}, live_trading_enabled=False)
    for f in FIELDS:
        values = [r[f+'_nearest_error_cents'] for r in compared if r[f+'_nearest_error_cents'] is not None]
        summary['quote_errors'][f] = dict(numeric_comparisons=len(values), nearest_error_cents=stats(values), presence_match_pct=100*sum(r[f+'_presence_match'] for r in compared)/len(compared) if compared else None, exact_match_pct=100*sum(v<.00001 for v in values)/len(values) if values else None)
    stamp = now().strftime('%Y%m%d_%H%M%S_%f')
    with (OUTPUT/f'comparisons_{stamp}.csv').open('w',newline='',encoding='utf-8') as file:
        writer=csv.DictWriter(file,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader(); writer.writerows(rows)
    (OUTPUT/f'summary_{stamp}.json').write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf-8')
    print('STREAM VALIDATION SUMMARY\n'+json.dumps(summary,indent=2))
    print('Orders placed: 0\nLive trading: DISABLED')

if __name__ == '__main__':
    main()
