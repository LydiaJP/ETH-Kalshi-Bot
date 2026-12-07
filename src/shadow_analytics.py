"""Read-only shadow candidate analytics; no trading or database access."""
import argparse
import csv
import json
import math
import os
import statistics
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ACCOUNTS = {'B1', 'B2', 'B3'}

def number(x):
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) else None

def difference(a, b):
    a, b = number(a), number(b)
    return None if a is None or b is None else a-b

def load(path):
    rows, counts = {}, Counter()
    if not path.exists():
        return [], counts
    with path.open(encoding='utf-8') as f:
        for line in f:
            counts['raw_lines'] += 1
            try:
                r = json.loads(line)
                assert isinstance(r, dict) and r['account_id'] in ACCOUNTS
                assert isinstance(r['signal_id'], str) and r['signal_id']
                assert r['status'] in ('COMPARED','BLOCKED')
                assert type(r['rest_approved']) is bool and type(r['stream_approved']) is bool
                assert r['status'] != 'BLOCKED' or not r['stream_approved']
                assert r['mode'] == 'shadow' and r['live_trading_enabled'] is False
                assert isinstance(r['rest_candidate'], dict)
                assert r['status'] != 'COMPARED' or isinstance(r['stream_candidate'], dict)
            except (ValueError, KeyError, TypeError, AssertionError):
                counts['invalid_lines'] += 1
                continue
            key = (r['signal_id'],r['account_id'])
            if key in rows:
                counts['duplicate_lines'] += 1
                if rows[key] != r:
                    counts['conflicting_duplicates'] += 1
                continue
            rows[key] = r
    return list(rows.values()), counts

def flatten(r):
    a,b = r['rest_candidate'],r.get('stream_candidate') or {}
    compared = r['status']=='COMPARED'
    both = compared and r['rest_approved'] and r['stream_approved']
    out = {k:r.get(k) for k in ('timestamp','signal_id','ticker','account_id','status','rest_approved','stream_approved','stream_reason','book_age_seconds','read_retries','sequence')}
    out.update(rest_reason=('APPROVED' if r['rest_approved'] else 'INSUFFICIENT_ORDERBOOK_LIQUIDITY' if a.get('approved') else a.get('reason')), agreement=(r['rest_approved']==r['stream_approved']) if compared else None, both_approved=both, probability=r.get('signal',{}).get('signal_probability'))
    for k in ('entry_price','quantity','cost','expected_profit','net_edge','fee'):
        out['rest_'+k]=number(a.get(k)); out['stream_'+k]=number(b.get(k))
        out['delta_'+k]=difference(b.get(k),a.get(k)) if both else None
    out['quantity_agreement']=out['delta_quantity']==0 if both and out['delta_quantity'] is not None else None
    out['evaluation_gap_ms']=None
    try:
        out['evaluation_gap_ms']=(datetime.fromisoformat(b['evaluated_at'])-datetime.fromisoformat(a['evaluated_at'])).total_seconds()*1000
    except (KeyError,ValueError,TypeError): pass
    return out

def metrics(rows):
    compared=[r for r in rows if r['status']=='COMPARED']; both=[r for r in compared if r['both_approved']]; q=[r for r in both if r['quantity_agreement'] is not None]
    ages=[r['book_age_seconds']*1000 for r in compared if number(r['book_age_seconds']) is not None]
    def rate(n,d): return n/d if d else None
    def mean(k):
        v=[r[k] for r in both if r[k] is not None]; return statistics.mean(v) if v else None
    return dict(evaluations=len(rows),compared=len(compared),blocked=len(rows)-len(compared),comparison_coverage=rate(len(compared),len(rows)),approval_agreement=rate(sum(r['agreement'] for r in compared),len(compared)),both_approved=len(both),quantity_agreement=rate(sum(r['quantity_agreement'] for r in q),len(q)),quantity_comparisons=len(q),rest_only=sum(r['rest_approved'] and not r['stream_approved'] for r in compared),stream_only=sum(r['stream_approved'] and not r['rest_approved'] for r in compared),mean_cost_delta=mean('delta_cost'),mean_entry_price_delta=mean('delta_entry_price'),mean_expected_profit_delta=mean('delta_expected_profit'),mean_net_edge_delta=mean('delta_net_edge'),mean_book_age_ms=statistics.mean(ages) if ages else None,max_book_age_ms=max(ages) if ages else None,approved_invalid_age=sum(r['stream_approved'] and (number(r['book_age_seconds']) is None or not 0<=r['book_age_seconds']<=2) for r in rows),stream_reasons=dict(Counter(r['stream_reason'] for r in rows)))

def atomic(path, writer):
    fd,name=tempfile.mkstemp(dir=path.parent,prefix=path.name,suffix='.tmp')
    try:
        with os.fdopen(fd,'w',encoding='utf-8',newline='') as f: writer(f)
        os.replace(name,path)
    finally:
        if os.path.exists(name): os.unlink(name)

def write_csv(path,rows,fields):
    def writer(f):
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
    atomic(path,writer)

def run(source,output):
    raw,counts=load(source); rows=[flatten(r) for r in raw]; groups=defaultdict(list)
    for r in rows: groups[r['signal_id']].append(r)
    signals=[dict(signal_id=k,complete={r['account_id'] for r in v}==ACCOUNTS,**metrics(v)) for k,v in groups.items()]
    strategies=[dict(account_id=k,**metrics([r for r in rows if r['account_id']==k])) for k in sorted(ACCOUNTS)]
    m=metrics(rows); complete=sum(s['complete'] for s in signals)
    summary=dict(timestamp=datetime.now(timezone.utc).isoformat(),source_exists=source.exists(),unique_signals=len(groups),complete_signals=complete,incomplete_signals=len(groups)-complete,target_signals=30,target_evaluations=90,**m,**{k:counts[k] for k in ('raw_lines','invalid_lines','duplicate_lines','conflicting_duplicates')},live_trading_enabled=False,execution_promotion_approved=False)
    summary['initial_observation_gate_met']=bool(complete>=30 and len(rows)>=90 and (m['approval_agreement'] or 0)>=.95 and (m['quantity_agreement'] or 0)>=.95 and m['blocked']==0 and m['approved_invalid_age']==0 and not counts['invalid_lines'] and not counts['conflicting_duplicates'])
    output.mkdir(parents=True,exist_ok=True)
    fields=list(flatten(dict(rest_candidate={},status='BLOCKED',rest_approved=False,stream_approved=False)).keys())
    write_csv(output/'shadow_decisions.csv',rows,fields)
    write_csv(output/'shadow_disagreements.csv',[r for r in rows if r['status']=='BLOCKED' or r['agreement'] is False or r['quantity_agreement'] is False or abs(r['delta_cost'] or 0)>1e-7],fields)
    write_csv(output/'shadow_strategy_metrics.csv',strategies,list(strategies[0]))
    write_csv(output/'shadow_signal_metrics.csv',signals,['signal_id','complete',*m.keys()])
    atomic(output/'shadow_summary.json',lambda f:json.dump(summary,f,indent=2,allow_nan=False))
    return summary

def test():
    with tempfile.TemporaryDirectory() as d:
        p=Path(d); source=p/'input.jsonl'; out=p/'out'
        assert run(source,out)['unique_signals']==0
        r=dict(signal_id='s',account_id='B1',status='COMPARED',rest_approved=True,stream_approved=True,mode='shadow',live_trading_enabled=False,rest_candidate={'quantity':1,'cost':.59},stream_candidate={'quantity':1,'cost':.58},book_age_seconds=.1)
        source.write_text(json.dumps(r)+'\n'+json.dumps(r)+'\n{bad\n')
        s=run(source,out); assert s['unique_signals']==1 and s['duplicate_lines']==1 and s['invalid_lines']==1 and s['quantity_agreement']==1 and s['incomplete_signals']==1
        assert abs(s['mean_cost_delta']+.01)<1e-8
        r.update(status='BLOCKED',stream_approved=False,account_id='B2'); source.write_text(source.read_text()+json.dumps(r)+'\n')
        s=run(source,out); assert s['blocked']==1 and s['approval_agreement']==1 and s['comparison_coverage']==.5 and not s['initial_observation_gate_met']
    print('PASS: empty input, duplicates, malformed lines, incomplete signals, cost delta, blocked coverage, readiness gate')

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--test',action='store_true'); p.add_argument('--input',type=Path,default=ROOT/'data/live/shadow/decisions.jsonl'); p.add_argument('--output',type=Path,default=ROOT/'data/shadow_evaluation'); a=p.parse_args()
    if a.test: test()
    else: print(json.dumps(run(a.input,a.output),indent=2))
