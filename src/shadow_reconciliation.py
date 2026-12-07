"""Read-only paper trade reconciliation; never submits orders."""
import argparse, json, sqlite3, tempfile
from pathlib import Path
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
from .shadow_analytics import load, atomic, write_csv, number
ROOT=Path(__file__).resolve().parents[1]
SCALE=100_000_000

def reconcile(rows, db):
    results=[]
    with closing(sqlite3.connect(db.resolve().as_uri()+'?mode=ro',uri=True,timeout=5)) as con:
        con.row_factory=sqlite3.Row
        con.execute('PRAGMA query_only=ON'); con.execute('BEGIN')
        for r in rows:
            key=(r['signal_id'],r['account_id'])
            trades=con.execute('SELECT * FROM trades WHERE signal_id=? AND account_id=?',key).fetchall()
            attempt=con.execute('SELECT approved,reason FROM execution_attempts WHERE signal_id=? AND account_id=?',key).fetchone()
            signal=con.execute('SELECT status FROM signals WHERE signal_id=?',(key[0],)).fetchone()
            a=r['rest_candidate']; b=r.get('stream_candidate') or {}; t=trades[0] if len(trades)==1 else None
            out=dict(signal_id=key[0],account_id=key[1],ticker=r.get('ticker'),rest_approved=r['rest_approved'],stream_approved=r['stream_approved'],comparison_status=r['status'],signal_status=signal['status'] if signal else None,attempt_approved=attempt['approved'] if attempt else None,attempt_reason=attempt['reason'] if attempt else None,trade_id=t['trade_id'] if t else None,trade_status=t['status'] if t else None,outcome=t['outcome'] if t else None,actual_profit=None,shadow_profit=None,profit_delta=None,mismatches='')
            if len(trades)>1: status='DUPLICATE_TRADES'
            elif t:
                checks={'ticker':t['ticker'],'side':t['side'],'quantity':t['quantity'],'probability':t['probability'],'entry_price':t['entry_price'],'fee':t['fee_units']/SCALE,'cost':t['cost_units']/SCALE,'net_edge':t['expected_edge']}
                bad=[]
                for k,v in checks.items():
                    x=a.get(k)
                    if isinstance(v,str): equal=x==v
                    else: equal=number(x) is not None and abs(x-v)<=1e-8
                    if not equal: bad.append(k)
                if not r['rest_approved']: bad.append('rest_approval')
                if not attempt or attempt['approved']!=1: bad.append('attempt')
                out['mismatches']=';'.join(bad); status='TRADE_MISMATCH' if bad else 'MATCHED_TRADE'
                if t['status']=='SETTLED' and t['outcome'] in ('YES','NO') and t['profit_units'] is not None:
                    out['actual_profit']=t['profit_units']/SCALE
                    if not bad and r['status']=='COMPARED':
                        if not r['stream_approved']: out['shadow_profit']=0.0
                        elif number(b.get('quantity')) is not None and number(b.get('cost')) is not None and b.get('side')==t['side']:
                            out['shadow_profit']=(b['quantity'] if b['side']==t['outcome'] else 0)-b['cost']
                        if out['shadow_profit'] is not None: out['profit_delta']=out['shadow_profit']-out['actual_profit']
            elif not signal: status='SIGNAL_MISSING'
            elif not attempt: status='AWAITING_ATTEMPT' if signal['status']=='PENDING' else 'ATTEMPT_MISSING'
            elif attempt['approved']: status='APPROVED_ATTEMPT_WITHOUT_TRADE'
            elif r['rest_approved']: status='REST_CANDIDATE_NOT_COMMITTED'
            else: status='MATCHED_REJECTION'
            out['reconciliation_status']=status; results.append(out)
    return results

FIELDS='signal_id account_id ticker rest_approved stream_approved comparison_status signal_status attempt_approved attempt_reason trade_id trade_status outcome actual_profit shadow_profit profit_delta mismatches reconciliation_status'.split()
def run(source,db,output):
    rows,counts=load(source); results=reconcile(rows,db); paired=[r for r in results if r['profit_delta'] is not None]
    summary=dict(timestamp=datetime.now(timezone.utc).isoformat(),evaluations=len(results),unique_signals=len({r['signal_id'] for r in results}),statuses=dict(Counter(r['reconciliation_status'] for r in results)),paired_settled=len(paired),paired_actual_profit=sum(r['actual_profit'] for r in paired) if paired else None,paired_shadow_profit=sum(r['shadow_profit'] for r in paired) if paired else None,paired_profit_delta=sum(r['profit_delta'] for r in paired) if paired else None,invalid_lines=counts['invalid_lines'],conflicting_duplicates=counts['conflicting_duplicates'],live_trading_enabled=False,execution_promotion_approved=False)
    output.mkdir(parents=True,exist_ok=True); write_csv(output/'shadow_reconciliation.csv',results,FIELDS); atomic(output/'shadow_reconciliation_summary.json',lambda f:json.dump(summary,f,indent=2,allow_nan=False)); return summary

def test():
    with tempfile.TemporaryDirectory() as d:
        db=Path(d)/'test.db'
        with closing(sqlite3.connect(db)) as c, c:
            c.executescript("CREATE TABLE signals(signal_id,status); CREATE TABLE execution_attempts(signal_id,account_id,approved,reason); CREATE TABLE trades(trade_id,signal_id,account_id,ticker,side,quantity,probability,entry_price,fee_units,cost_units,expected_edge,status,outcome,profit_units); INSERT INTO signals VALUES('s','PROCESSED'); INSERT INTO execution_attempts VALUES('s','B1',1,'OK'); INSERT INTO trades VALUES(1,'s','B1','T','NO',1,.7,.57,2000000,59000000,.11,'SETTLED','NO',41000000);")
        a=dict(ticker='T',side='NO',quantity=1,probability=.7,entry_price=.57,fee=.02,cost=.59,net_edge=.11)
        r=dict(signal_id='s',account_id='B1',ticker='T',rest_approved=True,stream_approved=True,status='COMPARED',rest_candidate=a,stream_candidate=dict(a,cost=.58))
        before=db.read_bytes(); x=reconcile([r],db)[0]; assert x['reconciliation_status']=='MATCHED_TRADE' and abs(x['profit_delta']-.01)<1e-8
        assert reconcile([dict(r,rest_candidate=dict(a,quantity=2))],db)[0]['reconciliation_status']=='TRADE_MISMATCH'
        assert reconcile([dict(r,signal_id='missing')],db)[0]['reconciliation_status']=='SIGNAL_MISSING'
        assert reconcile([dict(r,account_id='B2')],db)[0]['reconciliation_status']=='ATTEMPT_MISSING'
        assert reconcile([dict(r,status='BLOCKED',stream_approved=False)],db)[0]['shadow_profit'] is None
        assert db.read_bytes()==before
    print('PASS: matched settlement, mismatch, missing signal, missing attempt, blocked comparison, database unchanged')

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--test',action='store_true'); p.add_argument('--database',type=Path,default=ROOT/'data/trades.db'); p.add_argument('--source',type=Path,default=ROOT/'data/live/shadow/decisions.jsonl'); p.add_argument('--output',type=Path,default=ROOT/'data/shadow_evaluation'); args=p.parse_args()
    if args.test: test()
    else: print(json.dumps(run(args.source,args.database,args.output),indent=2))
