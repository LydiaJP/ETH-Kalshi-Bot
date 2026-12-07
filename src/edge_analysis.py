"""Offline quote replay. Run from project root: python -m src.edge_analysis."""
import argparse
import json
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path('data/forward_evaluation')
COLS = ['raw_market','calibrated_market','eth_only','kalshi_only','combined','market_correction']

def probabilities(r):
    a,b,c,d,e,f = [float(r['probability_'+k]) for k in COLS]
    return dict(zip(['S01','S02','S03','S04','S05','S06','S07','S08','S09','S10','S11','S12'],
        [a,b,c,d,e,f,(c+d+e+f)/4,c if abs(r['distance_from_strike'])<=2 else a,
         a+.25*(f-a),a+.5*(f-a),a+.75*(f-a),c if r['minutes_to_close']>=10 else a]))

def prepare(d):
    d=d.copy()
    for k in ['decision_time','timestamp','contract_start','contract_end','kalshi_received_at']:
        d[k]=pd.to_datetime(d[k],utc=True,format='mixed',errors='raise')
    if d.duplicated(['ticker','decision_time']).any(): raise ValueError('Duplicate observations')
    if not d.target.isin([0,1]).all() or (d.groupby('ticker').target.nunique()>1).any(): raise ValueError('Invalid outcomes')
    if not ((d.outcome=='YES').astype(int)==d.target).all() or not d.outcome.isin(['YES','NO']).all(): raise ValueError('Outcome mismatch')
    if not np.isfinite(d[['probability_'+k for k in COLS]].to_numpy()).all() or not d[['probability_'+k for k in COLS]].apply(lambda x:x.between(0,1)).all().all(): raise ValueError('Invalid probabilities')
    return d.sort_values(['decision_time','ticker'])

def replay(d,risk,strategy,sizing):
    balance=risk.starting_balance; peak=balance; dd=0.; daily={}; trades=[]; attempts=[]
    # One first qualifying signal per ticker, even if rejected at execution.
    for ticker,g in d.groupby('ticker',sort=False):
        rows=g.to_dict('records'); lookup={r['decision_time']:r for r in rows}
        for r in rows:
            p=dict(r); p['probability_market_correction']=probabilities(r)[strategy]
            signal=risk.create_signal(p,r['timestamp'])
            if not signal['approved']: continue
            t=pd.Timestamp(signal['execution_time']); nxt=lookup.get(t)
            reason='MISSING_NEXT_MINUTE'; result=None
            if nxt is not None:
                now=nxt['timestamp']; day=now.date().isoformat()
                valid=(nxt['ready'] is True and nxt['prediction_parity_passed'] is True and nxt['mode']=='paper' and nxt['live_trading_enabled'] is False and all(risk.valid_price(nxt[k]) for k in ['yes_ask','no_ask']) and nxt['yes_ask']+nxt['no_ask']>=1-risk.EPSILON)
                quote=dict(ticker=ticker,timestamp=t.isoformat(),received_at=nxt['kalshi_received_at'].isoformat(),yes_ask=nxt['yes_ask'],no_ask=nxt['no_ask'],valid_quote=bool(valid))
                account=dict(balance=balance,daily_pnl=daily.get(day,0.),open_positions=0,pnl_date=day)
                result=risk.evaluate_execution(signal,quote,account,sizing,now)
                reason=result['reason']
                if result['approved']:
                    won=signal['side']==r['outcome']; profit=result['quantity']*int(won)-result['cost']; balance+=profit
                    daily[day]=daily.get(day,0.)+profit; peak=max(peak,balance); dd=max(dd,peak-balance)
                    trades.append(dict(research_strategy=strategy,sizing_id=sizing,**result,outcome=r['outcome'],won=won,profit=profit,balance_after=balance,minutes_to_close=r['minutes_to_close'],strike_distance=abs(r['distance_from_strike']),refreshed_probability=probabilities(nxt)[strategy] if signal['side']=='YES' else 1-probabilities(nxt)[strategy]))
            attempts.append(dict(research_strategy=strategy,sizing_id=sizing,ticker=ticker,signal_time=signal['signal_time'],side=signal['side'],signal_probability=signal['signal_probability'],signal_edge=signal['signal_edge'],reason=reason,approved=bool(result and result['approved'])))
            break
    profits=[x['profit'] for x in trades]; gross=sum(max(x,0) for x in profits); loss=-sum(min(x,0) for x in profits)
    qty=sum(x['quantity'] for x in trades); cost=sum(x['cost'] for x in trades)
    summary=dict(strategy=strategy,sizing=sizing,signals=len(attempts),trades=len(trades),rejected=len(attempts)-len(trades),wins=sum(x['won'] for x in trades),win_rate=sum(x['won'] for x in trades)/len(trades) if trades else None,ending_balance=balance,net_profit=balance-risk.starting_balance,return_pct=100*(balance/risk.starting_balance-1),max_drawdown=dd,profit_factor=gross/loss if loss else None,fees=sum(x['fee'] for x in trades),expected_profit=sum(x['expected_profit'] for x in trades),realized_edge=sum(profits)/qty if qty else None,quantity_weighted_break_even=cost/qty if qty else None)
    return summary,trades,attempts

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--test',action='store_true'); args=parser.parse_args()
    if args.test:
        r={'probability_'+k:v for k,v in zip(COLS,[.5,.6,.7,.8,.9,1.])}; r.update(distance_from_strike=1,minutes_to_close=12)
        p=probabilities(r); assert len(p)==12 and p['S06']==1 and p['S09']==.625 and p['S08']==.7 and p['S12']==.7
        print('Probability strategy tests passed; no production files touched.'); return
    from src.risk_engine import RiskEngine
    risk=RiskEngine(); d=prepare(pd.read_csv(ROOT/'evaluated_predictions.csv'))
    # Immediate settlement at contract end is an approximation; reject overlapping contracts.
    windows=d.groupby('ticker').agg(start=('contract_start','min'),end=('contract_end','max')).sort_values('start')
    if (windows.start.iloc[1:].to_numpy()<windows.end.iloc[:-1].to_numpy()).any(): raise ValueError('Overlapping contracts unsupported')
    summaries=[]; trades=[]; attempts=[]
    for i in range(1,13):
        for sizing in risk.STRATEGIES:
            s,t,a=replay(d,risk,f'S{i:02}',sizing); summaries.append(s); trades.extend(t); attempts.extend(a)
    out=pd.DataFrame(summaries).sort_values('net_profit',ascending=False)
    out.to_csv(ROOT/'edge_strategy_metrics.csv',index=False)
    pd.DataFrame(trades).to_csv(ROOT/'edge_simulated_trades.csv',index=False)
    pd.DataFrame(attempts).to_csv(ROOT/'edge_signal_attempts.csv',index=False)
    (ROOT/'edge_summary.json').write_text(json.dumps(dict(observations=len(d),contracts=d.ticker.nunique(),portfolios=len(out),assumptions=['recorded quotes only; no orderbook depth','settlement at contract end','exploratory reused sample','signal evaluated at recorded generation time'],live_trading_enabled=False),indent=2))
    print(out.to_string(index=False)); print('Research only; no orders placed.')
if __name__=='__main__': main()
