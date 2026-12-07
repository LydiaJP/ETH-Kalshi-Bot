"""Read-only trading research; writes only model evaluation reports."""
import argparse
import json
import sqlite3
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
MODELS = {'Raw Market':'raw_market','Calibrated Market':'calibrated_market','ETH Only':'eth_only','Kalshi Only':'kalshi_only','Combined':'combined','Market Correction':'market_correction'}
COLS = ['probability_'+v for v in MODELS.values()]

def prepare(d):
    d=d.copy()
    required=['ticker','decision_time','timestamp','contract_start','contract_end','target','outcome','minutes_to_close','distance_from_strike']+COLS
    if d[required].isna().any().any(): raise ValueError('Missing required values')
    for c in ['decision_time','timestamp','contract_start','contract_end']:
        d[c]=pd.to_datetime(d[c],utc=True,format='mixed')
    if d.duplicated(['ticker','decision_time']).any(): raise ValueError('Duplicate observations')
    if not d.target.isin([0,1]).all() or not d.outcome.isin(['YES','NO']).all() or not (d.target==d.outcome.eq('YES').astype(int)).all(): raise ValueError('Invalid outcomes')
    if d.groupby('ticker').target.nunique().gt(1).any(): raise ValueError('Conflicting outcomes')
    if not ((d.contract_start<=d.decision_time)&(d.decision_time<=d.timestamp)&(d.timestamp<d.contract_end)).all(): raise ValueError('Invalid prediction timing')
    if not np.isfinite(d[COLS].to_numpy()).all() or not ((d[COLS]>=0)&(d[COLS]<=1)).all().all(): raise ValueError('Invalid probabilities')
    d['minutes_to_close']=(d.contract_end-d.timestamp).dt.total_seconds()/60
    d['timing']=pd.cut(d.minutes_to_close,[0,5,10,15],labels=['Late','Middle','Early'],include_lowest=True)
    d['strike_distance']=pd.cut(d.distance_from_strike.abs(),[-np.inf,2,5,10,np.inf],labels=['0–2','2–5','5–10','10+'])
    d['disagreement']=pd.cut((d[COLS[-1]]-d[COLS[0]]).abs(),[-np.inf,.05,.10,.20,np.inf],labels=['0–5pp','5–10pp','10–20pp','20pp+'])
    return d

def weights(d): return 1/d.groupby('ticker').ticker.transform('size').to_numpy()

def metrics(d,c,weighted=True):
    y=d.target.to_numpy(); p=d[c].to_numpy(); w=weights(d) if weighted else np.ones(len(d)); q=np.clip(p,1e-6,1-1e-6)
    avg=lambda x: float(np.average(x,weights=w))
    b=avg((p-y)**2); base=avg((d[COLS[0]].to_numpy()-y)**2)
    bins=np.minimum((p*10).astype(int),9); ece=0; cal=[]
    for i in range(10):
        m=bins==i
        if m.any():
            pred=float(np.average(p[m],weights=w[m])); actual=float(np.average(y[m],weights=w[m])); mass=w[m].sum()/w.sum(); ece+=mass*abs(pred-actual)
            cal.append(dict(bin=i,observations=int(m.sum()),contracts=d.loc[m,'ticker'].nunique(),mean_probability=pred,observed_frequency=actual,weight_fraction=mass))
    return dict(observations=len(d),contracts=d.ticker.nunique(),accuracy=avg((p>=.5)==y),brier=b,log_loss=avg(-y*np.log(q)-(1-y)*np.log1p(-q)),roc_auc=float(roc_auc_score(y,p,sample_weight=w)) if len(np.unique(y))==2 else None,ece=ece,brier_skill=1-b/base if base>0 else None),cal

def bootstrap(d,c,n=2000):
    delta=((d[c]-d.target)**2-(d[COLS[0]]-d.target)**2).groupby(d.ticker).mean().to_numpy()
    rng=np.random.default_rng(42); samples=rng.choice(delta,(n,len(delta)),replace=True).mean(axis=1)
    return dict(brier_delta=float(delta.mean()),delta_ci_low=float(np.quantile(samples,.025)),delta_ci_high=float(np.quantile(samples,.975)))

def evaluate(d):
    overall=[]; calibration=[]; breakdown=[]
    for name,c in zip(MODELS,COLS):
        for weighted in [True,False]:
            m,cal=metrics(d,c,weighted); overall.append(dict(model=name,weighting='contract' if weighted else 'observation',**m,**(bootstrap(d,c) if weighted else {})))
            if weighted: calibration.extend(dict(model=name,**r) for r in cal)
        x=d.copy(); x['confidence']=pd.cut(np.maximum(x[c],1-x[c]),[.5,.6,.7,.8,.9,1],include_lowest=True); x['direction']=np.where(x[c]>=.5,'YES','NO')
        for field in ['timing','strike_distance','disagreement','confidence','direction','traded']:
            if field not in x: continue
            for label,g in x.groupby(field,observed=True):
                m,_=metrics(g,c); breakdown.append(dict(model=name,dimension=field,group=str(label),**m))
    delta=(d[COLS[-1]]-d.target)**2-(d[COLS[0]]-d.target)**2
    correction=pd.DataFrame({'ticker':d.ticker,'improved':delta< -1e-12,'worsened':delta>1e-12,'unchanged':delta.abs()<=1e-12}).groupby('ticker').mean().mean().to_dict()
    return pd.DataFrame(overall),pd.DataFrame(calibration),pd.DataFrame(breakdown),correction

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--test',action='store_true'); args=parser.parse_args()
    if args.test:
        d=pd.DataFrame({'ticker':['a','a','b'],'target':[1,1,0]})
        for c in COLS: d[c]=[.8,.8,.2]
        d[COLS[0]]=[.5,.5,.5]
        m,_=metrics(d,COLS[-1]); assert np.isclose(m['brier'],.04) and m['accuracy']==1 and np.isclose(m['brier_skill'],.84)
        assert np.isclose(weights(d).sum(),2); assert bootstrap(d,COLS[-1])['delta_ci_high']<0
        assert metrics(d.iloc[:2],COLS[-1])[0]['roc_auc'] is None
        assert len(evaluate(d)[0])==12
        print('OFFLINE TESTS PASSED; production files untouched'); return
    folder=ROOT/'data'/'forward_evaluation'; d=prepare(pd.read_csv(folder/'evaluated_predictions.csv'))
    if d.empty: raise ValueError('No evaluated predictions')
    import yaml
    cfg=yaml.safe_load((ROOT/'config.yaml').read_text()); db=ROOT/cfg['database']['path']
    if db.exists():
        with sqlite3.connect(db.resolve().as_uri()+'?mode=ro',uri=True) as con:
            traded=pd.read_sql_query('SELECT DISTINCT ticker FROM trades',con)
        d['traded']=np.where(d.ticker.isin(traded.ticker),'Traded','Not traded')
    else: print('Trading database unavailable; skipping traded breakdown')
    overall,cal,groups,correction=evaluate(d)
    overall.to_csv(folder/'model_metrics.csv',index=False); cal.to_csv(folder/'model_calibration.csv',index=False); groups.to_csv(folder/'model_breakdowns.csv',index=False)
    summary={'observations':len(d),'contracts':d.ticker.nunique(),'correction_contract_weighted':correction,'bootstrap':'paired contract resampling; assumes independent contracts; exploratory','live_trading_enabled':False}
    (folder/'model_evaluation_summary.json').write_text(json.dumps(summary,indent=2))
    print(overall[overall.weighting=='contract'].sort_values('brier').to_string(index=False)); print(json.dumps(summary,indent=2))

if __name__=='__main__': main()
