"""Offline execution sensitivity research; run from project root."""
import argparse
import json
import math
from pathlib import Path
import pandas as pd

ROOT = Path('data/forward_evaluation')
SCENARIOS = {'baseline': .01, 'mild': .02, 'moderate': .03, 'heavy': .05, 'severe': .06}

def simulate(data, risk, replay):
    summaries, trades, attempts = [], [], []
    original = risk.SLIPPAGE
    try:
        for scenario, slip in SCENARIOS.items():
            risk.SLIPPAGE = slip
            for i in range(1, 13):
                for sizing in risk.STRATEGIES:
                    s, t, a = replay(data, risk, f'S{i:02}', sizing)
                    tag = dict(scenario=scenario, assumed_slippage=slip)
                    summaries.append({**s, **tag})
                    trades.extend({**x, **tag} for x in t)
                    attempts.extend({**x, **tag} for x in a)
    finally:
        risk.SLIPPAGE = original
    return pd.DataFrame(summaries), pd.DataFrame(trades), pd.DataFrame(attempts)

def robustness(metrics):
    rows = []
    for (strategy, sizing), g in metrics.groupby(['strategy', 'sizing']):
        b = g.loc[g.scenario == 'baseline'].iloc[0]
        h = g.loc[g.scenario == 'severe'].iloc[0]
        rows.append(dict(strategy=strategy, sizing=sizing, baseline_profit=b.net_profit,
                         severe_profit=h.net_profit, worst_profit=g.net_profit.min(),
                         profit_change=h.net_profit-b.net_profit,
                         profitable_scenarios=int((g.net_profit>1e-8).sum()),
                         losing_scenarios=int((g.net_profit< -1e-8).sum()),
                         inactive_scenarios=int((g.trades==0).sum()),
                         baseline_trades=int(b.trades), severe_trades=int(h.trades),
                         worst_drawdown=g.max_drawdown.max()))
    return pd.DataFrame(rows).sort_values(['worst_profit','baseline_profit'],ascending=False)

def validate_baseline(metrics, path):
    if not path.exists():
        return 'NOT_CHECKED: prior metrics missing'
    old = pd.read_csv(path)
    new = metrics[metrics.scenario=='baseline']
    j = old.merge(new,on=['strategy','sizing'],suffixes=('_old','_new'),validate='one_to_one')
    if len(j)!=36 or len(old)!=36 or len(new)!=36:
        raise ValueError('Baseline portfolio count mismatch')
    for k in ['signals','trades','wins','rejected','net_profit','ending_balance','fees','max_drawdown','expected_profit']:
        if not all(math.isclose(a,b,rel_tol=1e-8,abs_tol=1e-8) for a,b in zip(j[k+'_old'],j[k+'_new'])):
            raise ValueError(f'Baseline mismatch: {k}. Rerun edge_analysis on the same input and config.')
    return 'PASS: 36 portfolios match prior metrics'

def self_test():
    class FakeRisk:
        SLIPPAGE=.01
        STRATEGIES={'B1':{},'B2':{},'B3':{}}
    risk=FakeRisk()
    def fake_replay(data,risk,strategy,sizing):
        p=.04-risk.SLIPPAGE
        return dict(strategy=strategy,sizing=sizing,net_profit=p,trades=1,max_drawdown=max(0,-p)),[],[]
    m,t,a=simulate(None,risk,fake_replay)
    assert len(m)==180 and len(robustness(m))==36
    assert m.groupby(['strategy','sizing']).scenario.nunique().eq(5).all()
    assert risk.SLIPPAGE==.01
    assert robustness(m).profitable_scenarios.eq(3).all()
    def fail(*args): raise RuntimeError('test')
    try: simulate(None,risk,fail)
    except RuntimeError: pass
    else: raise AssertionError('Expected failure')
    assert risk.SLIPPAGE==.01
    print('OFFLINE WRAPPER TESTS PASSED; no production files touched')

def main():
    p=argparse.ArgumentParser(); p.add_argument('--test',action='store_true'); args=p.parse_args()
    if args.test: self_test(); return
    from src.edge_analysis import prepare,replay
    from src.risk_engine import RiskEngine
    risk=RiskEngine()
    if not math.isclose(risk.SLIPPAGE,.01): raise ValueError('Expected original 1 cent baseline')
    d=prepare(pd.read_csv(ROOT/'evaluated_predictions.csv'))
    if d.empty: raise ValueError('No observations')
    windows=d.groupby('ticker').agg(start=('contract_start','min'),end=('contract_end','max')).sort_values('start')
    if (windows.start.iloc[1:].to_numpy()<windows.end.iloc[:-1].to_numpy()).any(): raise ValueError('Overlapping contracts unsupported')
    m,t,a=simulate(d,risk,replay)
    baseline=validate_baseline(m,ROOT/'edge_strategy_metrics.csv')
    r=robustness(m)
    m.to_csv(ROOT/'stress_strategy_metrics.csv',index=False)
    t.to_csv(ROOT/'stress_simulated_trades.csv',index=False)
    a.to_csv(ROOT/'stress_signal_attempts.csv',index=False)
    r.to_csv(ROOT/'stress_robustness.csv',index=False)
    summary=dict(observations=len(d),contracts=d.ticker.nunique(),portfolios=len(m),baseline_validation=baseline,scenarios=SCENARIOS,live_trading_enabled=False,limitations=['recorded quotes without depth','settlement at expiration','reused exploratory sample','slippage applied at execution, not initial signal'])
    (ROOT/'stress_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(baseline)
    print(r.to_string(index=False))
    print(json.dumps(summary,indent=2))
if __name__=='__main__': main()
