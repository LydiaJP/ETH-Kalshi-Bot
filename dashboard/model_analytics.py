"""Read-only research report loader for the Model Intelligence dashboard."""
import argparse
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / 'data' / 'forward_evaluation'
STRATEGIES = dict(zip([f'S{i:02}' for i in range(1,13)], ['Raw Market','Calibrated Market','ETH Only','Kalshi Only','Combined','Market Correction','Model Consensus','Strike Hybrid','Correction 25%','Correction 50%','Correction 75%','Timing Hybrid']))
SIZING = {'B1':'Adaptive','B2':'Fixed Budget','B3':'Single Contract'}
SCENARIOS = {'baseline':.01,'mild':.02,'moderate':.03,'heavy':.05,'severe':.06}
SCHEMAS = {
 'contract_status':'ticker observations status error',
 'evaluated_predictions':'ticker decision_time target outcome contract_weight minutes_to_close probability_raw_market probability_calibrated_market probability_eth_only probability_kalshi_only probability_combined probability_market_correction',
 'model_metrics':'model weighting observations contracts accuracy brier log_loss roc_auc ece brier_skill brier_delta delta_ci_low delta_ci_high',
 'model_calibration':'model bin observations contracts mean_probability observed_frequency weight_fraction',
 'model_breakdowns':'model dimension group observations contracts accuracy brier log_loss roc_auc ece brier_skill',
 'edge_strategy_metrics':'strategy sizing signals trades rejected wins win_rate ending_balance net_profit return_pct max_drawdown profit_factor fees expected_profit realized_edge quantity_weighted_break_even',
 'edge_signal_attempts':'research_strategy sizing_id ticker signal_time side signal_probability signal_edge reason approved',
 'edge_simulated_trades':'research_strategy sizing_id ticker signal_time execution_time quantity entry_price fee cost profit outcome won order_placed live_trading_enabled',
 'stress_robustness':'strategy sizing baseline_profit severe_profit worst_profit profit_change profitable_scenarios losing_scenarios inactive_scenarios baseline_trades severe_trades worst_drawdown',
}
for key in ('strategy_metrics','signal_attempts','simulated_trades'):
    SCHEMAS['stress_'+key] = SCHEMAS['edge_'+key]+' scenario assumed_slippage'
SCHEMAS = {k:v.split() for k,v in SCHEMAS.items()}

def load_report(name, root=ROOT):
    if name not in SCHEMAS: raise ValueError(f'Unknown report: {name}')
    path = Path(root)/f'{name}.csv'
    d = pd.read_csv(path)
    missing = set(SCHEMAS[name])-set(d.columns)
    if missing: raise ValueError(f'{name}: missing {sorted(missing)}')
    if name.endswith('metrics') or name=='stress_robustness':
        if 'strategy' in d:
            d['strategy_name']=d.strategy.map(STRATEGIES)
            d['sizing_name']=d.sizing.map(SIZING)
    elif 'research_strategy' in d:
        d['strategy_name']=d.research_strategy.map(STRATEGIES)
        d['sizing_name']=d.sizing_id.map(SIZING)
    return d

def load_research(root=ROOT):
    reports={}; errors={}
    for name in SCHEMAS:
        try: reports[name]=load_report(name,root)
        except (OSError,ValueError,pd.errors.ParserError) as e:
            reports[name]=pd.DataFrame(columns=SCHEMAS[name]); errors[name]=str(e)
    return reports,errors

def load_model_metrics(weighting='contract',root=ROOT):
    d=load_report('model_metrics',root)
    return d[d.weighting==weighting].sort_values('brier').reset_index(drop=True)

def load_calibration(root=ROOT): return load_report('model_calibration',root)
def load_breakdowns(root=ROOT): return load_report('model_breakdowns',root)
def load_strategy_metrics(root=ROOT): return load_report('edge_strategy_metrics',root)
def load_stress_metrics(root=ROOT): return load_report('stress_strategy_metrics',root)
def load_robustness(root=ROOT): return load_report('stress_robustness',root)

def rejection_summary(d):
    if d.empty: return pd.DataFrame(columns=['reason','attempts'])
    return d.loc[d.approved.astype(str).str.lower()=='false','reason'].value_counts().rename_axis('reason').reset_index(name='attempts')

def validate_reports(r):
    issues=[]
    p=r['evaluated_predictions']; c=r['contract_status']; m=r['model_metrics']
    n=len(p); contracts=p.ticker.nunique()
    if not n or p.duplicated(['ticker','decision_time']).any(): issues.append('Missing or duplicate evaluated predictions')
    if c.ticker.duplicated().any() or set(c.loc[c.status=='EVALUATED','ticker'])!=set(p.ticker): issues.append('Settlement coverage mismatch')
    if len(m)!=12 or m.duplicated(['model','weighting']).any() or not (m.observations.eq(n)&m.contracts.eq(contracts)).all(): issues.append('Model metric coverage mismatch')
    for prefix,count in [('edge',36),('stress',180)]:
        a=r[prefix+'_strategy_metrics']; t=r[prefix+'_simulated_trades']; s=r[prefix+'_signal_attempts']
        keys=['strategy','sizing']+(['scenario'] if prefix=='stress' else [])
        if len(a)!=count or a.duplicated(keys).any(): issues.append(prefix+' portfolio count/key mismatch')
        if a.signals.sum()!=len(s) or a.trades.sum()!=len(t) or not (a.signals==a.trades+a.rejected).all(): issues.append(prefix+' aggregate count mismatch')
        if abs(a.net_profit.sum()-t.profit.sum())>1e-5: issues.append(prefix+' aggregate profit mismatch')
        if s.approved.astype(str).str.lower().eq('true').sum()!=len(t): issues.append(prefix+' approval count mismatch')
        for flag in ['order_placed','live_trading_enabled']:
            if not t[flag].astype(str).str.lower().eq('false').all(): issues.append(prefix+' unsafe or unknown '+flag)
    return issues

def research_overview(r):
    p=r['evaluated_predictions']; c=r['contract_status']; e=r['edge_strategy_metrics']; s=r['stress_strategy_metrics']
    def rate(a,b): return a/b if b else None
    def counts(d):
        return dict(portfolios=len(d),profitable=int((d.net_profit>1e-8).sum()),losing=int((d.net_profit< -1e-8).sum()),inactive=int((d.trades==0).sum()),active_flat=int(((d.trades>0)&(d.net_profit.abs()<=1e-8)).sum()),execution_rate=rate(d.trades.sum(),d.signals.sum()))
    return dict(observations=len(p),contracts=p.ticker.nunique(),known_contracts=len(c),coverage=rate(p.ticker.nunique(),len(c)),edge=counts(e),stress=counts(s),research_only=True)

def self_test():
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        r,errors=load_research(tmp); assert len(errors)==12
        pd.DataFrame({'ticker':['A'],'observations':[1],'status':['EVALUATED'],'error':[None]}).to_csv(Path(tmp)/'contract_status.csv',index=False)
        assert len(load_report('contract_status',tmp))==1
        pd.DataFrame({'ticker':['A']}).to_csv(Path(tmp)/'contract_status.csv',index=False)
        try: load_report('contract_status',tmp)
        except ValueError: pass
        else: raise AssertionError('Missing schema not detected')
        d=pd.DataFrame({'approved':[True,False,False],'reason':['OK','EDGE','EDGE']})
        assert rejection_summary(d).attempts.tolist()==[2]
        assert research_overview(r)['coverage'] is None
    print('OFFLINE LOADER TESTS PASSED; no production files touched')

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--test',action='store_true'); args=parser.parse_args()
    if args.test: self_test(); return
    r,errors=load_research()
    for name,d in r.items(): print(f'{name}: {len(d)} rows')
    if errors: raise SystemExit(f'Report loading errors: {errors}')
    issues=validate_reports(r)
    if issues: raise SystemExit(f'Reconciliation issues: {issues}')
    print(json.dumps(research_overview(r),indent=2,default=lambda x:x.item()))
    print('PASS: research report schema and aggregate reconciliation checks')

if __name__=='__main__': main()
