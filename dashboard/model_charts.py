"""Read-only Plotly charts for Model Intelligence. No trading actions."""
import argparse
import pandas as pd
import plotly.graph_objects as go
from .model_analytics import STRATEGIES, SIZING, load_research, validate_reports, rejection_summary

PALETTE=['#2DD4BF','#38BDF8','#A78BFA','#FBBF24','#FB923C','#F87171']
METRICS={'accuracy':'Accuracy','brier':'Brier score','log_loss':'Log loss','roc_auc':'ROC AUC','ece':'Calibration error','brier_skill':'Brier skill'}

def theme(fig,title,y='',height=380):
    fig.update_layout(title=title,height=height,paper_bgcolor='#0B1120',plot_bgcolor='#131D2D',font=dict(color='#E2E8F0'),margin=dict(l=55,r=25,t=65,b=65),legend=dict(orientation='h',y=-.25),colorway=PALETTE,yaxis_title=y)
    fig.update_xaxes(gridcolor='#263449',automargin=True); fig.update_yaxes(gridcolor='#263449',automargin=True)
    return fig

def empty(title):
    f=go.Figure(); f.add_annotation(text='No matching research data',xref='paper',yref='paper',x=.5,y=.5,showarrow=False); return theme(f,title)

def model_comparison(d,metric='brier',weighting='contract'):
    if metric not in METRICS: raise ValueError('Unknown metric')
    d=d[d.weighting.eq(weighting)].dropna(subset=[metric]).sort_values(metric,ascending=metric in ['brier','log_loss','ece'])
    if d.empty:return empty('Model comparison')
    f=go.Figure(go.Bar(x=d.model,y=d[metric],marker_color=PALETTE[0],customdata=d[['observations','contracts']],hovertemplate='%{x}: %{y:.4f}<br>Observations: %{customdata[0]}<br>Contracts: %{customdata[1]}<extra></extra>'))
    return theme(f,f'{METRICS[metric]} · {weighting} weighted',METRICS[metric])

def calibration(d,models=None):
    if models is not None:d=d[d.model.isin(models)]
    if d.empty:return empty('Probability calibration')
    f=go.Figure(); f.add_scatter(x=[0,1],y=[0,1],name='Perfect calibration',line=dict(color='#94A3B8',dash='dash'))
    for name,g in d.groupby('model',sort=False):
        g=g.dropna(subset=['mean_probability','observed_frequency']).sort_values('mean_probability'); f.add_scatter(x=g.mean_probability,y=g.observed_frequency,name=name,mode='lines+markers',customdata=g[['observations','contracts']],hovertemplate='Predicted %{x:.1%}<br>Observed %{y:.1%}<br>Observations %{customdata[0]}<br>Contracts %{customdata[1]}<extra>%{fullData.name}</extra>')
    theme(f,'Probability calibration','Observed YES frequency'); f.update_xaxes(title='Predicted YES probability',range=[0,1],tickformat='.0%'); f.update_yaxes(range=[0,1],tickformat='.0%'); return f

def breakdown(d,dimension='timing',metric='accuracy',models=None):
    if metric not in METRICS:raise ValueError('Unknown metric')
    d=d[d.dimension.eq(dimension)]
    if models is not None:d=d[d.model.isin(models)]
    if d.empty:return empty('Conditional performance')
    f=go.Figure()
    for name,g in d.groupby('model',sort=False):f.add_bar(x=g.group,y=g[metric],name=name,customdata=g[['observations','contracts']],hovertemplate='%{x}: %{y:.4f}<br>Observations %{customdata[0]}<br>Contracts %{customdata[1]}<extra>%{fullData.name}</extra>')
    f.update_layout(barmode='group'); theme(f,f'{dimension.replace("_"," ").title()} · {METRICS[metric]}',METRICS[metric]);
    if dimension=='timing':f.update_xaxes(categoryorder='array',categoryarray=['Early','Middle','Late'])
    return f

def strategy_profit(d,sizing='B2'):
    d=d[d.sizing.eq(sizing)].sort_values('net_profit',ascending=False)
    if d.empty:return empty('Strategy profitability')
    f=go.Figure(go.Bar(x=d.strategy.map(STRATEGIES),y=d.net_profit,marker_color=['#94A3B8' if t==0 else '#2DD4BF' if p>0 else '#F87171' if p<0 else '#FBBF24' for p,t in zip(d.net_profit,d.trades)],customdata=d[['trades','signals']],hovertemplate='%{x}: $%{y:.2f}<br>Trades %{customdata[0]}<br>Signals %{customdata[1]}<extra></extra>'))
    return theme(f,f'Simulated profit · {SIZING.get(sizing,sizing)}','Net profit ($)',440)

def stress_sensitivity(d,sizing='B2',strategies=None):
    d=d[d.sizing.eq(sizing)]
    if strategies is not None:d=d[d.strategy.isin(strategies)]
    if d.empty:return empty('Execution sensitivity')
    f=go.Figure()
    for name,g in d.groupby('strategy',sort=False):
        g=g.sort_values('assumed_slippage'); f.add_scatter(x=g.assumed_slippage*100,y=g.net_profit,name=STRATEGIES.get(name,name),mode='lines+markers',customdata=g[['trades','rejected']],hovertemplate='%{x:.0f}¢: $%{y:.2f}<br>Trades %{customdata[0]}<br>Rejected %{customdata[1]}<extra>%{fullData.name}</extra>')
    theme(f,'Execution cost sensitivity','Net profit ($)',450); f.update_xaxes(title='Assumed total slippage (¢)',tickvals=[1,2,3,5,6]); return f

def robustness(d,sizing='B2'):
    d=d[d.sizing.eq(sizing)].sort_values('worst_profit',ascending=False)
    if d.empty:return empty('Stress robustness')
    f=go.Figure()
    for k,label,color in [('profitable_scenarios','Profitable','#2DD4BF'),('losing_scenarios','Losing','#F87171'),('inactive_scenarios','Inactive','#94A3B8')]:f.add_bar(x=d.strategy.map(STRATEGIES),y=d[k],name=label,marker_color=color)
    flat=5-d[['profitable_scenarios','losing_scenarios','inactive_scenarios']].sum(axis=1)
    if (flat>0).any():f.add_bar(x=d.strategy.map(STRATEGIES),y=flat,name='Active flat',marker_color='#FBBF24')
    f.update_layout(barmode='stack'); return theme(f,'Stress scenario outcomes','Scenario count',440)

def rejections(d):
    d=rejection_summary(d).sort_values('attempts')
    if d.empty:return empty('Execution rejections')
    f=go.Figure(go.Bar(x=d.attempts,y=d.reason.str.replace('_',' '),orientation='h',marker_color='#F87171')); return theme(f,'Execution rejections · portfolio attempts','',max(350,100+35*len(d)))

def brier_intervals(d):
    d=d[d.weighting.eq('contract')].dropna(subset=['brier_delta','delta_ci_low','delta_ci_high']).sort_values('brier_delta')
    if d.empty:return empty('Brier difference uncertainty')
    f=go.Figure(go.Scatter(x=d.brier_delta,y=d.model,mode='markers',marker=dict(color='#A78BFA',size=10),error_x=dict(type='data',symmetric=False,array=(d.delta_ci_high-d.brier_delta).clip(lower=0),arrayminus=(d.brier_delta-d.delta_ci_low).clip(lower=0))))
    f.add_vline(x=0,line_dash='dash',line_color='#94A3B8'); theme(f,'Brier difference vs Raw Market · 95% bootstrap intervals'); f.update_xaxes(title='Difference (negative favors candidate)'); return f

def build_all(r):
    return {'comparison':model_comparison(r['model_metrics']),'calibration':calibration(r['model_calibration']),'breakdown':breakdown(r['model_breakdowns']),'profit':strategy_profit(r['edge_strategy_metrics']),'sensitivity':stress_sensitivity(r['stress_strategy_metrics'],strategies=['S03','S05','S06','S08','S11','S12']),'robustness':robustness(r['stress_robustness']),'rejections':rejections(r['stress_signal_attempts']),'intervals':brier_intervals(r['model_metrics'])}

def self_test():
    from .model_analytics import SCHEMAS
    r={k:pd.DataFrame(columns=v) for k,v in SCHEMAS.items()}
    for f in build_all(r).values():f.to_json()
    samples={'model_metrics':dict(model='Raw Market',weighting='contract',observations=10,contracts=2,accuracy=.8,brier=.1,brier_delta=0,delta_ci_low=0,delta_ci_high=0),'model_calibration':dict(model='Raw Market',mean_probability=.6,observed_frequency=.5,observations=10,contracts=2),'model_breakdowns':dict(model='Raw Market',dimension='timing',group='Early',accuracy=.8,observations=10,contracts=2),'edge_strategy_metrics':dict(strategy='S05',sizing='B2',net_profit=.5,trades=2,signals=4),'stress_strategy_metrics':dict(strategy='S05',sizing='B2',net_profit=.5,trades=2,rejected=2,assumed_slippage=.01),'stress_robustness':dict(strategy='S05',sizing='B2',worst_profit=.4,profitable_scenarios=5,losing_scenarios=0,inactive_scenarios=0),'stress_signal_attempts':dict(approved=False,reason='EDGE_LOST')}
    for k,v in samples.items():r[k]=pd.DataFrame([v])
    for name,f in build_all(r).items():assert len(f.data)>0,name; f.to_json(); print('PASS:',name)
    print('8/8 chart tests passed; empty-data tests passed; no production files touched')

def main():
    p=argparse.ArgumentParser(); p.add_argument('--test',action='store_true'); a=p.parse_args()
    if a.test:return self_test()
    r,errors=load_research()
    if errors:raise SystemExit(str(errors))
    issues=validate_reports(r)
    if issues:raise SystemExit(str(issues))
    for name,f in build_all(r).items():f.to_json(); print('PASS:',name)
    print('8/8 research charts serialized successfully')
if __name__=='__main__':main()
