"""Read-only performance charts. Optional data arguments support snapshot reuse and tests."""
import pandas as pd
import plotly.graph_objects as go
from dashboard.charts import COLORS, ACCOUNT_COLORS, apply_theme, empty_chart
from dashboard.analytics import (load_strategy_analytics, load_daily_performance,
                                 load_execution_analytics, load_model_quality)


def finish(fig, key, ylabel='', height=340):
    apply_theme(fig, height=height)
    fig.update_layout(uirevision=key)
    fig.update_yaxes(title_text=ylabel)
    return fig


def daily_chart(data=None, cumulative=False):
    df = load_daily_performance() if data is None else data
    if df.empty:
        return empty_chart('Waiting for settled paper trades.', 340)
    df = df.copy()
    df['date'] = pd.to_datetime(df['date'], utc=True)
    days = pd.date_range(df.date.min(), df.date.max(), freq='D')
    fig = go.Figure()
    for account in ACCOUNT_COLORS:
        values = df[df.account_id.eq(account)].groupby('date').net_profit.sum().reindex(days, fill_value=0)
        if cumulative:
            fig.add_scatter(x=days, y=values.cumsum(), name=account, mode='lines+markers', line=dict(color=ACCOUNT_COLORS[account], shape='hv'))
        else:
            fig.add_bar(x=days, y=values, name=account, marker_color=ACCOUNT_COLORS[account])
    finish(fig, 'cumulative-pnl' if cumulative else 'daily-pnl', 'Realized profit ($)')
    fig.update_layout(barmode='group')
    fig.add_hline(y=0, line_color=COLORS['muted'], line_dash='dot')
    return fig


def build_daily_profit_chart(data=None):
    return daily_chart(data)


def build_cumulative_profit_chart(data=None):
    return daily_chart(data, cumulative=True)


def build_trade_outcome_chart(account_id='B1', data=None):
    df = load_strategy_analytics() if data is None else data
    rows = df[df.account_id.eq(account_id)]
    if rows.empty or not rows.iloc[0].settled_trades:
        return empty_chart('No settled trades for this account.', 320)
    r = rows.iloc[0]
    fig = go.Figure(go.Pie(labels=['Wins','Losses','Breakeven'], values=[r.wins,r.losses,r.breakeven], hole=.65, sort=False, marker_colors=[COLORS['green'],COLORS['red'],COLORS['muted']], textinfo='percent'))
    finish(fig, f'outcomes-{account_id}', height=320)
    fig.update_layout(hovermode='closest', annotations=[dict(text=f'{int(r.settled_trades)} trades', x=.5,y=.5,showarrow=False)])
    return fig


def strategy_bar(data, column, label, key, suffix='', prefix=''):
    df = load_strategy_analytics() if data is None else data
    if df.empty:
        return empty_chart('No account data available.')
    fig = go.Figure(go.Bar(x=df.account_id, y=df[column], marker_color=[ACCOUNT_COLORS.get(a,COLORS['blue']) for a in df.account_id]))
    finish(fig,key,label,300)
    fig.update_yaxes(ticksuffix=suffix,tickprefix=prefix)
    return fig


def build_strategy_return_chart(data=None):
    return strategy_bar(data,'return_pct','Realized return','returns','%')


def build_fee_chart(data=None):
    return strategy_bar(data,'total_fees','Total recorded fees','fees',prefix='$')


def build_execution_chart(data=None):
    df = load_execution_analytics()[0] if data is None else data
    if df.empty or df.attempts.sum()==0:
        return empty_chart('No execution attempts recorded.')
    fig = go.Figure()
    for col,color in [('approved','green'),('rejected','red')]:
        fig.add_bar(x=df.account_id,y=df[col],name=col.title(),marker_color=COLORS[color])
    finish(fig,'execution','Attempts')
    fig.update_layout(barmode='stack')
    return fig


def build_rejection_chart(data=None):
    df = load_execution_analytics()[1] if data is None else data
    if df.empty:
        return empty_chart('No rejected execution attempts recorded.')
    fig = go.Figure()
    for account,color in ACCOUNT_COLORS.items():
        r=df[df.account_id.eq(account)]
        fig.add_bar(y=r.reason,x=r['count'],orientation='h',name=account,marker_color=color)
    finish(fig,'rejections',height=max(340, 35*df.reason.nunique()+100))
    fig.update_layout(barmode='stack',hovermode='closest')
    fig.update_yaxes(side='left',automargin=True)
    fig.update_xaxes(title_text='Rejected attempts')
    return fig


def build_calibration_chart(quality=None):
    q=load_model_quality() if quality is None else quality
    df=q['calibration']
    if df.empty:
        return empty_chart('Waiting for settled contract outcomes.')
    fig=go.Figure()
    fig.add_scatter(x=[0,1],y=[0,1],mode='lines',name='Perfect calibration',line=dict(color=COLORS['muted'],dash='dash'))
    fig.add_scatter(x=df.mean_probability,y=df.observed_frequency,mode='markers',name='Observed bins',customdata=df.observations,marker=dict(color=COLORS['green'],size=10),hovertemplate='Predicted %{x:.1%}<br>Observed %{y:.1%}<br>Contracts %{customdata}<extra></extra>')
    finish(fig,'calibration','Observed YES frequency',400)
    fig.update_xaxes(range=[0,1],tickformat='.0%',title_text='Predicted YES probability')
    fig.update_yaxes(range=[0,1],tickformat='.0%')
    fig.update_layout(hovermode='closest')
    return fig


def build_target_chart(data=None):
    df=load_strategy_analytics() if data is None else data
    if df.empty:
        return empty_chart('No account data available.')
    fig=go.Figure(go.Bar(y=df.account_id,x=df.target_progress*100,orientation='h',marker_color=[ACCOUNT_COLORS.get(a,COLORS['blue']) for a in df.account_id],text=[f'${v:.2f} / ${t:.2f}' for v,t in zip(df.realized_equity,df.target_balance)],textposition='auto'))
    finish(fig,'target',height=280)
    fig.add_vline(x=100,line_dash='dash',line_color=COLORS['gold'])
    fig.update_xaxes(ticksuffix='%',title_text='Realized equity / target')
    fig.update_yaxes(side='left')
    return fig


def self_test():
    strategies=load_strategy_analytics()
    daily=load_daily_performance()
    attempts,reasons=load_execution_analytics()
    quality=load_model_quality()
    synthetic=strategies.copy()
    synthetic.loc[:, 'settled_trades']=3
    synthetic.loc[:, 'wins']=2
    synthetic.loc[:, 'losses']=1
    synthetic.loc[:, 'breakeven']=0
    sample_daily=pd.DataFrame({'account_id':['B1','B1','B2'],'date':['2026-01-01','2026-01-02','2026-01-02'],'net_profit':[.5,-.25,.2]})
    sample_attempts=pd.DataFrame({'account_id':['B1'],'attempts':[3],'approved':[2],'rejected':[1]})
    sample_reasons=pd.DataFrame({'account_id':['B1'],'reason':['TEST'],'count':[1]})
    sample_quality={'calibration':pd.DataFrame({'mean_probability':[.7],'observed_frequency':[.6],'observations':[10]})}
    tests=[('Daily P&L',build_daily_profit_chart,daily,sample_daily),('Cumulative P&L',build_cumulative_profit_chart,daily,sample_daily),('Trade outcomes',lambda d:build_trade_outcome_chart(data=d),strategies,synthetic),('Strategy returns',build_strategy_return_chart,strategies,synthetic),('Fees',build_fee_chart,strategies,synthetic),('Execution',build_execution_chart,attempts,sample_attempts),('Rejections',build_rejection_chart,reasons,sample_reasons),('Calibration',build_calibration_chart,quality,sample_quality),('Target',build_target_chart,strategies,synthetic)]
    for name,fn,actual,sample in tests:
        fn(actual).to_json()
        fig=fn(sample)
        assert len(fig.data)>0, name
        fig.to_json()
        print(f'PASS | {name} (database and synthetic)')
    print('Analytics chart validation: PASS | Database access: READ ONLY')

if __name__=='__main__':
    self_test()
