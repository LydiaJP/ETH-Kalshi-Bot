"""Read-only Plotly charts for validated streaming snapshots."""
import plotly.graph_objects as go
from dashboard.stream_data import load_stream

YES = '#2DD4BF'
NO = '#F87171'

def build_orderbook_chart(snapshot, limit=10):
    fig = go.Figure()
    if snapshot.get('market_data_ready'):
        for key, label, color in [('yes_levels','YES bids',YES),('no_levels','NO bids',NO)]:
            rows = snapshot.get(key, [])[:limit]
            if rows:
                fig.add_trace(go.Bar(name=label, x=[p*100 for p,q in rows], y=[q for p,q in rows], marker_color=color, hovertemplate='%{x:.2f}¢ · %{y:,.2f} contracts<extra>%{fullData.name}</extra>'))
    if not fig.data:
        fig.add_annotation(text='No validated order book available',showarrow=False,x=.5,y=.5,xref='paper',yref='paper')
    fig.update_layout(template='plotly_dark',paper_bgcolor='#0B1120',plot_bgcolor='#131D2D',barmode='group',height=320,margin=dict(l=45,r=15,t=35,b=45),xaxis=dict(title='Bid price (¢)',range=[0,100]),yaxis_title='Contracts',legend=dict(orientation='h',y=1.12),uirevision=snapshot.get('ticker'))
    return fig

def build_depth_chart(snapshot, limit=10):
    fig=go.Figure()
    if snapshot.get('market_data_ready'):
        for key,label,color in [('yes_levels','YES bid depth',YES),('no_levels','NO bid depth',NO)]:
            rows=snapshot.get(key,[])[:limit]
            if rows:
                total=0; cumulative=[]
                for p,q in rows:
                    total+=q; cumulative.append(total)
                fig.add_trace(go.Scatter(x=list(range(1,len(rows)+1)),y=cumulative,name=label,mode='lines+markers',line=dict(color=color,shape='hv'),customdata=[p*100 for p,q in rows],hovertemplate='Level %{x} · %{customdata:.2f}¢ · %{y:,.2f} cumulative contracts<extra>%{fullData.name}</extra>'))
    if not fig.data:
        fig.add_annotation(text='No validated depth available',showarrow=False,x=.5,y=.5,xref='paper',yref='paper')
    fig.update_layout(template='plotly_dark',paper_bgcolor='#0B1120',plot_bgcolor='#131D2D',height=300,margin=dict(l=45,r=15,t=35,b=45),xaxis=dict(title='Bid level rank (best first)',dtick=1),yaxis_title='Cumulative contracts',legend=dict(orientation='h',y=1.12),uirevision=snapshot.get('ticker'))
    return fig

def test():
    s=dict(market_data_ready=True,yes_levels=[(.995,2.5),(.994,3)],no_levels=[(.004,1.25)])
    a=build_orderbook_chart(s); b=build_depth_chart(s)
    assert len(a.data)==2 and abs(a.data[0].x[0]-99.5)<1e-9 and a.data[0].y[0]==2.5
    print('PASS fractional price and quantity')
    assert list(b.data[0].y)==[2.5,5.5]
    print('PASS cumulative depth')
    assert len(build_orderbook_chart(dict(s,no_levels=[])).data)==1
    print('PASS one-sided liquidity')
    assert not build_orderbook_chart(dict(s,market_data_ready=False)).data
    assert not build_depth_chart(dict(s,market_data_ready=False)).data
    print('PASS unavailable data suppressed')
    assert len(build_orderbook_chart(s,1).data[0].x)==1
    print('PASS level limit')

if __name__=='__main__':
    import sys
    if '--test' in sys.argv: test()
    else:
        s=load_stream(); print('Readiness:',s['reason']); print('Chart traces:',len(build_orderbook_chart(s).data),len(build_depth_chart(s).data))
