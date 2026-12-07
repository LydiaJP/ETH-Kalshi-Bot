"""Read-only Model Intelligence page."""
import streamlit as st
import json
from dashboard import model_analytics as ma, model_charts as mc


def render_model_intelligence():
    st.header('Model Intelligence')
    st.caption('Forward evaluation · historical quote replay · research only')
    st.warning('Exploratory results reuse the same contracts. No strategy is approved for live trading.')
    root = ma.ROOT
    pointer = root / "current_batch.json"
    if pointer.exists():
        try:
            meta = json.loads(pointer.read_text(encoding="utf-8"))
            root = root / "batches" / meta["batch"]
            st.caption("Research published: " + meta["published_at"])
        except (OSError, ValueError, KeyError) as exc:
            st.error(f"Research pointer unavailable: {exc}")
            return
    reports, errors = ma.load_research(root)
    if errors:
        st.error('Research reports unavailable or incomplete.')
        st.json(errors)
        return
    issues = ma.validate_reports(reports)
    if issues:
        st.error('Research reconciliation failed. Charts withheld until reports agree.')
        st.write(issues)
        return
    r = reports
    o = ma.research_overview(r)
    for col, label, value in zip(st.columns(4), ['Observations','Settled contracts','Settlement coverage','Stress portfolios'], [o['observations'],o['contracts'],f"{o['coverage']:.2%}",o['stress']['portfolios']]):
        col.metric(label,value)
    st.caption('Validated saved reports. The independent research coordinator publishes updates when running.')
    def chart(fig,key):
        st.plotly_chart(fig,use_container_width=True,key='mi_'+key,config={'displaylogo':False})
    models = r['model_metrics'].model.drop_duplicates().tolist()
    a,b,c,d = st.tabs(['Model quality','Conditional performance','Strategy research','Execution stress'])
    with a:
        left,right=st.columns(2)
        weighting=left.selectbox('Weighting',['contract','observation'],key='mi_weight')
        metric=right.selectbox('Metric',list(mc.METRICS),index=1,format_func=mc.METRICS.get,key='mi_metric')
        chart(mc.model_comparison(r['model_metrics'],metric,weighting),'comparison')
        selected=st.multiselect('Calibration models',models,default=[m for m in ['Raw Market','Combined','Market Correction'] if m in models],key='mi_cal_models')
        chart(mc.calibration(r['model_calibration'],selected),'calibration')
        st.caption('Calibration and bootstrap intervals use contract-weighted research reports. Lower Brier score and log loss are better.')
        chart(mc.brier_intervals(r['model_metrics']),'intervals')
        st.dataframe(r['model_metrics'].loc[lambda x:x.weighting.eq(weighting)],hide_index=True,use_container_width=True)
    with b:
        dimensions=r['model_breakdowns'].dimension.drop_duplicates().tolist()
        if dimensions:
            dimension=st.selectbox('Breakdown',dimensions,key='mi_dimension')
            bm=st.selectbox('Breakdown metric',list(mc.METRICS),key='mi_bmetric',format_func=mc.METRICS.get)
            chosen=st.multiselect('Models',models,default=models,key='mi_break_models')
            chart(mc.breakdown(r['model_breakdowns'],dimension,bm,chosen),'breakdown')
            st.dataframe(r['model_breakdowns'].loc[lambda x:x.dimension.eq(dimension)&x.model.isin(chosen)],hide_index=True,use_container_width=True)
        st.caption('Small subgroups and repeated observations limit inference.')
    with c:
        sizing=st.selectbox('Position sizing',list(ma.SIZING),index=1,format_func=ma.SIZING.get,key='mi_edge_size')
        for col,label,value in zip(st.columns(3),['Profitable portfolios','Inactive portfolios','Execution rate'],[o['edge']['profitable'],o['edge']['inactive'],f"{o['edge']['execution_rate']:.2%}"]):col.metric(label,value)
        chart(mc.strategy_profit(r['edge_strategy_metrics'],sizing),'profit')
        st.dataframe(r['edge_strategy_metrics'].loc[lambda x:x.sizing.eq(sizing)].sort_values('net_profit',ascending=False),hide_index=True,use_container_width=True)
        st.caption('Portfolio counts are not independent experiments. Inactive portfolios are not profitable strategies.')
    with d:
        size=st.selectbox('Stress sizing',list(ma.SIZING),index=1,format_func=ma.SIZING.get,key='mi_stress_size')
        strategies=st.multiselect('Strategies',list(ma.STRATEGIES),default=['S03','S05','S06','S08','S11','S12'],format_func=ma.STRATEGIES.get,key='mi_stress_models')
        chart(mc.stress_sensitivity(r['stress_strategy_metrics'],size,strategies),'sensitivity')
        chart(mc.robustness(r['stress_robustness'],size),'robustness')
        scenario=st.selectbox('Rejection scenario',['All']+list(ma.SCENARIOS),key='mi_scenario')
        attempts=r['stress_signal_attempts']; attempts=attempts[attempts.sizing_id.eq(size)&attempts.research_strategy.isin(strategies)]
        if scenario!='All':attempts=attempts[attempts.scenario.eq(scenario)]
        chart(mc.rejections(attempts),'rejections')
        st.dataframe(r['stress_robustness'].loc[lambda x:x.sizing.eq(size)],hide_index=True,use_container_width=True)
        st.caption('Fixed slippage scenarios, recorded quotes without depth, settlement assumed at expiration. Not actual paper fills.')
    with st.expander('Download research reports'):
        name=st.selectbox('Report',list(r),key='mi_export_name')
        st.download_button('Download CSV',r[name].to_csv(index=False),file_name=name+'.csv',mime='text/csv',key='mi_export',on_click='ignore')
