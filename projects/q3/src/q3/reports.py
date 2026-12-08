"""从已经保存的表和摘要生成两份易读报告；不加载完整Q1、不做优化。"""
from __future__ import annotations
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd
from . import common as c
from .report_data import read_table,read_json,fmt,table,link


def generate(source=None,destination=None,provenance=None,manifest_path=None):
    source=Path(source or c.OUT);dest=Path(destination or c.OUT);dest.mkdir(parents=True,exist_ok=True)
    loaded=[]
    def t(name):
        p=source/'tables'/name;loaded.append(p)
        return pd.read_csv(p)
    bridge=read_json('models/frozen_bridge_summary.json',source);loaded.append(source/'models/frozen_bridge_summary.json')
    interface=read_json('models/q3_optima_interface.json',source);loaded.append(source/'models/q3_optima_interface.json')
    alloc=t('optimal_allocations.csv');recipes=t('optimal_recipes_long.csv')
    main=alloc.query("grid=='main' and cost=='exp' and Lctx==2048").sort_values('log10C')
    anchors=main[main.log10C.isin([19.,22.,24.])].sort_values('log10C')
    if len(anchors)!=3:raise ValueError('报告要求三个完整主锚点；少量调试输出不能冒充完整扫描。')
    pars=bridge['parameters'];E=pars['E']
    ev=t('structural_events.csv');unc=t('conditional_uncertainty_summary.csv');env=t('structural_scenario_envelopes.csv')
    sense=t('sensitivity_allocations.csv');regret=t('feasible_policy_regret.csv');bounded=t('bounded_support_control.csv')
    fixed=t('fixed_pref_baseline.csv');noq=t('no_quality_baseline.csv');lib=t('finite_recipe_library_control.csv')
    direct=t('fixed_pref_direct_2d_crosscheck.csv');full=t('full_512_weight_crosscheck.csv')
    repairs=t('neighbor_repair_diff.csv');neighbor=t('neighbor_feasible_audit_after.csv')
    contexts=t('C7_context_scenarios.csv');pe=t('parameter_event_summary.csv');near=t('near_optimal_sets.csv')
    scan_fail=t('solver_failures.csv');unc_fail=t('uncertainty_failures.csv')
    solver=t('solver_runs.csv');param=t('parameter_bootstrap_optima.csv');reference=t('reference_resample_optima.csv');event_grid=t('parameter_event_local_scan.csv')
    if provenance is None:
        status_path=source/'audit/refactor_stage_status.json'
        st=json.loads(status_path.read_text(encoding='utf8')) if status_path.exists() else {}
        done=st.get('completed',{})
        if all(k in done for k in ['audit','bridge','optimize','repair','controls','regimes','sensitivity','uncertainty']):
            provenance='本报告读取当前输出目录；阶段记录显示已运行上述数值阶段。是否完成全部验算请另外检查12阶段，来源真实性和全局最优仍未由此证明。'
        else:
            provenance='本报告读取已有结果或导入缓存，只重新组织文字和表格，不表示从C7及完整冻结输入重新执行了优化。'
    tokens={'PROVENANCE':provenance,'N_SCAN':str(len(alloc)), 'N_MAIN':str(alloc.grid.eq('main').sum()),'N_DIAG':str(alloc.grid.eq('diagnostic').sum()),
            'F_REF':fmt(bridge['F_ref'],12),'Q0_REF':fmt(bridge['Q0_ref_neutral'],10),
            'N_SLOPE':fmt(pars['beta']/(pars['alpha']+pars['beta']),8),'D_SLOPE':fmt(pars['alpha']/(pars['alpha']+pars['beta']),8),
            'N_EVENTS':str(len(ev)),'N_UNRESOLVED':str(ev.status.str.contains('unresolved|unproven').sum()),
            'N_REPAIRS':str(len(repairs)),'MAX_REPAIR':fmt(repairs.improvement.max() if len(repairs) else 0,9),
            'NEIGHBOR_VIOLATIONS':str(int(neighbor.violation.sum())), 'N_NEAR':str(len(near)),
            'N_SCAN_FAILURES':str(len(scan_fail)), 'N_UNC_FAILURES':str(len(unc_fail)),
            'N_SENSITIVITY':str(sense.status.eq('converged').sum()),'N_PARAM_ROWS':str(len(param)), 'N_REF_ROWS':str(len(reference)),
            'N_EVENT_GRID':str(len(event_grid)), 'N_EVENT_OBS':str(int(pe.iloc[0].n_observed)),
            'N_EVENT_NOT':str(int(pe.iloc[0].n_not_observed)), 'N_PARAM_REPS':str(int(pe.iloc[0].n_replicates)),
            'EVENT_MEDIAN':fmt(pe.iloc[0].log10C_median,8),
            'DIRECT_DIFF':fmt(direct['difference'].abs().max(),10),'FULL512_DIFF':fmt(full.iloc[0]['difference'],9),
            'N_SOLVER_STARTS':str(len(solver)),'N_SOLVER_NONCONVERGED':str((~solver.converged.astype(bool)).sum()),
            'HIGH_N_FACTOR':fmt(anchors.iloc[-1].N_above_B1_max_factor,6),'HIGH_D_FACTOR':fmt(anchors.iloc[-1].D_above_B1_max_factor,6),
            'QUALITY_PEAK_SHARE':fmt(100*main.squality.max(),6),'QUALITY_PEAK_LOGC':fmt(main.loc[main.squality.idxmax(),'log10C'],6)}
    low=anchors.iloc[0];high=anchors.iloc[-1]
    tokens.update(LOW_N_B=fmt(low.N_B,4),LOW_D_B=fmt(low.D_B,4),LOW_Q=fmt(low.Q,4),LOW_QUALITY_SHARE=f"{100*low.squality:.2f}%",HIGH_N_B=fmt(high.N_B,4),HIGH_D_B=fmt(high.D_B,2),HIGH_LOSS=fmt(high.Loss,6))
    bh=bounded.sort_values('budget').iloc[-1]
    tokens.update(BOUNDED_HIGH_UNUSED=f"{bh.unused_fraction:.2%}",BOUNDED_HIGH_LOSS=fmt(bh.Loss,6))
    def domain_share(run_id,dom):
        z=recipes[(recipes.run_id==run_id)&(recipes.domain==dom)]
        return f"{float(z.iloc[0].share):.2%}" if len(z) else '未记录'
    tokens['GITHUB_LOW']=domain_share(low.run_id,'github');tokens['GITHUB_HIGH']=domain_share(high.run_id,'github')
    tokens['UPPER_ANCHOR_BUDGETS']='、'.join(f'{r.budget_FLOPs:.0e}' for r in anchors.itertuples() if r.Q>=1-1e-6) or '无'
    for key,typ,status in [('B_CANDIDATES','B_possible_branch_or_smooth',None),('B_SMOOTH','B_possible_branch_or_smooth','smooth_or_optimizer_switch_no_structural_jump'),('C_CANDIDATES','C_domain_activation',None),('C_CONFIRMED','C_domain_activation','refined_true_share_activation'),('C_UNRESOLVED','C_domain_activation','threshold_sensitive_or_unresolved'),('D_CROSS','D_smooth_share_crossing',None),('A_REFINED','A_quality_regime',None)]:
        mask=ev.event_type.eq(typ)
        if status is not None:mask &= ev.status.eq(status)
        tokens[key]=str(int(mask.sum()))
    tokens['PARAMETER_TABLE']=table(['参数','冻结值','作用'],[[k,fmt(pars[k],12),v] for k,v in [('E','损失下限项'),('A','参数项系数'),('B','数据项系数'),('alpha','参数标度指数'),('beta','数据标度指数'),('quality_kappa','质量响应系数')]])
    tokens['ANCHOR_TABLE']=table(['预算FLOPs','N（十亿参数）','D（十亿Token）','Q0','Q','Loss','质量算力占比','N/D均在B1矩形内'],
        [[f'{r.budget_FLOPs:.0e}',r.N_B,r.D_B,r.Q0,r.Q,r.Loss,f'{100*r.squality:.3f}%',r.inside_B1_rectangle] for r in anchors.itertuples()])
    rows=[]
    for r in anchors.itertuples():
        z=recipes[recipes.run_id==r.run_id].sort_values('share',ascending=False).head(3)
        rows.append([f'{r.budget_FLOPs:.0e}','；'.join(f'{s.domain} {s.share:.2%}' for s in z.itertuples()),int(r.n_active_atoms)])
    tokens['RECIPE_TABLE']=table(['预算','前三域及份额','凸组合中非零原配方数'],rows)
    cost=alloc.query("grid=='main' and Lctx==2048 and log10C in [19.,22.,24.]").sort_values(['cost','log10C'])
    tokens['COST_ANCHOR_TABLE']=table(['成本','预算','N（B）','D（B）','Q','Loss'],[[r.cost,f'{r.budget_FLOPs:.0e}',r.N_B,r.D_B,r.Q,r.Loss] for r in cost.itertuples()])
    tokens['CONTEXT_TABLE']=table(['C7上下文档位','模型行数','注意力/训练开销'],[[int(r.Lctx),int(r.n_C7_models),r.attn_over_train] for r in contexts.itertuples()])
    tokens['BOUNDED_TABLE']=table(['预算','N（B）','D（B）','Loss','未用预算比例'],[[f'{r.budget:.0e}',r.N_B,r.D_B,r.Loss,f'{r.unused_fraction:.3%}'] for r in bounded.itertuples()])
    meanings={'A_quality_regime':('质量达到或离开边界','质量状态变化，不是全局相变证明'),
              'B_possible_branch_or_smooth':('相邻配方或质量变化较大','只作为分支候选'),
              'C_domain_activation':('真实领域份额跨阈值','不使用w原子变化代替'),
              'D_smooth_share_crossing':('算力份额相等并交叉','平滑交叉不称结构突变')}
    tokens['EVENT_TABLE']=table(['事件','含义','记录行数','解释边界'],[[k,*[v[0]],int(ev.event_type.eq(k).sum()),v[1]] for k,v in meanings.items()])
    tokens['EVENT_STATUS_TABLE']=table(['事件类别','细化状态','行数'],[[a,b,n] for (a,b),n in ev.groupby(['event_type','status']).size().items()])
    upper=ev[(ev.grid=='main')&(ev.cost=='exp')&(ev.Lctx==2048)&ev.event_type.eq('A_quality_regime')&ev.right_quality_state.eq('Q_upper')]
    if len(upper):
        ur=upper.iloc[0];tokens['UPPER_EVENT_RANGE']=f'{ur.refined_lo:.7f}—{ur.refined_hi:.7f}';tokens['UPPER_EVENT_C']=fmt(10**((ur.refined_hi+ur.refined_lo)/2),8)
    else:tokens['UPPER_EVENT_RANGE']='未观察到';tokens['UPPER_EVENT_C']='未观察到'
    unproven=ev[ev.status.eq('persistent_jump_candidate_unproven_branch_crossing')]
    tokens['BRANCH_NOTE']=f'仍有{len(unproven)}条持续跳跃候选未证明分支交叉，其中{unproven.grid.eq("diagnostic").sum()}条在补充诊断区间。'
    u=unc[(unc.kind=='paired_parameter')&(unc.metric=='Loss')]
    tokens['UNCERTAINTY_TABLE']=table(['预算','有效/计划','2.5%分位','中位数','97.5%分位'],[[f'{r.budget_FLOPs:.0e}',f'{r.n_valid}/{r.n_expected}',r.q025,r.median,r.q975] for r in u.itertuples()])
    gap=[]
    for r in lib.itertuples():
        cr=cost[(cost.cost==r.cost)&np.isclose(cost.budget_FLOPs,r.budget)]
        if len(cr):gap.append(r.Loss-float(cr.iloc[0].Loss))
    tokens['MIN_LIBRARY_GAP']=fmt(min(gap),9)
    rows=[]
    for r in anchors.itertuples():
        def loss(x):return float(x[(x.cost=='exp')&np.isclose(x.budget,r.budget_FLOPs)].iloc[0].Loss)
        rows.append([f'{r.budget_FLOPs:.0e}',r.Loss,loss(fixed),loss(noq),loss(lib),loss(fixed)-r.Loss])
    tokens['BASELINE_COMPARE_TABLE']=table(['预算','联合连续配方','固定p_ref','不提升质量','仅512原配方','相对固定p_ref的Loss降低'],rows)
    er=env[env.axis=='mapping'];rows=[]
    for r in u.itertuples():
        v=er[np.isclose(er.budget,r.budget_FLOPs)].iloc[0]
        rows.append([f'{r.budget_FLOPs:.0e}',f'{r.q025:.6f}—{r.q975:.6f}',r.q975-r.q025,f'{v["min"]:.6f}—{v["max"]:.6f}',v['max']-v['min']])
    tokens['INTERVAL_COMPARE_TABLE']=table(['预算','参数2.5%—97.5%','参数区间宽度','映射情景最小—最大','情景宽度'],rows)
    rr=regret.loc[regret.relative_regret.idxmax()]
    tokens.update(MAX_REGRET=f'{rr.relative_regret:.3%}',MAX_REGRET_SCENARIO=str(rr.sensitivity),MAX_REGRET_BUDGET=f'{rr.budget:.0e}')
    paths={
        'SOURCE_LEDGER':('数据利用表','audit/data_use_ledger.csv'),'INPUT_MANIFEST':('输入哈希记录','audit/input_manifest_before.json'),
        'BRIDGE_SUMMARY':('冻结桥接摘要','models/frozen_bridge_summary.json'),'COST_CONFIG':('成本定义','audit/cost_functions.json'),
        'SCENARIO_CONFIG':('场景定义','audit/scenario_definitions.json'),'ALLOCATIONS':('完整预算配置表','tables/optimal_allocations.csv'),
        'RECIPES':('17域配方长表','tables/optimal_recipes_long.csv'),'CONTEXTS':('C7上下文表','tables/C7_context_scenarios.csv'),
        'INTERFACE':('Q3配置命名接口','models/q3_optima_interface.json'),'FIGURE_MAP':('图表来源索引','figures/figure_source_map.csv'),
        'BOUNDED_LINK':('B1范围约束对照','tables/bounded_support_control.csv'),'SOLVER_RUNS':('逐起点求解记录','tables/solver_runs.csv'),
        'REPAIR_LINK':('邻预算修复差异','tables/neighbor_repair_diff.csv'),'REGRET_LINK':('可行策略后悔值','tables/feasible_policy_regret.csv')}
    for key,(label,path) in paths.items():tokens[key]=link(label,path,source,dest)
    for key,names in {
        'CONTROLS_LINKS':['fixed_pref_baseline.csv','no_quality_baseline.csv','finite_recipe_library_control.csv','fixed_pref_direct_2d_crosscheck.csv','full_512_weight_crosscheck.csv'],
        'EVENT_LINKS':['structural_events.csv','event_refinement_log.csv','parameter_event_status.csv','parameter_event_summary.csv'],
        'UNCERTAINTY_LINKS':['conditional_uncertainty_summary.csv','structural_scenario_envelopes.csv','parameter_bootstrap_optima.csv','reference_resample_optima.csv']}.items():
        tokens[key]='、'.join(link(n,'tables/'+n,source,dest) for n in names)
    templates=c.HERE/'docs/report_templates'
    for name,outname in [('final_report.md','final_report.md'),('analysis_report.md','现有结果分析报告.md')]:
        text=(templates/name).read_text(encoding='utf8')
        for k,v in tokens.items():text=text.replace('{{'+k+'}}',str(v))
        pending=re.findall(r'\{\{[^}]+\}\}',text)
        if pending:raise RuntimeError(f'报告占位符未填：{pending}')
        (dest/outname).write_text(text,encoding='utf8')
    record=dict(source_directory=str(source),reports=['final_report.md','现有结果分析报告.md'],
                provenance=provenance,meaning='只记录本报告实际读取的结果文件；未重新优化',
                sources=c.manifest(list(dict.fromkeys(loaded))))
    manifest_path=Path(manifest_path) if manifest_path else dest/'audit/refactor_report_sources.json'
    c.save_json(manifest_path,record)
    return dict(reports=record['reports'],source_files=len(record['sources']))

def run():return generate()
