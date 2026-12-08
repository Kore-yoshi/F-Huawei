"""独立核对已保存 CSV/JSON/NPZ；缺少核心来源时明确跳过，不补造输入。"""
from __future__ import annotations
import importlib.util
import json
from pathlib import Path
import numpy as np
import pandas as pd
from . import common as c
from .costs import Cost


def run(base=None,destination=None):
    base=Path(base or c.OUT);dest=Path(destination or c.OUT);records=[]
    read=lambda n:pd.read_csv(base/'tables'/n)
    a=read('optimal_allocations.csv');rec=read('optimal_recipes_long.csv');wit=read('recipe_hull_witness.csv')
    b=json.loads((base/'models/frozen_bridge_summary.json').read_text(encoding='utf8'))
    interface=json.loads((base/'models/q3_optima_interface.json').read_text(encoding='utf8'))
    pars=b['parameters'];E=pars['E'];names=b['input_domains'];pref=np.array(b['p_ref'])
    def close(x,y,atol=1e-9,rtol=1e-9):
        if not np.allclose(x,y,atol=atol,rtol=rtol,equal_nan=True):raise AssertionError(f'最大绝对差 {np.nanmax(np.abs(np.asarray(x)-np.asarray(y)))}')
    def check(name,fn):
        try:
            detail=fn();records.append(dict(check=name,status='passed',detail=detail))
        except Exception as e:records.append(dict(check=name,status='failed',detail=f'{type(e).__name__}: {e}'))
    def skip(name,why):records.append(dict(check=name,status='skipped',detail=why))
    def assert_(condition,message):
        if not condition:raise AssertionError(message)
    def sizes():
        assert_(len(a)==1596 and a.grid.eq('main').sum()==1515 and a.grid.eq('diagnostic').sum()==81,'扫描数量不是原完整设计')
        assert_(a.run_id.is_unique,'重复run_id');assert_(len(rec)==1596*17,'配方长表行数异常')
        assert_(len(names)==17 and len(b['target_domains'])==13,'领域数量异常')
        return dict(scan_rows=len(a),recipe_rows=len(rec))
    check('完整扫描与领域维数',sizes)
    def recipes():
        assert_(not rec.duplicated(['run_id','domain']).any(),'领域长表重复')
        assert_(set(rec.run_id)==set(a.run_id) and set(rec.domain)==set(names),'配方身份不同')
        close(rec.groupby('run_id').share.sum(),1,atol=1e-10)
        assert_(rec.share.min()>=-1e-12,'负份额');assert_((wit.weight>=-1e-12).all(),'负凸组合权重')
        close(wit.groupby('run_id').weight.sum(),1,atol=1e-10)
        assert_(wit.atom_row_0based.between(0,511).all(),'原配方索引范围错误')
        return '逐行份额及凸组合权重非负、归一且身份一致；尚未证明w乘实际P等于p'
    check('配方与凸组合权重的格式',recipes)
    def packed():
        with np.load(base/'models/recipe_hull_witness.npz',allow_pickle=False) as z:
            assert_(z['run_id'].tolist()==a.run_id.tolist(),'NPZ运行顺序不同')
            for i,rid in enumerate(z['run_id']):
                g=wit[wit.run_id==rid];sl=slice(z['indptr'][i],z['indptr'][i+1])
                close(g.weight,z['weight'][sl],atol=1e-12)
                assert_(np.array_equal(g.atom_row_0based,z['atom_row'][sl]),'NPZ/CSV原子不同')
                assert_(np.array_equal(g.A4_index,z['A4_index'][g.atom_row_0based.to_numpy(int)]),'A4编号不同')
        return f'{len(a)}组NPZ/CSV凸组合记录一致'
    check('压缩证书与CSV逐值一致',packed)
    pmat=rec.pivot(index='run_id',columns='domain',values='share').reindex(index=a.run_id,columns=names).to_numpy(float)
    qv=np.array([r['Q_point_assumed'] if r['Q_point_assumed'] is not None else interface['neutral_unknown_quality_assumption'] for r in interface['quality_mapping']])
    def q0check():
        assert_(a.mapping.eq('neutral').all(),'此检查仅适用主扫描neutral')
        close(pmat@qv,a.Q0,atol=1e-10);close(a.Q0+(1-a.Q0)*a.s,a.Q,atol=1e-10)
        assert_((a.Q>=a.Q0-1e-12).all() and (a.Q<=1+1e-12).all(),'Q范围错误')
        return '由已保存17域映射和配方重算Q0及Q'
    check('参照质量与质量提升参数',q0check)
    N=a.N.to_numpy();D=a.D.to_numpy();Q=a.Q.to_numpy();Q0=a.Q0.to_numpy()
    M=np.power(a.F_A/a.F_ref,a.transport_lambda).to_numpy()
    U=pars['A']*(N/1e9)**(-pars['alpha']);V=pars['B']*(D/1e11)**(-pars['beta'])*M
    h=lambda x,xi:1+pars['quality_kappa']*(1-x**xi)
    L=E+h(Q,a.xi)/h(Q0,a.xi)*(U+V)
    G=np.array([Cost(r.cost,r.cost_multiplier).increment(r.Q,r.Q0) for r in a.itertuples()])
    K=(6+a.eta.to_numpy()*a.Lctx.to_numpy())*N+G
    def objective():
        close(M,a.M);close(L,a.Loss,atol=1e-10);close(np.log(np.asarray(L)-E),a.log_reducible,atol=1e-10)
        return dict(rows=len(a),max_abs_loss_error=float(np.max(np.abs(L-a.Loss))),scope='使用已存F_A，不替代完整Q1函数核验')
    check('1596配置联合目标复算',objective)
    def budget():
        close(G,a.G_FLOPs_per_token,atol=1e-4);close(K,a.K_FLOPs_per_token,atol=1e-3)
        C=a.budget_FLOPs.to_numpy();close((6*N*D)/C,a.strain,atol=1e-10)
        close(a.eta*N*D*a.Lctx/C,a.sattn,atol=1e-10);close(D*G/C,a.squality,atol=1e-10)
        close(D*K/C,1,atol=1e-10);close(a.Ctotal/C,1,atol=1e-10)
        close(N/1e9,a.N_B);close(D/1e9,a.D_B)
        return dict(max_relative_budget_error=float(np.max(np.abs(D*K/C-1))))
    check('三项成本、预算与单位复算',budget)
    def inner():
        lhs=pars['alpha']*U;rhs=pars['beta']*V*((6+a.eta*a.Lctx)*N/K)
        err=np.abs(np.log(lhs/rhs));assert_(np.max(err)<1e-8,'内层一阶方程不成立')
        return dict(max_log_root_residual=float(np.max(err)))
    check('内层N一阶条件复算',inner)
    def s_stationary():
        kap=pars['quality_kappa'];xi=a.xi.to_numpy()
        gp=np.array([Cost(r.cost,r.cost_multiplier).gp(r.Q) for r in a.itertuples()])
        grad=(1-Q0)*(-kap*xi*Q**(xi-1)/h(Q,xi)+pars['beta']*V/(U+V)*gp/K)
        gap=np.maximum(0,a.s.to_numpy()*grad-np.minimum(0,grad))
        assert_(gap.max()<=1e-6,'s方向gap过大');close(gap,a.s_gap,atol=1e-8)
        return dict(max_s_gap=float(gap.max()))
    check('质量方向一阶gap复算',s_stationary)
    def within():
        expected=(N>=.070542e9)&(N<=11.965825e9)&(D>=.134e9)&(D<=299.893e9)
        assert_(np.array_equal(expected,a.inside_B1_rectangle),'支持范围标注不一致')
        for f in ['quality_bridge_identified','transport_lambda_identified','joint_observational_validation']:
            assert_(not a[f].any() and interface[f] is False,f+'被意外改为真')
        assert_(interface['human_validation']=='pending','人工状态不同')
        return '范围与未辨识标志一致'
    check('支持范围和结论边界',within)
    def monotone():
        maxinc=max(float(np.max(np.diff(g.sort_values('log10C').Loss))) for _,g in a.groupby(['grid','cost','Lctx']))
        assert_(maxinc<=2e-6,'预算增大后最优Loss明显升高')
        assert_(a.outer_gap.max()<=1e-6+1e-10,'已存外层gap超阈值')
        return dict(max_adjacent_loss_increase=maxinc,stored_max_outer_gap=float(a.outer_gap.max()),scope='外层gap读取保存值，完整oracle须有Q1输入')
    check('预算曲线与保存的收敛诊断',monotone)
    def compare_baselines():
        vals=[]
        for name in ['finite_recipe_library_control.csv','fixed_pref_baseline.csv','no_quality_baseline.csv']:
            for r in read(name).itertuples():
                sel=a[(a.grid=='main')&(a.cost==r.cost)&(a.Lctx==2048)&np.isclose(a.budget_FLOPs,r.budget)]
                assert_(len(sel)==1,'缺少对照锚点');diff=r.Loss-sel.iloc[0].Loss
                assert_(diff>=-2e-6,'基线优于所选解');vals.append(diff)
        return dict(comparisons=len(vals),minimum_baseline_minus_best=float(min(vals)))
    check('固定配方、无提升、有限库对照',compare_baselines)
    def bounded_check():
        z=read('bounded_support_control.csv');spent=z.Ctrain+z.Cattention+z.Cquality
        assert_((spent<=z.budget*(1+1e-9)).all(),'有界控制超预算')
        close(z.budget-spent,z.unused_budget,atol=1e8)
        assert_(z.N.between(.070542e9-1,11.965825e9+1).all() and z.D.between(.134e9-1,299.893e9+1).all(),'范围外控制')
        return dict(rows=len(z),max_unused_fraction=float(z.unused_fraction.max()))
    check('范围约束控制与未使用预算',bounded_check)
    def neighbor_check():
        z=read('neighbor_feasible_audit_after.csv');d=read('neighbor_repair_diff.csv')
        assert_(not z.violation.any(),'仍有邻解更优')
        close(z.selected_Loss-z.source_feasible_Loss,z.feasible_improvement,atol=1e-10)
        if len(d):close(d.old_Loss-d.new_Loss,d.improvement,atol=1e-10)
        return dict(neighbor_rows=len(z),repair_rows=len(d),scope='核对保存的前后差值；未重跑完整邻解求解')
    check('邻预算修复记录',neighbor_check)
    def profiles():
        z=read('quality_s_profiles.csv');assert_(len(z)==len(a),'s剖面数不符')
        assert_((z.n_grid==257).all(),'s剖面点数不同')
        assert_(z.profile_improvement.max()<=1e-8,'固定p的s剖面仍更优')
        return dict(max_recorded_profile_improvement=float(z.profile_improvement.max()))
    check('257点质量剖面记录',profiles)
    def quantiles():
        summary=read('conditional_uncertainty_summary.csv');count=0
        for kind,file in [('paired_parameter','parameter_bootstrap_optima.csv'),('Q1_full_reference','reference_resample_optima.csv')]:
            x=read(file)
            for r in summary[summary.kind==kind].itertuples():
                v=x[np.isclose(x.budget_FLOPs,r.budget_FLOPs)&x.status.eq('converged')][r.metric].to_numpy()
                assert_(len(v)==r.n_valid,'有效数不一致');close(np.quantile(v,[.025,.5,.975]),[r.q025,r.median,r.q975],atol=1e-7)
                count+=1
        return dict(summary_rows_recomputed=count)
    check('参数与参考区间重算',quantiles)
    def event_counts():
        e=read('structural_events.csv');can=read('structural_event_candidates.csv');grid=read('parameter_event_local_scan.csv');status=read('parameter_event_status.csv');s=read('parameter_event_summary.csv').iloc[0]
        assert_(e.event_id.is_unique and set(e.event_id)==set(can.event_id),'事件ID不一致')
        assert_(grid.groupby('replicate').size().max()<=41,'局部跟踪超过点数限制')
        obs=status[status.status=='observed_bracket'];mid=(obs.log10C_lo+obs.log10C_hi)/2
        assert_(len(obs)==s.n_observed,'已观察事件数不符');assert_(int(status.status.eq('not_observed').sum())==s.n_not_observed,'未观察事件数不符')
        close(np.quantile(mid,[.025,.5,.975]),[s.log10C_q025,s.log10C_median,s.log10C_q975],atol=1e-10)
        refined=e[e.status.isin(['refined_quality_regime_change','refined_true_share_activation'])]
        assert_((refined.width<=1e-3).all(),'事件宽度未达判据')
        return dict(events=len(e),observed_draws=len(obs),local_grid_rows=len(grid),scope='计数与区间复算，不宣称分支已证明')
    check('结构事件与局部事件统计',event_counts)
    def scenario_check():
        s=read('sensitivity_allocations.csv');env=read('structural_scenario_envelopes.csv');reg=read('feasible_policy_regret.csv')
        assert_(len(s)==78 and len(reg)==78,'情景数量不符')
        for r in env.itertuples():
            vals=s[(s.axis==r.axis)&np.isclose(s.budget,r.budget)&s.status.eq('converged')].Loss
            close([vals.min(),vals.max(),len(vals)],[r.min,r.max,r.count])
        close((reg.policy_Loss-reg.best_scenario_Loss)/(reg.best_scenario_Loss-E),reg.relative_regret)
        assert_(reg.relative_regret.min()>=-1e-6,'负后悔值显示未选出最好候选')
        return dict(scenario_rows=len(s),minimum_regret=float(reg.relative_regret.min()))
    check('情景包络与后悔值重算',scenario_check)
    def contexts():
        x=read('C7_context_scenarios.csv');close(x.attn_over_train,.0002*x.Lctx/6)
        assert_(x.n_C7_models.sum()==45,'C7行数汇总不等于45')
        y=read('attention_critical.csv');finite=y[y.eta>0];close(finite.critical_Lctx,6/finite.eta)
        return dict(C7_summary_rows=len(x),eta_main_critical=30000,scope='从历史C7汇总复核；不等于重读原始C7')
    check('上下文成本与解析临界值',contexts)
    def paired_frozen():
        x=read('parameter_bootstrap_optima.csv')
        with np.load(c.Q2/'models/bootstrap_parameters.npz',allow_pickle=False) as z2,np.load(c.Q1/'models/fixed_hyperparameter_model_bootstrap300.npz',allow_pickle=False) as z1:
            d1={k:z1[k] for k in z1.files};d2={k:z2[k] for k in z2.files}
            idx={int(r):j for j,r in enumerate(d2['replicate'])};errs=[];ferrs=[]
            for row in x.itertuples():
                if row.status!='converged':continue
                r=int(row.replicate);j=idx[r];E0,A0,B0,alpha,beta=d2['baseline_parameters'][j];k=d2['quality_kappa'][j]
                p=np.asarray(json.loads(row.p_json));tau=float(d1['tau']);bb=d1['beta'][r].mean(1);aa=d1['a'][r].mean(1);gg=np.triu(d1['gamma'][r].mean(2),1)
                F=lambda v:float(v@bb+np.log1p(v/tau)@aa+v@gg@v)
                f,fr=F(p),F(pref);close(fr,d2['F_ref'][j],atol=1e-8)
                ferrs.extend([abs(f-row.F_A),abs(fr-row.F_ref)])
                close(p.sum(),1,atol=1e-10);close(p@qv,row.Q0,atol=1e-10)
                pred=E0+(1+k*(1-row.Q))/(1+k*(1-row.Q0))*(A0*(row.N/1e9)**(-alpha)+B0*(row.D/1e11)**(-beta)*f/fr)
                errs.append(abs(pred-row.Loss))
            assert_(max(errs)<1e-8 and max(ferrs)<1e-8,'配对抽样重算不一致')
        return dict(rows=len(errs),max_loss_error=float(max(errs)),max_F_error=float(max(ferrs)),scope='使用ZIP实际附带的300组Q1/Q2系数逐点重算；不重新优化')
    if all(p.is_file() for p in [c.Q1/'models/fixed_hyperparameter_model_bootstrap300.npz',c.Q2/'models/bootstrap_parameters.npz']):check('900条配对抽样的完整F与Loss复算',paired_frozen)
    else:skip('900条配对抽样的完整F与Loss复算','缺少原包附带的Q1/Q2 NPZ')
    def references():
        x=read('reference_resample_optima.csv');means=pd.read_csv(c.Q1/'tables/quality_reference_refit_resample20.csv').set_index('replicate');errors=[]
        for r in x.itertuples():
            row=means.loc[r.replicate];domains=['arxiv','book','c4','commoncrawl','github','stackexchange','wikipedia'];mv={d:float(row['Q_mean_'+d]) for d in domains};avg=np.mean(list(mv.values()))
            v=np.array([mv[z['quality_domain']] if z['Q_point_assumed'] is not None else avg for z in interface['quality_mapping']]);p=np.asarray(json.loads(r.p_json));q0=float(p@v)
            errors.append(abs(q0-r.Q0));close(q0+(1-q0)*r.s,r.Q)
            pred=E+h(r.Q,1)/h(q0,1)*(pars['A']*(r.N/1e9)**(-pars['alpha'])+pars['B']*(r.D/1e11)**(-pars['beta'])*r.M)
            close(pred,r.Loss,atol=1e-9)
        assert_(max(errors)<1e-9,'参考重抽Q0错误')
        return dict(rows=len(x),max_Q0_error=float(max(errors)),scope='实际20次参考表核对Q0；名义F仍取结果中的保存值')
    if (c.Q1/'tables/quality_reference_refit_resample20.csv').is_file():check('60条参考重抽结果复算',references)
    else:skip('60条参考重抽结果复算','缺少20次参考表')
    if (c.Q1/'models/q2_named_interface.json').is_file() and (c.Q1/'intermediate/paired_train_1m.parquet').is_file() and importlib.util.find_spec('pyarrow'):
        def full_nominal():
            from .bridge import Bridge
            bb=Bridge();values=np.array([bb.F(p) for p in pmat]);close(values,a.F_A,atol=1e-9)
            maxe=0.
            for i,row in enumerate(a.itertuples()):
                z=wit[wit.run_id==row.run_id];pp=z.weight.to_numpy()@bb.P[z.atom_row_0based.to_numpy(int)];maxe=max(maxe,float(np.max(np.abs(pp-pmat[i]))))
            assert_(maxe<1e-9,'凸包证书重建失败')
            return dict(max_certificate_error=maxe,nominal_F_rows=len(values))
        check('名义F_A与实际512配方证书',full_nominal)
    else:skip('名义F_A与实际512配方证书','缺完整Q1命名模型、原512配方或PyArrow；不能从摘要推造')
    if importlib.util.find_spec('pyarrow'):
        def parquet():
            for n in ['parameter_bootstrap_optima','reference_resample_optima']:
                csv=read(n+'.csv');p=pd.read_parquet(base/'intermediate'/f'{n}.parquet')
                close(csv[['N','D','Q','Q0','Loss']],p[['N','D','Q','Q0','Loss']])
            return '两组CSV/Parquet核心数值一致'
        check('正式Parquet读取和一致性',parquet)
    else:skip('正式Parquet读取和一致性','当前解释器未安装PyArrow；未用替代解析器冒充正式读写验收')
    def raw_identity():
        from .preflight import inspect,failures
        rr=inspect('audit');bad=failures(rr)
        assert_(not bad,'缺失或历史哈希不符的输入：'+str([r.get('path',r.get('name')) for r in bad]))
        return '当前完整核心输入及历史身份已核对'
    missing=[str(p) for p in c.core_inputs() if not p.is_file()]
    if missing:skip('完整原始/冻结输入身份',dict(missing_core_count=len(missing),missing=missing))
    else:check('完整原始/冻结输入身份',raw_identity)
    summary={k:sum(r['status']==k for r in records) for k in ['passed','failed','skipped']}
    result=dict(**summary,checks=records,source_directory=str(base),claim='只验证记录中明确写出的内容，不证明全局最优或真实训练效度')
    c.save_json(dest/'audit/refactor_result_checks.json',result)
    lines=['# 保存结果独立验算','',f"通过 {summary['passed']} 项；失败 {summary['failed']} 项；跳过 {summary['skipped']} 项。",'',result['claim'],'', '| 检查 | 状态 | 细节 |','|---|---|---|']
    for r in records:lines.append('| '+r['check']+' | '+r['status']+' | '+str(r['detail']).replace('|',' / ')+' |')
    p=dest/'audit/refactor_result_checks.md';p.parent.mkdir(parents=True,exist_ok=True);p.write_text('\n'.join(lines)+'\n',encoding='utf8')
    print(f"检查通过 {summary['passed']}；失败 {summary['failed']}；跳过 {summary['skipped']}")
    return result
