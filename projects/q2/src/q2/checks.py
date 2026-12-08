"""直接核对保存结果的公式、数量和字段；跳过项明确记录，不伪装通过。"""
from __future__ import annotations
import json
import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
from .baseline_model import Baseline
from .common import write_json


def check_saved_results(root: Path):
    root=Path(root);rows=[]
    def run(name,fn):
        try:
            info=fn();rows.append({'check':name,'status':'passed','detail':info or '一致'})
        except Exception as exc:rows.append({'check':name,'status':'failed','detail':str(exc)})
    def skip(name,why):rows.append({'check':name,'status':'skipped','detail':why})
    def j(name):return json.loads((root/name).read_text(encoding='utf8'))
    def c(name):return pd.read_csv(root/'tables'/name)
    def near(a,b,atol=1e-9):
        np.testing.assert_allclose(np.asarray(a,float),np.asarray(b,float),atol=atol,rtol=1e-8,equal_nan=True)
    base=Baseline(**j('models/baseline_parameters.json')['parameters']);k=float(j('models/quality_parameters.json')['quality_kappa'])
    spec=j('models/q3_named_interface.json');pref=np.array(spec['Q1_model']['pref'],float)
    names=spec['Q1_model']['input_domains']
    def params():
        for key,value in base.__dict__.items():near(value,spec['parameters'][key])
        near(k,spec['parameters']['quality_kappa']);near(pref.sum(),1)
        if len(names)!=17 or len(set(names))!=17:raise AssertionError('不是17个唯一领域')
        return '基线、质量参数与Q3接口一致；配比闭合。'
    run('参数文件和Q3接口',params)
    def boot_quantiles():
        data=c('bootstrap_replicates.csv');summ=c('parameter_estimates.csv').set_index('parameter')
        mapping={'M_other':'M_other','F_ref':'F_ref','joint_loss_pref':'joint_loss_pref','joint_loss_other':'joint_loss_other'}
        for name in summ.index:
            if name in data:
                near(summ.loc[name,'ci_low'],data[name].quantile(.025));near(summ.loc[name,'ci_high'],data[name].quantile(.975))
                near(summ.loc[name,'bootstrap_mean'],data[name].mean())
        status=j('models/bootstrap_status.json')
        if len(data)!=status['valid']:raise AssertionError('有效重抽样数量与status不一致')
        with np.load(root/'models/bootstrap_parameters.npz',allow_pickle=False) as z:
            near(z['baseline_parameters'],data[['E','A','B','alpha','beta']]);near(z['quality_kappa'],data.quality_kappa)
        return f'{len(data)}次保存抽样的参数、区间、CSV/NPZ一致。'
    run('重抽样区间由保存抽样重算',boot_quantiles)
    def bridge_grid():
        x=c('bridge_scenario_grid.csv');u,v=base.terms(x.N_params,x.D_tokens)
        h=lambda q:1+k*(1-q)
        expected=base.E+h(x.Q_A.to_numpy()**x.xi)/h(x.Q0_recipe.to_numpy()**x.xi)*(u+v*(x.F_recipe/x.F_ref)**x.transport_lambda)
        near(expected,x.predicted_loss)
        return f'{len(x)}个桥接情景由保存参数和F值重新计算一致；不验证缺失的完整Q1系数。'
    run('桥接情景公式',bridge_grid)
    def mapped_q0():
        m=c('bridge_mapping_scenarios.csv').set_index('domain').reindex(names)
        if m.neutral_scenario_value.isna().any():raise AssertionError('Q0映射缺失')
        return float(pref@m.neutral_scenario_value.to_numpy())
    def derivatives():
        x=c('marginal_effects.csv');q0=mapped_q0();N=x.N_B.to_numpy()*1e9;D=x.D_B.to_numpy()*1e9;q=x.Q_A.to_numpy()
        u,v=base.terms(N,D);h0=1+k*(1-q0);r=(1+k*(1-q))/h0;L=base.E+r*(u+v)
        near(x.loss,L);near(x.dL_dN,-r*base.alpha*u/N);near(x.dL_dD,-r*base.beta*v/D);near(x.dL_dQ,-k*(u+v)/h0)
        for variable,value in [('N',N),('D',D),('Q',q)]:near(x['elasticity_'+variable],-x['dL_d'+variable]*value/x.loss)
        return f'{len(x)}个参考配比点的Loss、原单位导数、降低弹性一致。'
    run('边际与弹性公式',derivatives)
    def equivalence():
        x=c('quality_size_equivalence.csv');x=x[x.recipe.eq('p_ref')]
        u,v=base.terms(x.N_B.to_numpy()*1e9,x.D_B.to_numpy()*1e9)
        t=(1+k*(1-x.Q_A-x.delta))/(1+k*(1-x.Q_A));b=t-(1-t)*v/u
        near(x.t,t);near(x.b,b)
        finite=b>1e-12;near(x.loc[finite,'N_eq_over_N'],b[finite]**(-1/base.alpha))
        return f'{len(x)}个参考配比等价规模结果一致；其他配方需要完整Q1系数才能独立重算。'
    run('参考配比质量—规模等价',equivalence)
    def one_se():
        x=c('quality_one_se_selection.csv').set_index('mode');best=x['mean'].idxmin();cut=x.loc[best,'mean']+x.loc[best,'se']
        if not np.array_equal(x['mean'].le(cut).to_numpy(),x.within_best_one_se.to_numpy(bool)):raise AssertionError('one-SE标记不匹配')
        if not bool(x.loc['shared','selected_main']):raise AssertionError('主结构标记不是shared')
        return '范围标记计算一致；shared是预设主结构，不是自动选择。'
    run('质量模型一标准误检查',one_se)
    def support():
        x=c('domain_substitution.csv')
        if x.loc[x.support_n.eq(0),'mean_loss_change'].notna().any():raise AssertionError('无支持结果未保留NA')
        if (x.support_n<0).any():raise AssertionError('支持数量为负')
        z=c('domain_complementarity.csv')
        if z.loc[~z.all_corners_in_hull.astype(bool),'supported_effect'].notna().any():raise AssertionError('四角越界仍标记支持效应')
        near(z.loc[z.all_corners_in_hull,'supported_effect'],z.loc[z.all_corners_in_hull,'four_corner_interaction'])
        return '无支持方向和越界四角保留NA；此项不重新求解凸包。'
    run('支持范围与NA口径',support)
    def large():
        x=c('B9_B10_estimate_consistency.csv');yp=base.predict_reference(x.N_params_B_B10.to_numpy()*1e9,x.D_tokens_B_B10.to_numpy()*1e9)
        near(yp,x.predicted_loss);near(x.residual,yp-x.val_loss)
        return f'{len(x)}条B10估算比较的公式和残差一致；不代表真实大模型验证。'
    run('B10估算预测公式',large)
    if importlib.util.find_spec('pyarrow'):
        def sources():
            x=pd.read_parquet(root/'intermediate/source_predictions.parquet');n=x.N_params_B.to_numpy()*1e9;d=x.D_tokens_B.to_numpy()*1e9
            u,v=base.terms(n,d);p=base.E+u+v;mask=x.api.eq('predict_native_quality').to_numpy();q=x.Q_score.to_numpy(float)
            p[mask]=base.E+(u[mask]+v[mask])*(1+k*(1-q[mask]));near(p,x.predicted_loss)
            return f'{len(x)}条来源预测逐行核对一致。'
        run('Parquet逐来源预测重算',sources)
    else:skip('Parquet逐来源预测重算','当前环境缺少PyArrow；没有换用假Parquet格式。')
    from . import runtime as rt
    from .constants import Q1_CORE
    if importlib.util.find_spec('pyarrow') and all((rt.Q1/n).is_file() for n in Q1_CORE):
        def q1_check():
            from .bridge_model import Q1Bridge
            from .hull import hull_membership
            bridge=Q1Bridge()
            near(bridge.F(bridge.pref),spec['Q1_model']['F_A_pref'])
            if bridge.names!=names:raise AssertionError('Q1输入域顺序与接口不同')
            if not hull_membership(bridge.pref,bridge.train_p)['in_hull']:raise AssertionError('参考配比不在训练凸包')
            return '核对完整Q1系数的F_ref、名称顺序及参考点凸包；其他端点由05运行并保存。'
        run('外部Q1接口与参考配比',q1_check)
    else:
        skip('外部Q1接口与参考配比','缺少完整Q1-v2.1核心文件或PyArrow；不从Q2摘要反造完整系数。')
    result={'passed':sum(r['status']=='passed' for r in rows),'failed':sum(r['status']=='failed' for r in rows),'skipped':sum(r['status']=='skipped' for r in rows),'checks':rows,
            'scope':'保存结果一致性检查；不是原始B/Q1全流程复现，不把历史10项测试当成本次测试。'}
    write_json(root/'audit/refactor_result_checks.json',result)
    text='# 已保存结果一致性检查\n\n'+result['scope']+'\n\n'+f"通过 {result['passed']} 项，失败 {result['failed']} 项，跳过 {result['skipped']} 项。\n\n"
    text+='| 检查 | 状态 | 说明 |\n| --- | --- | --- |\n'+'\n'.join(f"| {r['check']} | {r['status']} | {r['detail'].replace('|','/')} |" for r in rows)+'\n'
    (root/'audit/refactor_result_checks.md').write_text(text,encoding='utf8')
    return result
