"""Independent consistency checks using saved tables; raw-input verification is separate."""
from __future__ import annotations
from pathlib import Path
import json
import platform
import importlib.metadata
import hashlib
import numpy as np
import pandas as pd
from scipy.special import expit

SIX=['IFEval','BBH','MATH Lvl 5','GPQA','MUSR','MMLU-PRO']

def verify_results(root: Path, *, refit: bool=True) -> dict:
    root=Path(root)
    checks=[];frames={}
    def csv(name):
        if name not in frames: frames[name]=pd.read_csv(root/name)
        return frames[name].copy()
    def obj(name):return json.loads((root/name).read_text(encoding='utf-8'))
    def require(condition,message):
        if not bool(condition):raise AssertionError(message)
    def close(a,b,message,atol=1e-9,rtol=1e-9):
        require(np.allclose(np.asarray(a,float),np.asarray(b,float),atol=atol,rtol=rtol,equal_nan=True),message)
    def perform(name,function):
        try:
            detail=function()
            checks.append(dict(name=name,status='passed',detail=detail if detail is not None else 'checked'))
        except Exception as exc:
            checks.append(dict(name=name,status='failed',detail=f'{type(exc).__name__}: {exc}'))

    def c1_mean():
        raw=csv('audit/C1_raw_scored.csv');can=csv('tables/C1_canonical_models.csv')
        complete=raw[SIX].notna().all(axis=1)
        close(raw.loc[complete,SIX].mean(axis=1),raw.loc[complete,'S_mean6'],'六任务均值不一致')
        close(raw.loc[complete,'S_mean6'],raw.loc[complete,'Average ⬆️'],'published Average 不一致')
        require(raw.loc[~complete,'S_mean6'].isna().all(),'缺任务时不可填均值')
        require(len(raw)==4576 and len(can)==4497 and can.Model_trim.is_unique,'C1 数量或唯一性错误')
        expect=raw.assign(submit=pd.to_datetime(raw.submit)).sort_values(['Model_trim','submit','source_row_0based'],kind='stable',na_position='first').drop_duplicates('Model_trim',keep='last')
        require(set(expect.source_row_0based)==set(can.source_row_0based),'latest canonical 与缓存不一致')
        return dict(raw=len(raw),canonical=len(can),removed=len(raw)-len(can))
    perform('C1 六任务分数与精确去重',c1_mean)

    def c3_compatibility():
        overlap=csv('audit/C3_C1_leaderboard_overlap.csv')
        historical=csv('audit/C3_historical_compatibility.csv')
        cells=csv('audit/C3_C1_historical_task_comparison.csv')
        require(len(overlap)==4573 and len(historical)==26 and len(cells)==26*6,
                'C3/C1 逐项兼容性覆盖不完整')
        require(set(overlap.measurement_status).issubset({'compatible','incompatible','unknown'}),
                'C3 榜单测度三态标记错误')
        require(set(cells.status).issubset({'compatible','incompatible','unknown'}),
                'C3 历史任务三态标记错误')
        require(cells.groupby('c3_source_row_0based').task.nunique().eq(6).all(),
                'Historical 记录未逐项检查六任务')
        require(historical.quarantine.eq(True).all() and historical.isolation_reason.notna().all(),
                '不可证明兼容的 Historical 记录未隔离或缺原因')
        compatible=overlap[overlap.measurement_status.eq('compatible')]
        require(compatible.max_abs_six_task_delta.le(1e-8).all(),
                '标为兼容的 C3/C1 榜单任务分数不一致')
        return dict(leaderboard_overlap=len(overlap),historical_rows=len(historical),
                    historical_task_cells=len(cells),
                    task_incompatible=int(cells.status.eq('incompatible').sum()),
                    task_unknown=int(cells.status.eq('unknown').sum()))
    perform('C3 与 C1 测度兼容性和历史隔离',c3_compatibility)

    def main_population():
        cross=csv('tables/approved_nd_verified.csv');train=csv('tables/evolution_training45.csv')
        require(len(cross)==49 and int(cross.eligible_main.sum())==45,'49/45 审核关系错误')
        require(len(train)==45 and train.family.nunique()==15,'主样本不再是45/15')
        require(set(train.Model_lb)==set(cross.loc[cross.eligible_main,'Model_lb']),'训练身份与审核身份错位')
        require(train.N_input.gt(0).all() and train.D_cumulative.gt(0).all(),'规模输入必须为正')
        from .scaling import frozen_parameters,scale_coordinate
        pars=frozen_parameters()
        close(train.x,scale_coordinate(train.N_input,train.D_cumulative,pars),'对数可约 Loss 坐标不一致')
        close(train.L_scale,pars['E']+np.exp(-train.x),'纯规模参考 Loss 与 x 不一致')
        require(len(csv('audit/C3_historical_quarantine.csv'))==26,'历史隔离26条缺失')
        return dict(training_models=45,families=15,upstream_Q2_scale_not_independently_recomputed=True)
    perform('主样本身份、单位与隔离关系',main_population)

    def bridge():
        d=csv('tables/C6_high_bridge_LOO.csv');fits=csv('tables/C6_high_bridge_fits.csv');meta=obj('models/C6_empirical_high_bridge.json')
        for r in fits.itertuples():
            group=d[d.target.eq(r.target)]
            require(len(group)==7,'High 留一不是7行')
            close(np.sqrt(np.mean((group.loo_prediction-group.observed_score)**2)),r.LOO_RMSE,'High RMSE不一致')
            close(np.sqrt(np.mean((group.constant_loo_prediction-group.observed_score)**2)),r.constant_LOO_RMSE,'常数RMSE不一致')
        if 'empirical_macro_predictive_support' in meta:
            require(bool(meta['empirical_macro_predictive_support']) ==
                    bool(meta['macro_LOO_RMSE'] < meta['constant_LOO_RMSE']),
                    'High 支持标记与实际留一表现不一致')
        return dict(bridge_rmse=meta['macro_LOO_RMSE'],constant_rmse=meta['constant_LOO_RMSE'])
    perform('High 留一指标与常数对照',bridge)

    def lofo_metrics():
        d=csv('tables/evolution_LOFO_predictions.csv');summary=csv('tables/evolution_LOFO_summary.csv')
        train=csv('tables/evolution_training45.csv')
        for r in summary.itertuples():
            g=d[d.model.eq(r.model)];error=g.predicted-g.observed
            close(error,g.error,'留一家族残差方向错误')
            close(np.abs(error).mean(),r.MAE,'留一家族MAE错误')
            close(np.sqrt(np.mean(error**2)),r.RMSE,'留一家族RMSE错误')
            require(set(g.Model_lb)==set(train.Model_lb),'有模型漏评或重复')
            require(g.n_train_groups.eq(train.family.nunique()-1).all(),'留一家族训练组数错误')
        releases=csv('tables/evolution_release_predictions.csv')
        require((pd.to_datetime(releases.release)>pd.to_datetime(releases.cutoff)).all(),'发布批次检验混入过去标签')
        return dict(prediction_rows=len(d),release_rows=len(releases))
    perform('演进模型保存误差与留出日期',lofo_metrics)

    def origins():
        back=csv('tables/frontier_pseudo_hindcast.csv')
        calibration=csv('tables/frontier_record_calibration.csv')
        require((pd.to_datetime(back.origin)<pd.to_datetime(back.target)).all(),'回测起点不早于目标')
        require((pd.to_datetime(calibration.origin)<=pd.Timestamp('2025-03-13')).all(),'纪录校准使用未来起点')
        evaluated=back[back.status.eq('pseudo_hindcast_submission_proxy')]
        require(len(evaluated)>0,'没有成熟的纪录回测窗口')
        close(evaluated.forecast_calibrated-evaluated.actual_record,
              evaluated.calibrated_error,'校准纪录误差列不一致')
        close(evaluated.forecast_structural-evaluated.actual_record,
              evaluated.structural_error,'结构纪录误差列不一致')
        close(evaluated.forecast_persistence-evaluated.actual_record,
              evaluated.persistence_error,'纪录持平误差列不一致')
        for row in calibration.itertuples():
            require(row.w in (0.,.25,.5,.75,1.),'纪录校准权重不在固定候选集合')
            if row.n_independent_mature_3m<3:
                require(row.w==0. and row.calibration_status=='frontier_calibration_insufficient',
                        '成熟独立窗口不足时没有冻结纪录')
            origins=[x for x in str(row.selected_origins).split('|') if x and x!='nan']
            require(len(origins)==row.n_independent_mature_3m,'校准窗口清单与计数不一致')
            selected=back[back.population.eq(row.population)&back.months.eq(3)&back.origin.isin(origins)]
            require(len(selected)==len(origins),'校准窗口找不到唯一回测行')
            require((pd.to_datetime(selected.target)<=pd.Timestamp(row.origin)).all(),
                    '纪录校准使用了尚未成熟的目标')
            chronological=selected.sort_values('origin')
            if len(chronological)>1:
                require((pd.to_datetime(chronological.target.iloc[:-1]).to_numpy()<=
                         pd.to_datetime(chronological.origin.iloc[1:]).to_numpy()).all(),
                        '独立校准窗口发生重叠')
        return dict(total_windows=len(back),evaluated=len(evaluated),
                    calibrated_MAE=float(evaluated.calibrated_error.abs().mean()),
                    persistence_MAE=float(evaluated.persistence_error.abs().mean()))
    perform('成熟纪录回测与无泄漏校准',origins)

    def shapley():
        point=obj('models/shapley_decomposition.json');draw=csv('tables/shapley_bootstrap_draws.csv')
        require(len(draw)==500 and draw.replicate.is_unique and draw.status.eq('success').all(),'500次贡献重抽不完整')
        close(point['scale_points']+point['non_scale_time_association_points'],point['modeled_change_points'],'主点贡献不守恒')
        close(draw.scale_points+draw.non_scale_time_association_points,draw.modeled_change_points,'抽样贡献不守恒')
        close(draw.observed_change_points-draw.modeled_change_points,draw.observed_minus_modeled_residual,'剩余差异不一致')
        small=draw.modeled_change_points.abs()<.5
        require(draw.loc[small,['scale_fraction','time_fraction']].isna().all().all(),'小分母未置NA')
        close(draw.loc[~small,'scale_fraction'],draw.loc[~small,'scale_points']/draw.loc[~small,'modeled_change_points'],'贡献份额错误')
        intervals=csv('tables/shapley_conditional_intervals.csv')
        for r in intervals.itertuples():
            close(draw[r.component].quantile([.025,.5,.975]),[r.p025,r.median,r.p975],'贡献分位数错误')
        return dict(draws=len(draw),negative_scale=int((draw.scale_points<0).sum()),negative_time=int((draw.non_scale_time_association_points<0).sum()))
    perform('Shapley 守恒、份额和500次分位数',shapley)

    def replay_plan():
        plan=csv('intermediate/shapley_replayed_block_sampling_plan.csv')
        f=plan[plan.kind.eq('family')]
        n_groups=csv('tables/evolution_training45.csv').family.nunique()
        require(f.groupby('replicate').instance_id.nunique().eq(n_groups).all(),'抽样家族实例被错误去重')
        require((f.groupby('replicate').original_group.nunique()<n_groups).any(),'未保留放回抽样特征')
        pars=csv('tables/uncertainty_replicate_parameters.csv')
        require(pars.replicate.is_unique and set(pars.replicate)==set(range(500)),'500次参数抽样编号不完整')
        require(pars.upstream_replicate.between(0,299).all(),'Q2/Q3上游编号越界')
        q3=csv('tables/uncertainty_Q3_paired_draws.csv')
        require(q3.replicate.nunique()==500,'Q3配对编号缺失')
        paired=q3.merge(pars[['replicate','upstream_replicate']],on='replicate',suffixes=('_q3','_q2'),validate='many_to_one')
        require((paired.upstream_replicate_q3==paired.upstream_replicate_q2).all(),'Q2/Q3上游编号未配对')
        return dict(saved_plans_checked=True,upstream_original_draws_used_in_this_check=False,
                    note='仅核对保存的抽样计划与编号，不声称重放上游原始抽样')
    perform('抽样实例与上游编号对应关系',replay_plan)

    def anchors_and_population():
        raw=csv('audit/C1_raw_scored.csv');can=csv('tables/C1_canonical_models.csv')
        raw['submit']=pd.to_datetime(raw.submit)
        raw['C4_open_verified']=raw.Model_trim.map(can.set_index('Model_trim').C4_open_verified)
        from .settings import OPEN_LICENSES,STRICT_LICENSES,T0
        license=raw.license_normalized.fillna('').astype(str).str.strip().str.lower()
        yes=license.isin(OPEN_LICENSES);conflict=yes & raw.C4_open_verified.eq('No')
        raw['open_main']=(yes|raw.C4_open_verified.eq('Yes'))&~conflict
        raw['open_strict']=license.isin(STRICT_LICENSES)&~conflict
        raw['open_wide_unknown']=(raw.open_main|license.isin(['','other','unknown']))&~conflict
        eligible=raw[raw.submit.notna()&raw.submit.le(T0)].sort_values(['Model_trim','submit','source_row_0based'],kind='stable').drop_duplicates('Model_trim',keep='last')
        anchors=csv('tables/observed_record_anchors.csv')
        for r in anchors.itertuples():
            types=['pretrained'] if r.population=='pretrained' else ['chat','finetuned']
            g=eligible[eligible[r.open_rule]&eligible.type_class.isin(types)&eligible.S_mean6.notna()]
            require(len(g)==r.n_eligible,'record群体数量不一致')
            close(g.S_mean6.max(),r.S0,'record分数不一致')
        counts=csv('tables/R3_type_population_counts.csv')
        union=counts[counts.population.eq('chat_finetuned')&counts.definition.eq('all_canonical_no_open_or_date_filter')].iloc[0]
        require(union.n==int(can.type_class.isin(['chat','finetuned']).sum()),'chat/finetuned未取并集')
        return {f"{r.population}_{r.open_rule}":int(r.n_eligible) for r in anchors.itertuples()}
    perform('开放范围、空许可和后训练类型并集',anchors_and_population)

    def c4_n():
        sources=csv('tables/R3_C4_N_field_sources.csv');cross=csv('tables/approved_nd_verified.csv')
        m=sources.merge(cross[['Model_lb','C4_N_raw']],on='Model_lb',validate='one_to_one')
        close(m.C4_N_raw_original_parameters,m.C4_N_raw,'C4 N字段未正确读取')
        require((~np.isclose(m.C4_N_raw_original_parameters,m.C1_N_B*1e9)).any(),'替代N仍误用C1字段')
        train=csv('tables/evolution_training45.csv').merge(sources[['Model_lb','main_N_original_parameters']],on='Model_lb',validate='one_to_one')
        close(train.N_input,train.main_N_original_parameters,'敏感性改写了主N')
        return dict(verified_rows=len(m))
    perform('C4 参数字段来源与主输入保持',c4_n)

    def parameter_intervals():
        d=csv('tables/forecast_parameter_draws_v1_2.csv');p=csv('tables/forecast_parameter_intervals_v1_2.csv')
        require(d.replicate.nunique()==500 and len(p)==8,'500次参数预测行数错误')
        require((d.monthly_cumulative_record+1e-10>=d.endpoint_max_only).all(),'record低于末端最大值')
        require(d.upstream_replicate.between(0,299).all(),'上游编号越界')
        pars=csv('tables/uncertainty_replicate_parameters.csv')
        paired=d.merge(pars[['replicate','upstream_replicate']],on='replicate',suffixes=('_forecast','_parameter'),validate='many_to_one')
        require((paired.upstream_replicate_forecast==paired.upstream_replicate_parameter).all(),'月网格上游编号错位')
        require(not d.duplicated(['replicate','population','label']).any(),'参数预测重复')
        for r in p.itertuples():
            g=d[d.population.eq(r.population)&d.label.eq(r.label)]
            require(len(g)==500,'每个目标没有500次有效抽样')
            close(g.monthly_cumulative_record.quantile([.025,.5,.975]),[r.p025,r.median,r.p975],'参数分位数错误')
        return dict(draws=len(d),interval_rows=len(p))
    perform('月网格record与参数分位数',parameter_intervals)

    def scenario_envelopes():
        forecasts=csv('tables/sensitivity_propagated_forecasts.csv');envelopes=csv('tables/structural_same_metric_envelopes_v1_2.csv')
        contrib=csv('tables/sensitivity_propagated_contributions.csv')
        require(len(forecasts)>0 and len(contrib)>0,'敏感性结果缺失')
        require(set(forecasts.metric)=={'six_task'},'六任务包络混入其他指标')
        for r in envelopes.itertuples():
            g=forecasts[forecasts.population.eq(r.population)&forecasts.label.eq(r.label)]
            close([g.record_frontier.min(),g.record_frontier.max()],[r.low,r.high],'结构包络未取对应场景端点')
            if g.structural_record_frontier.notna().any():
                close([g.structural_record_frontier.min(),g.structural_record_frontier.max()],
                      [r.structural_potential_low,r.structural_potential_high],
                      '未校准结构潜力包络不一致')
            require(len(g)==r.scenario_count,'场景个数错误')
        close(contrib.scale_points+contrib.non_scale_time_association_points,contrib.modeled_change_points,'情景贡献不守恒')
        return dict(six_task_scenarios=len(contrib),forecast_rows=len(forecasts))
    perform('单因素传播与同尺度结构包络',scenario_envelopes)

    def five_tasks():
        a=csv('tables/task_definition_record_anchors.csv');f=csv('tables/task_definition_forecasts.csv')
        require(len(a)==12 and len(f)==48,'五任务锚点或预测缺失')
        require(set(f.metric)=={'five_task_leave_one_out'},'五任务定义错误')
        for r in a.itertuples():
            tasks=[t for t in SIX if t!=r.omitted_task]
            require(r.metric_tasks=='|'.join(tasks),'任务列表与省略任务不匹配')
            subset=f[f.population.eq(r.population)&f.omitted_task.eq(r.omitted_task)]
            close(subset.S0,r.S0,'五任务系数与锚点错位')
        return dict(anchors=12,forecasts=48,separate_from_six_task=True)
    perform('五任务敏感性与六任务结果分离',five_tasks)

    def date_and_support():
        t=csv('tables/frontier_target_dates.csv');g=csv('tables/frontier_scenario_curves.csv')
        from .frontier import TARGETS
        from .settings import T0
        require(not t.empty,'目标日场景缺失')
        for label,date in TARGETS:
            subset=t[t.label.eq(label)]
            require(set(subset.target_date)=={str(date.date())},'目标日期被改动')
            close(subset.h_years,(date-T0).days/365.25,'外推起点不是2025-03-13')
        for _,group in g.groupby(['population','rhoC','tau','compute_conversion']):
            group=group.sort_values('h_years')
            require(group.record_frontier.ge(group.S0-1e-10).all(),'record低于当前最高纪录')
            require(group.record_frontier.diff().dropna().ge(-1e-10).all(),'record曲线不单调')
        q=csv('tables/Q3_main_anchor_bridge.csv')
        require(q.loc[~q.high_support,'score_high_supported'].isna().all(),'Q3范围外经验分数没有保留NA')
        return dict(target_dates=[str(date.date()) for _,date in TARGETS],Q3_outside_High=int((~q.high_support).sum()))
    perform('目标日期、历史最高值和High支持范围',date_and_support)

    def q3_conditional_mapping():
        q=csv('tables/Q3_loss_to_score.csv')
        model=obj('models/evolution_main.json')
        from .scaling import frozen_parameters
        floor=frozen_parameters()['E']
        require((q.Loss>floor).all() and (q.reference_loss_same_ND_scale_only>floor).all(),
                'Q3 或同 N,D 参考 Loss 不高于不可约下限')
        latent=model['a']-model['b']*np.log(q.Loss-floor)+model['gamma']*q.conditional_t_eval
        reference_latent=(model['a']-model['b']*np.log(q.reference_loss_same_ND_scale_only-floor)
                          +model['gamma']*q.conditional_t_eval)
        close(q.score_conditional_reference,100*expit(latent),
              'Q3 条件绝对分数不符合对数可约 Loss 映射')
        close(q.score_reference_scale_only,100*expit(reference_latent),
              'Q3 同 N,D 纯规模参考分数不一致')
        close(q.score_conditional_reference-q.score_reference_scale_only,
              q.score_increment,'Q3 同条件增分不一致')
        require(q.loc[~q.high_support,'score_high_supported'].isna().all(),
                'High 经验支持外给出桥接分数')
        require(q.quality_recipe_transfer_assumed.eq(True).all(),
                'Q3 质量/配比迁移假设未标记')
        return dict(configurations=len(q),empirical_supported=int(q.high_support.sum()),
                    conditional_transfer_assumption_explicit=True)
    perform('Q3 同条件增分和经验支持边界',q3_conditional_mapping)

    def c8_reaggregate():
        long=csv('tables/C8_task_long.csv');saved=csv('tables/C8_reaggregated.csv')
        good=long.raw_value.notna() & long.n_effective.notna() & long.n_effective.gt(0)
        use=long.loc[good].copy();use['weighted']=use.raw_value*use.n_effective
        keys=['folder','file','family']
        recomputed=use.groupby(keys).agg(count=('raw_value','size'),macro_calc=('raw_value','mean'),weighted=('weighted','sum'),samples=('n_effective','sum')).reset_index()
        recomputed['micro_calc']=recomputed.weighted/recomputed.samples
        m=saved[saved.complete.eq(True)].merge(recomputed,on=keys,validate='one_to_one')
        require(len(m)==int(saved.complete.sum()),'完整任务组连接缺失')
        close(m.macro,m.macro_calc,'C8宏平均不一致')
        close(m.micro,m.micro_calc,'C8按样本数加权平均不一致')
        comparable=m.raw_group.notna()
        close(m.loc[comparable,'micro'],m.loc[comparable,'raw_group'],'C8重建与可见raw group不一致',atol=1e-8)
        require(len(csv('tables/C8_BBH24_cohort_contrast.csv'))==24,'BBH24表缺行')
        return dict(leaf_rows=len(long),complete_groups=len(m),comparable_raw_groups=int(comparable.sum()),missing_raw_groups=int((~comparable).sum()),raw_JSON_not_reread=True)
    perform('C8 从缓存叶任务重新聚合',c8_reaggregate)

    def c8_standardized_year():
        d=csv('tables/C8_BBH24_standardized_year.csv')
        require(len(d)==24 and d.task.is_unique,'BBH24 标准化年度任务不完整')
        require(d.time_axis.eq('C2_Epoch_AI_Publication_Date').all(),
                'BBH 年度标准化未使用可核验发布时间')
        require(d.reference_stratum_weights.nunique()==1,
                '2023/2024 未使用固定的共同分层权重')
        weights=json.loads(d.reference_stratum_weights.iloc[0])
        require(len(weights)==int(d.n_common_strata.iloc[0]),'共同分层数量不一致')
        require(len(weights)>0 and np.isclose(sum(weights.values()),1.),
                '共同分层权重未归一化')
        for year in (2023,2024):
            close(d[f'coverage_{year}'],d[f'n_{year}_common']/d[f'n_{year}_eligible'],
                  'BBH 年度共同支持覆盖率错误')
        supported=d.status.eq('descriptive_common_support_standardized')
        close(d.loc[supported,'standardized_mean_2024']-
              d.loc[supported,'standardized_mean_2023'],
              d.loc[supported,'standardized_difference_2024_minus_2023'],
              'BBH 标准化年度差异错误')
        require(d.loc[~supported,'standardized_difference_2024_minus_2023'].isna().all(),
                '共同分层不足时伪造了年度差异')
        return dict(tasks=len(d),supported=int(supported.sum()),
                    common_type_size_strata=len(weights),
                    coverage_2023=float(d.coverage_2023.iloc[0]),
                    coverage_2024=float(d.coverage_2024.iloc[0]))
    perform('BBH24 模型类型和参数规模共同支持标准化',c8_standardized_year)

    def uncertainty_names():
        a=csv('tables/forecast_parameter_intervals_v1_2.csv');b=csv('tables/forecast_record_error_bands.csv');c=csv('tables/structural_same_metric_envelopes_v1_2.csv')
        require(len(a)==len(b)==len(c)==8,'三类不确定性行数错误')
        kinds=[a.uncertainty_kind.iloc[0],b.uncertainty_kind.iloc[0],c.uncertainty_kind.iloc[0]]
        require(len(set(kinds))==3,'三类区间标签混同')
        valid=b.band_low.notna()&b.band_high.notna()
        require((b.loc[valid,'band_low']>=b.loc[valid,'S0']-1e-10).all() and b.loc[valid,'band_high'].le(100).all(),'误差带支持约束错误')
        return dict(kinds=kinds,future_coverage_guaranteed=False)
    perform('三类不确定性的口径和支持约束',uncertainty_names)

    if refit:
        def refit_evolution():
            from .evolution_fit import fit_model
            tr=csv('tables/evolution_training45.csv');expected=obj('models/evolution_main.json')
            fit=fit_model(tr);actual=np.asarray(fit['coefficients']);saved=np.array([expected['a'],expected['b'],expected['gamma']])
            close(actual,saved,'已保存x上的主模型重拟合不同',atol=2e-6,rtol=2e-6)
            return dict(max_coefficient_difference=float(np.abs(actual-saved).max()),input='cached_evolution_training45_x_t_S_only',upstream_reference_loss_recomputed=False)
        perform('缓存主样本上的演进主模型重拟合',refit_evolution)
        def refit_bridge():
            from .bridge import fit_local
            high=csv('tables/C6_named_join.csv');high=high[high.Loss_Comparability.str.startswith('High')]
            fits=csv('tables/C6_high_bridge_fits.csv').set_index('target');diffs=[]
            for target in fits.index:
                coeff=fit_local(high.Val_Loss,high[target]);saved=fits.loc[target,['a','b']].to_numpy(float)
                close(coeff,saved,'High局部系数重拟合不同',atol=2e-6,rtol=2e-6);diffs.append(float(np.abs(coeff-saved).max()))
            return dict(targets=len(diffs),max_coefficient_difference=max(diffs))
        perform('缓存High配对上的七个局部桥接重拟合',refit_bridge)
        def refit_compute():
            from .frontier import fit_compute
            expected=obj('models/C4_compute_trend.json');fit=fit_compute(csv('tables/C4_compute_population.csv'))
            close([fit['aC'],fit['gC']],[expected['aC'],expected['gC']],'C4算力趋势重拟合不同',atol=2e-6,rtol=2e-6)
            return dict(n=fit['n'],organizations=fit['organizations'],aC=fit['aC'],gC=fit['gC'])
        perform('缓存240条算力样本上的趋势重拟合',refit_compute)

    if (root/'q4_named_interface.json').exists():
        def interface():
            a=obj('q4_named_interface.json');b=obj('models/q4_named_interface.json')
            require(a==b,'接口副本不一致')
            paths=list(a.get('files',{}).values())
            for api in a.get('three_prediction_APIs',{}).values():paths += [v for k,v in api.items() if k.endswith('path')]
            for value in paths:
                path=(root/value).resolve()
                require(path.is_relative_to(root.resolve()) and path.is_file(),f'悬空或越界接口：{value}')
            return dict(checked_paths=len(paths))
        perform('新接口双副本及引用路径',interface)
    return dict(passed=all(r['status']=='passed' for r in checks),
                checks_passed=sum(r['status']=='passed' for r in checks),checks_total=len(checks),
                scope='saved_result_consistency_and_selected_refits_only',
                raw_data_reread=False,Q1_Q2_Q3_original_files_reverified=False,old_v1_archive_reverified=False,
                python=platform.python_version(),packages={n:importlib.metadata.version(n) for n in ['numpy','pandas','scipy','scikit-learn','matplotlib']},
                checks=checks)


def verify_reference(reference: Path, manifest: Path) -> dict:
    data=json.loads(Path(manifest).read_text(encoding='utf-8'));failures=[]
    for row in data['files']:
        p=Path(reference)/row['path']
        if not p.is_file() or p.stat().st_size!=row['bytes'] or hashlib.sha256(p.read_bytes()).hexdigest()!=row['sha256']:
            failures.append(row['path'])
    return dict(passed=not failures,checked=len(data['files']),mismatches=failures)
