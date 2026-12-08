"""阶段名称、前置文件和实际调用关系；供 CLI、文档及检查共用。"""
from __future__ import annotations
from dataclasses import dataclass
from . import runtime as rt
from .constants import Q1_FILES,Q1_CORE,B_FILES

@dataclass(frozen=True)
class Stage:
    key: str
    script: str
    title: str
    deps: tuple[str,...]
    inputs: tuple[str,...]
    outputs: tuple[str,...]
    q1_inputs: tuple[str,...]=()
    raw_inputs: tuple[str,...]=()

SPECS=[
 Stage('audit','01_audit_data.py','数据与来源审计',(),(),('audit/audit_summary.json','audit/schema_audit.csv','intermediate/B1_clean.parquet','intermediate/B2_clean.parquet','intermediate/B3_interpolated.parquet','intermediate/B4_clean.parquet','intermediate/B5_clean.parquet','intermediate/B6_fit.parquet','intermediate/B7_new_only.parquet','intermediate/B8_quarantined.parquet'),tuple(Q1_CORE),tuple(B_FILES.values())),
 Stage('baseline','02_fit_baseline.py','拟合规模—数据量基线',('audit',),('intermediate/B1_clean.parquet',),('models/baseline_parameters.json','tables/baseline_internal_validation.csv','intermediate/baseline_internal_predictions.parquet','audit/baseline_validation_splits.json')),
 Stage('quality','03_fit_quality.py','拟合质量响应并比较模型',('audit','baseline'),('intermediate/B6_fit.parquet','models/baseline_parameters.json'),('models/quality_parameters.json','tables/quality_model_comparison.csv','tables/quality_one_se_selection.csv','tables/quality_leave_N_D.csv','intermediate/quality_group_cv_predictions.parquet','audit/quality_group_cv_splits.json','audit/quality_leave_N_D_splits.json')),
 Stage('bridge','04_build_bridge.py','建立 Q1 到 Q2 的条件桥接',('baseline','quality'),('models/baseline_parameters.json','models/quality_parameters.json'),('tables/bridge_mapping_scenarios.csv','tables/bridge_scenario_grid.csv','intermediate/scenario_grid.parquet'),tuple(Q1_CORE)),
 Stage('effects','05_analyze_effects.py','边际、等价规模、替代与互补',('bridge',),('models/baseline_parameters.json','models/quality_parameters.json'),('tables/marginal_effects.csv','tables/elasticities.csv','tables/quality_size_equivalence.csv','tables/domain_substitution.csv','tables/support_summary.csv','tables/domain_complementarity.csv','intermediate/substitution_endpoint_hull.parquet','intermediate/substitution_endpoint_effects.parquet','intermediate/complementarity_corner_hull.parquet'),tuple(Q1_CORE)),
 Stage('validate','06_validate_sources.py','分来源验证与压力测试',('audit','baseline','quality'),('models/baseline_parameters.json','models/quality_parameters.json','intermediate/B1_clean.parquet','intermediate/B2_clean.parquet','intermediate/B3_interpolated.parquet','intermediate/B4_clean.parquet','intermediate/B5_clean.parquet','intermediate/B6_fit.parquet','intermediate/B7_new_only.parquet','intermediate/B8_quarantined.parquet'),('tables/source_validation_metrics.csv','tables/B9_B10_estimate_consistency.csv','intermediate/source_predictions.parquet'),(),(B_FILES['B9'],B_FILES['B10'])),
 Stage('uncertainty','07_check_uncertainty.py','抽样不确定性与情景敏感性',('bridge','baseline','quality'),('intermediate/B1_clean.parquet','intermediate/B6_fit.parquet','models/baseline_parameters.json','models/quality_parameters.json','tables/bridge_scenario_grid.csv'),('tables/processing_sensitivity.csv','tables/Q1_reference_refit_sensitivity.csv','tables/scenario_envelope.csv','tables/bootstrap_replicates.csv','tables/bootstrap_failures.csv','tables/parameter_estimates.csv','tables/parameter_bootstrap_correlation.csv','tables/observation_prediction_interval.csv','models/bootstrap_parameters.npz','models/bootstrap_status.json'),tuple(Q1_CORE+[Q1_FILES[1],Q1_FILES[4]])),
 Stage('figures','08_make_figures.py','生成图表',('effects','validate','uncertainty'),('models/baseline_parameters.json','models/quality_parameters.json','intermediate/B1_clean.parquet','intermediate/B6_fit.parquet','intermediate/B7_new_only.parquet','intermediate/B8_quarantined.parquet','intermediate/source_predictions.parquet','intermediate/baseline_internal_predictions.parquet','tables/parameter_estimates.csv','tables/elasticities.csv','tables/quality_size_equivalence.csv','tables/domain_substitution.csv','tables/domain_complementarity.csv','tables/bridge_scenario_grid.csv','tables/bridge_mapping_scenarios.csv','tables/B9_B10_estimate_consistency.csv'),('figures/chart_map.md',)),
 Stage('handoff','09_export_q3_interface.py','导出问题三接口（不求最优）',('audit','uncertainty'),('audit/q1_import_manifest.json','models/baseline_parameters.json','models/quality_parameters.json','intermediate/B1_clean.parquet','intermediate/B6_fit.parquet','tables/parameter_estimates.csv'),('models/q1_frozen_reference.json','models/joint_model_spec.json','models/q3_named_interface.json','tables/identifiability_ledger.csv'),tuple(Q1_CORE)),
 Stage('report','10_write_reports.py','生成易读报告与结果分析',('audit','baseline','quality','bridge','effects','validate','uncertainty','handoff'),('audit/audit_summary.json','models/baseline_parameters.json','models/quality_parameters.json','models/q1_frozen_reference.json','models/q3_named_interface.json','models/bootstrap_status.json','tables/baseline_internal_validation.csv','tables/source_validation_metrics.csv','tables/quality_model_comparison.csv','tables/quality_one_se_selection.csv','tables/parameter_estimates.csv','tables/quality_size_equivalence.csv','tables/support_summary.csv','tables/bridge_scenario_grid.csv','tables/bridge_mapping_scenarios.csv','tables/Q1_reference_refit_sensitivity.csv','tables/processing_sensitivity.csv','tables/domain_complementarity.csv','tables/domain_substitution.csv'),('final_report.md','现有结果分析报告.md')),
 Stage('check','11_check_results.py','检查已保存结果的数学一致性',(),('models/baseline_parameters.json','models/quality_parameters.json','models/bootstrap_status.json','tables/bridge_mapping_scenarios.csv','tables/B9_B10_estimate_consistency.csv','models/bootstrap_parameters.npz','models/q3_named_interface.json','tables/parameter_estimates.csv','tables/bootstrap_replicates.csv','tables/bridge_scenario_grid.csv','tables/elasticities.csv','tables/marginal_effects.csv','tables/quality_size_equivalence.csv','tables/quality_one_se_selection.csv','tables/domain_substitution.csv','tables/domain_complementarity.csv'),('audit/refactor_result_checks.json','audit/refactor_result_checks.md')),
]
BY_KEY={s.key:s for s in SPECS}
ORDER=[s.key for s in SPECS]

def downstream(key):
    found=set();changed=True
    while changed:
        changed=False
        for s in SPECS:
            if s.key not in found and s.key!=key and any(x==key or x in found for x in s.deps):found.add(s.key);changed=True
    return [x for x in ORDER if x in found]

def paths_for(key):
    s=BY_KEY[key]
    out=[rt.OUT/x for x in s.inputs]+[rt.Q1/x for x in s.q1_inputs]+[rt.BROOT/x for x in s.raw_inputs]
    if key=='audit':out+=sorted((rt.BROOT/'training_trajectories').glob('*.csv'))
    return list(dict.fromkeys(out))
