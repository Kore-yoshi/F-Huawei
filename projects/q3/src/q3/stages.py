"""编号入口、依赖关系和文件契约的唯一目录。"""

def table(*names):return ['tables/'+x for x in names]
def inter(*names):return ['intermediate/'+x for x in names]
SCAN=table('optimal_allocations.csv','optimal_recipes_long.csv','recipe_hull_witness.csv','solver_runs.csv','quality_s_profiles.csv','near_optimal_sets.csv','solver_failures.csv')+inter('solver_iterations.parquet','budget_branches.parquet')+['models/recipe_hull_witness.npz']
CONTROL=table('fixed_pref_baseline.csv','no_quality_baseline.csv','no_quality_recipe.csv','finite_recipe_library_all.csv','finite_recipe_library_control.csv','bounded_support_control.csv','bounded_support_solver_runs.csv','fixed_pref_direct_2d_crosscheck.csv','full_512_weight_crosscheck.csv')
EVENT=table('structural_event_candidates.csv','structural_events.csv','event_refinement_log.csv','event_solver_runs.csv')
SENSE=table('sensitivity_allocations.csv','feasible_policy_regret.csv','sensitivity_solver_runs.csv','structural_scenario_envelopes.csv')
UNC=table('parameter_bootstrap_optima.csv','parameter_bootstrap_solver_runs.csv','parameter_event_local_scan.csv','parameter_event_status.csv','parameter_event_summary.csv','reference_resample_optima.csv','reference_resample_solver_runs.csv','uncertainty_failures.csv','conditional_uncertainty_summary.csv')+inter('parameter_bootstrap_optima.parquet','reference_resample_optima.parquet')
FIG_NAMES=['optimal_N_D_Q','cost_shares','quality_regimes','recipe_heatmap','context_loss_budget','attention_critical','event_branches','uncertainty_vs_scenario','support_and_bounded']
FIGS=[f'figures/{n}.{ext}' for n in FIG_NAMES for ext in ['png','pdf']]+['figures/figure_source_map.csv']
REPAIR=table('neighbor_feasible_audit_before.csv','neighbor_feasible_audit_after.csv','neighbor_repair_diff.csv')
STAGES={
 'audit':dict(number='01',script='01_audit_data.py',title='检查 C7 与冻结输入',parents=[],
  inputs=[],outputs=['audit/input_manifest_before.json','audit/input_manifest_after.json','audit/C7_schema_audit.csv','audit/C7_row_audit.csv','audit/imported_interface_checks.json','audit/data_use_ledger.csv','audit/data_discrepancies.md','audit/source_document_status.json']+table('C7_context_scenarios.csv','attention_critical.csv')),
 'bridge':dict(number='02',script='02_build_bridge.py',title='加载模型和定义成本情景',parents=['audit'],
  inputs=['audit/imported_interface_checks.json'],outputs=['models/frozen_bridge_summary.json','models/solver_config.json','audit/cost_functions.json','audit/scenario_definitions.json']),
 'optimize':dict(number='03',script='03_optimize_budget.py',title='扫描预算并优化配置',parents=['bridge'],
  inputs=['models/frozen_bridge_summary.json','tables/C7_context_scenarios.csv'],outputs=SCAN),
 'repair':dict(number='04_check_neighbors.py',script='04_check_neighbors.py',title='检查并修复邻预算候选',parents=['optimize'],
  inputs=SCAN[:-1]+['models/recipe_hull_witness.npz'],outputs=REPAIR),
 'controls':dict(number='05',script='05_compare_controls.py',title='计算基线与范围约束对照',parents=['repair'],
  inputs=table('optimal_allocations.csv','recipe_hull_witness.csv','neighbor_feasible_audit_after.csv'),outputs=CONTROL),
 'regimes':dict(number='06',script='06_detect_transitions.py',title='识别和细化结构变化',parents=['repair'],
  inputs=table('optimal_allocations.csv','optimal_recipes_long.csv','recipe_hull_witness.csv','neighbor_feasible_audit_after.csv'),outputs=EVENT),
 'sensitivity':dict(number='07',script='07_check_sensitivity.py',title='改变结构假设后重新优化',parents=['repair'],
  inputs=table('optimal_allocations.csv','recipe_hull_witness.csv','neighbor_feasible_audit_after.csv'),outputs=SENSE),
 'uncertainty':dict(number='08',script='08_propagate_uncertainty.py',title='传播参数与质量参考波动',parents=['repair'],
  inputs=table('optimal_allocations.csv','recipe_hull_witness.csv','neighbor_feasible_audit_after.csv'),outputs=UNC),
 'figures':dict(number='09',script='09_make_figures.py',title='绘制结果图',parents=['controls','regimes','sensitivity','uncertainty'],
  inputs=['models/frozen_bridge_summary.json']+table('optimal_allocations.csv','optimal_recipes_long.csv','near_optimal_sets.csv','C7_context_scenarios.csv','attention_critical.csv','event_refinement_log.csv','structural_events.csv','conditional_uncertainty_summary.csv','structural_scenario_envelopes.csv','bounded_support_control.csv'),outputs=FIGS),
 'handoff':dict(number='10',script='10_export_interface.py',title='导出命名配置接口',parents=['controls','regimes','sensitivity','uncertainty'],
  inputs=table('optimal_allocations.csv','optimal_recipes_long.csv','recipe_hull_witness.csv','structural_events.csv','conditional_uncertainty_summary.csv','sensitivity_allocations.csv','neighbor_feasible_audit_after.csv')+['models/recipe_hull_witness.npz'],outputs=['models/q3_optima_interface.json','q3_optima_interface.json']),
 'report':dict(number='11',script='11_write_reports.py',title='生成易读报告与结果分析',parents=['controls','regimes','sensitivity','uncertainty','handoff'],
  inputs=['models/frozen_bridge_summary.json','models/q3_optima_interface.json']+table('optimal_allocations.csv','optimal_recipes_long.csv','C7_context_scenarios.csv','structural_events.csv','parameter_event_summary.csv','conditional_uncertainty_summary.csv','structural_scenario_envelopes.csv','sensitivity_allocations.csv','feasible_policy_regret.csv','fixed_pref_baseline.csv','no_quality_baseline.csv','finite_recipe_library_control.csv','bounded_support_control.csv','fixed_pref_direct_2d_crosscheck.csv','full_512_weight_crosscheck.csv','neighbor_repair_diff.csv','neighbor_feasible_audit_after.csv','near_optimal_sets.csv','solver_failures.csv','uncertainty_failures.csv'),
  outputs=['final_report.md','现有结果分析报告.md','audit/refactor_report_sources.json']),
 'check':dict(number='12',script='12_check_results.py',title='独立核对已保存结果',parents=[],
  inputs=['models/frozen_bridge_summary.json']+table('optimal_allocations.csv','optimal_recipes_long.csv','recipe_hull_witness.csv'),
  outputs=['audit/refactor_result_checks.json','audit/refactor_result_checks.md']),
}
STAGES['repair']['number']='04'
ORDER=list(STAGES)
DEPENDENCIES={k:v['parents'] for k,v in STAGES.items()}
STAGES['report']['inputs']+=table('solver_runs.csv','parameter_bootstrap_optima.csv','reference_resample_optima.csv','parameter_event_local_scan.csv')
