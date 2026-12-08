# 保存结果独立验算

通过 23 项；失败 0 项；跳过 0 项。

只验证记录中明确写出的内容，不证明全局最优或真实训练效度

| 检查 | 状态 | 细节 |
|---|---|---|
| 完整扫描与领域维数 | passed | {'scan_rows': 1596, 'recipe_rows': 27132} |
| 配方与凸组合权重的格式 | passed | 逐行份额及凸组合权重非负、归一且身份一致；尚未证明w乘实际P等于p |
| 压缩证书与CSV逐值一致 | passed | 1596组NPZ/CSV凸组合记录一致 |
| 参照质量与质量提升参数 | passed | 由已保存17域映射和配方重算Q0及Q |
| 1596配置联合目标复算 | passed | {'rows': 1596, 'max_abs_loss_error': 1.3322676295501878e-15, 'scope': '使用已存F_A，不替代完整Q1函数核验'} |
| 三项成本、预算与单位复算 | passed | {'max_relative_budget_error': 6.661338147750939e-16} |
| 内层N一阶条件复算 | passed | {'max_log_root_residual': 1.796340853843342e-13} |
| 质量方向一阶gap复算 | passed | {'max_s_gap': 1.5710982361374396e-07} |
| 支持范围和结论边界 | passed | 范围与未辨识标志一致 |
| 预算曲线与保存的收敛诊断 | passed | {'max_adjacent_loss_increase': -0.0032524414315584504, 'stored_max_outer_gap': 8.627416486772788e-07, 'scope': '外层gap读取保存值，完整oracle须有Q1输入'} |
| 固定配方、无提升、有限库对照 | passed | {'comparisons': 27, 'minimum_baseline_minus_best': 0.0014431185703576155} |
| 范围约束控制与未使用预算 | passed | {'rows': 3, 'max_unused_fraction': 0.9758534830978705} |
| 邻预算修复记录 | passed | {'neighbor_rows': 3160, 'repair_rows': 0, 'scope': '核对保存的前后差值；未重跑完整邻解求解'} |
| 257点质量剖面记录 | passed | {'max_recorded_profile_improvement': 1.479372180313021e-13} |
| 参数与参考区间重算 | passed | {'summary_rows_recomputed': 30} |
| 结构事件与局部事件统计 | passed | {'events': 154, 'observed_draws': 295, 'local_grid_rows': 2700, 'scope': '计数与区间复算，不宣称分支已证明'} |
| 情景包络与后悔值重算 | passed | {'scenario_rows': 78, 'minimum_regret': 6.907126175937956e-08} |
| 上下文成本与解析临界值 | passed | {'C7_summary_rows': 5, 'eta_main_critical': 30000, 'scope': '从历史C7汇总复核；不等于重读原始C7'} |
| 900条配对抽样的完整F与Loss复算 | passed | {'rows': 900, 'max_loss_error': 1.3322676295501878e-15, 'max_F_error': 8.881784197001252e-16, 'scope': '使用ZIP实际附带的300组Q1/Q2系数逐点重算；不重新优化'} |
| 60条参考重抽结果复算 | passed | {'rows': 60, 'max_Q0_error': 5.551115123125783e-17, 'scope': '实际20次参考表核对Q0；名义F仍取结果中的保存值'} |
| 名义F_A与实际512配方证书 | passed | {'max_certificate_error': 2.7755575615628914e-16, 'nominal_F_rows': 1596} |
| 正式Parquet读取和一致性 | passed | 两组CSV/Parquet核心数值一致 |
| 完整原始/冻结输入身份 | passed | 当前完整核心输入及历史身份已核对 |
