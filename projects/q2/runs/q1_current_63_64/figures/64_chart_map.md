# 6.4 图表一一对应及证据等级

| 图（PNG/PDF 同名） | 对应数据表 | 证据等级 |
| --- | --- | --- |
| B6_B7_quality_response | ../tables/B6_B7_quality_response.csv | B6 拟合与 B7 真正新增 90 条半合成验证 |
| B8_conflict | ../tables/B8_conflict_predictions.csv | calibrated / extrapolated 半合成冲突压力测试，原 Q 方向 |
| external_residuals | ../tables/external_residuals.csv | B2 半合成族外压力、B3 插值、B4/B5 报告型真实来源；预测散点和残差分层 |
| B9_B10_estimate_consistency | ../tables/B9_B10_estimate_consistency.csv | 大尺度估算一致性，非真实独立验证 |
| ../uncertainty/parameter_bootstrap_intervals | ../uncertainty/parameter_bootstrap_intervals.csv | 固定模型和桥接规则的条件聚类统计区间 |
| ../uncertainty/processing_sensitivity | ../uncertainty/processing_sensitivity.csv | 处理规则敏感性，非统计区间 |
| ../uncertainty/bridge_scenario_sensitivity | ../uncertainty/bridge_scenario_grid.csv；范围另见 ../uncertainty/scenario_envelope.csv | ξ、λ、未知领域质量和映射偏差的未识别结构情景范围，非 CI |

来源完整指标见 ../tables/source_validation_metrics.csv；B8 逐设计组质量方向见 ../tables/B8_quality_direction_by_ND.csv；B9 D=0 排除行见 ../tables/B9_D0_exclusions.csv；bootstrap 失败记录与有效次数见 ../uncertainty/bootstrap_failures.csv 和 ../uncertainty/bootstrap_status.json。

核心仓库快照保留上表中的 PNG、汇总表和小型图表数据。B8_conflict_predictions.csv 与 external_residuals.csv 是逐点预测明细，未纳入精简同步；从本目录运行 scripts/14_validate_64.py 即可重建两表及对应 PNG/PDF。
