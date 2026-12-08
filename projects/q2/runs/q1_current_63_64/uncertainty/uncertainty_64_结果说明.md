# 6.4 联合传播与敏感性分析结果

冻结 Q1 命名接口 SHA-256：`aab4929c7bde9fbe152ebad7975ef4285c666f039060d2bc81e3ddb3bffef57d`。
归档系数抽样 SHA-256：`63443c766e205c8c5a9e9fc0bccb7aab7bb012c652fcca7bc67e3574a1df1ad7`；经当前 Q1 指标逐次核验 300/300 等价。
B1 以 N 轨迹聚类、B6 以 (N,D) 单元聚类，与 Q1 系数第 i 次抽样联合传播。请求 300 次，成功 300 次，失败 0 次。失败原因见 `bootstrap_failures.csv`。

## 条件参数 bootstrap 区间

以下为当前模型、固定桥接规则下的 2.5%–97.5% 条件统计区间。

| 参数或输出 | 冻结点估计 | 下界 | 上界 |
|---|---:|---:|---:|
| E | 1.689798 | 1.689690 | 1.689943 |
| A | 0.353980 | 0.353851 | 0.354099 |
| B | 0.341800 | 0.341676 | 0.341899 |
| alpha | 0.339977 | 0.339832 | 0.340108 |
| beta | 0.279878 | 0.279830 | 0.279935 |
| quality_kappa | 0.459382 | 0.436388 | 0.486848 |
| F_ref | 4.528953 | 4.498310 | 4.571497 |
| M_other | 1.021018 | 1.010024 | 1.032433 |
| joint_loss_pref | 2.359215 | 2.357929 | 2.360307 |
| joint_loss_other | 2.365715 | 2.361874 | 2.369590 |

对应表：`parameter_bootstrap_intervals.csv`、`bootstrap_replicates.csv`、`parameter_bootstrap_correlation.csv`；对应图：`parameter_bootstrap_intervals.png` / `.pdf`。

## 同源残差观测预测区间

B1/Pythia 参考条件 N=1B、D=100B 的预测为 2.385578，经验残差观测区间 [2.385292, 2.385857]。此区间只对应 B1 同源残差，不是跨模型族预测区间。表：`observation_prediction_interval.csv`。

## 处理规则敏感性

| 处理变化 | 主要变化 |
|---|---:|
| B1_steps_ge_1000 | ΔE=+0.000232; ΔB=-0.000246 |
| B1_equal_logD_bins | ΔE=+0.000000; ΔB=-0.000001 |
| B6_ND_centered_squared_loss | Δκ=-0.000101 |

对应表：`processing_sensitivity.csv`；对应图：`processing_sensitivity.png` / `.pdf`。这些是处理选择的重新拟合敏感性，不改写冻结主参数。
当前 Q1 的 20 次参考重抽表有 0 个逐域质量均值列，无法传播逐域 Q0 与统一 Loss；见 `q1_reference_refit_status.json`。未使用旧版逐域结果。

## 桥接结构情景

以下范围由 ξ、迁移 λ、未映射质量及映射偏差假设产生，不是统计置信区间。`λ=-1` 是反向迁移压力测试，包含在全情景范围内。

| 配方 | 情景轴 | Loss 最小 | Loss 最大 | 情景数 |
|---|---|---:|---:|---:|
| A4_low_F_index_137 | mapping_bias | 2.350901 | 2.381209 | 7 |
| A4_low_F_index_137 | quality_scale | 2.361718 | 2.374391 | 3 |
| A4_low_F_index_137 | reversal_stress | 2.352043 | 2.352043 | 1 |
| A4_low_F_index_137 | transport | 2.358808 | 2.365715 | 3 |
| A4_low_F_index_137 | unknown_quality | 2.339686 | 2.389600 | 4 |
| p_ref | mapping_bias | 2.353146 | 2.365397 | 7 |
| p_ref | quality_scale | 2.357263 | 2.366989 | 3 |
| p_ref | reversal_stress | 2.359215 | 2.359215 | 1 |
| p_ref | transport | 2.359215 | 2.359215 | 3 |
| p_ref | unknown_quality | 2.304471 | 2.414194 | 4 |
| A4_low_F_index_137 | all_structural_scenarios | 2.339686 | 2.389600 | 18 |
| p_ref | all_structural_scenarios | 2.304471 | 2.414194 | 18 |

对应表：`bridge_scenario_grid.csv`、`scenario_envelope.csv`；对应图：`bridge_scenario_sensitivity.png` / `.pdf`。图中横轴为相对各配方主情景的 ΔLoss，便于识别小幅变化。
质量标尺 ξ、领域响应迁移 λ、未映射领域质量和映射偏差没有联合观测识别。B8 的机制冲突也不在上述统计区间内。
