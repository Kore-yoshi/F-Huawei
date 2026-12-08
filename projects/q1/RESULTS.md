# Q1 核心结果

以下数值来自当前正式运行 `runs/reproduction`，发布快照位于 `reference_results/`。快速核验会重新读取 12 个小型配比/Loss CSV 并计算五组保留集指标；质量统计仅保留已完成运行的汇总。

| 数据集 | 配方数 | 综合 RMSE | 综合 R² | Spearman | 性质 |
| --- | ---: | ---: | ---: | ---: | --- |
| 1M | 256 | 0.077869 | 0.921370 | 0.965860 | 实测保留集 |
| 60M | 256 | 1.480227 | -44.734679 | 0.937862 | 实测跨规模检验 |
| 1B | 64 | 2.694916 | -2691.043773 | 0.784478 | 实测跨规模检验 |
| 10B | 63 | 3.587155 | -1391.899935 | -0.710925 | 估算压力测试 |
| 70B | 63 | 3.969182 | -1451.207000 | -0.787106 | 估算压力测试 |

综合指标先对每个配方的 13 个目标 Loss 求等权平均，再计算误差和相关性；不是逐领域 R² 的平均。全部逐领域及综合数值在 [frozen_model_metrics.csv](reference_results/tables/frozen_model_metrics.csv)。模型在 1M 同尺度内有较好预测表现，不能直接作为任意规模的绝对 Loss 公式。

质量规则使用 A1 七域等权参考，将 22 个指标划为五组并处理冗余，计算基础 Q；领域均值见 [quality_domains.csv](reference_results/tables/quality_domains.csv)。质量是当前规则定义的指数，尚无完成的人工评分支持其真实性。

261,086 篇去重文档中有 13,312 篇高冲突文档：A=49、B=82、C=1455、D=11726。正式累计来源覆盖为 80%；A 类非补偿门控，B 类保留原 Q，C/D 类降权后局部重新归一化。部分 C/D 文档的 Q* 可以高于 Q，代码没有额外截断。见 [类别汇总](reference_results/tables/quality_conflict_classes.csv)和[领域汇总](reference_results/tables/quality_conflict_domains.csv)。

17 域质量映射只有 3 个 direct 和 3 个 near_direct，其余 11 个未知；见 [mapping_assumptions.csv](reference_results/tables/mapping_assumptions.csv)。后续把基础 Q 作为配比先验的实验未显示稳定增益：[三模型指标对照](reference_results/tables/quality_prior_three_model_metrics.csv)。因此发布主模型沿用原始配比表示，不用 Q* 或独立实验替换。

快速模型核验、完整质量重算、人工效度检验是三项不同工作。前者可以立即运行；第二项需外部原始数据；第三项仍为 pending。
