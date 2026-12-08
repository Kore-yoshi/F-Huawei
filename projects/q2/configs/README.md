# 配置、参数和结果文件的区别

`historical_environment.json`来自原包记录；`historical_q1_manifest.json`用于核对原Q1-v2.1导入身份。它们不负责选择主模型。

命令行真实生效的设置：--data-dir、--q1-dir、--source-docs-dir、--spec-file、--output-dir、--seed、--bootstrap-reps、--allow-q1-version-change、--strict。

数学固定设置仍保留在源码：baseline_fit中的上下界、4个初值和soft_l1；quality_fit中的Huber阈值和预设shared结构；bridge_scenarios中的情景网格；effects中的基点/步长；hull中的容差；bootstrap中的抽样方式。

B1/B6参数、模型摘要等models文件是运行后产物。人改结果文件只会改变下游读取，不能被当作模型重新拟合；修改模型必须重跑对应阶段并检查下游失效状态。
