# 路径配置

`paths.json` 是命令行默认读取的路径配置。精简版推荐使用 `raw` 路线：把外部输入放到项目根目录的 `inputs/`，新结果写到 `runs/reproduction/`。

主要字段：

| 字段 | 默认位置 | 作用 |
|---|---|---|
| `workspace_root` | `inputs` | 所有外部输入的根目录 |
| `data_dir` | `inputs/real_attachments/C_efficiency_evolution` | C1–C8/C10 数据 |
| `reference_dir` | `inputs/Q4-reference` | Q4 审核与先导材料 |
| `q1_dir` | `inputs/Q1-answer/outputs_q1_v2_1` | Q1 冻结输出 |
| `q2_dir` | `inputs/Q2-answer/outputs_q2_v1` | Q2 冻结输出 |
| `q3_dir` | `inputs/Q3-answer/outputs_q3_v1` | Q3 冻结输出 |
| `output_dir` | `runs/reproduction` | 本次重新运行的结果 |
| `cache_dir` | `reference_outputs` | 兼容旧代码保留；精简版没有完整 cache |
| `seed` | `20260923` | 原方案固定随机种子 |

完整输入树、文件含义和运行命令见项目根目录 `README.md`。
