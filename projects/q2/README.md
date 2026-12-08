# Q2：质量与配比驱动的标度律

本目录是论文第六章 6.1–6.4 的精简发布包，包含可执行代码、原始 B 数据、Q1 冻结输入、关键结果和单份 PNG。所有命令从 `projects/q2/` 执行，路径相对于本目录。无需访问原电脑的目录，也无需先重跑 Q1。

## 阅读结果

- [6.1–6.2 结果](docs/phase61_62/第六章_6.1-6.2_结果报告.md)：B1 经典标度律、B6 质量效应和 Q1 条件桥接。
- [6.3–6.4 结果](runs/q1_current_63_64/reports/第六章_6.3-6.4_结果报告.md)：边际/弹性、配比替代与互补、有限质量—规模等价和来源验证。
- [不确定性结果](runs/q1_current_63_64/uncertainty/uncertainty_64_结果说明.md)：已保存的 300 次联合传播及结构情景。
- [发布核验记录](docs/发布验证.md)、[发布取舍](docs/Q2核心同步清单.md)。

当前模型使用 `imports/Q1-current/` 内的冻结快照，不自动追随仓库 Q1 的后续变化。B1 五参数、B6 κ、Q1 接口、17 域顺序及 80% 冲突覆盖阈值由哈希合同约束。**本包没有导出新版 Q3 接口**；Q3 应使用自身记录的冻结输入，不能将本目录结果静默替换进去。

## 环境与快速核验

Python 3.12，依赖见 `requirements.txt`。建议在独立虚拟环境安装。已有环境可使用 `python -s` 避免用户 site-packages 干扰；子进程需继承 `PYTHONNOUSERSITE=1`。

```powershell
$env:PYTHONNOUSERSITE='1'
$env:PYTHONDONTWRITEBYTECODE='1'
python -m pip install -r requirements.txt
python scripts/verify_release_snapshot.py --output-dir runs/reproduced_63_64
python runs/q1_current_63_64/audit/verify_q1_bootstrap_equivalence.py --output-dir runs/reproduced_63_64/audit
python -m unittest discover -s tests -v
```

前两条检查读取发布输入，把定位到当前 checkout 的审计合同和等价报告写到新的输出目录。它们不会更改冻结数值。合同中的原电脑绝对路径属于历史来源记录；核验按包内快照及 SHA-256 恢复当前路径，不声称仍能访问原电脑文件。

## 复跑冻结模型的 6.3–6.4

先完成上述快速核验，然后运行：

```powershell
python scripts/run_frozen_63.py --output-dir runs/reproduced_63_64
python scripts/14_validate_64.py --frozen-dir runs/q1_current_61_62 --output-dir runs/reproduced_63_64
python scripts/15_uncertainty_64.py --output-dir runs/reproduced_63_64/uncertainty --bootstrap-reps 300
```

这些命令使用已冻结的 6.1–6.2 参数，不重拟合其点估计。6.3 含逐端点凸包检查，耗时明显长于单元测试；最后一步执行 300 次抽样传播。`--bootstrap-reps 2` 仅用于烟雾检查，不能作为正式置信区间。代码生成的逐点预测、重抽明细和 PDF 保存在新目录，发布包只保留关键摘要及 PNG。

## 从原始 B 数据重建 6.1–6.2

以下使用发布包内同一 Q1 快照，在**独立目录**生成新结果，不覆盖冻结结果：

```powershell
python scripts/00_check_inputs.py --mode core --q1-dir imports/Q1-current --allow-q1-version-change
python scripts/01_audit_data.py --q1-dir imports/Q1-current --output-dir runs/reproduced_61_62 --allow-q1-version-change
python scripts/02_fit_baseline.py --q1-dir imports/Q1-current --output-dir runs/reproduced_61_62 --allow-q1-version-change
python scripts/03_fit_quality.py --q1-dir imports/Q1-current --output-dir runs/reproduced_61_62 --allow-q1-version-change
python scripts/04_build_bridge.py --q1-dir imports/Q1-current --output-dir runs/reproduced_61_62 --allow-q1-version-change
python scripts/12_report_61_62.py --source-dir runs/reproduced_61_62 --output-dir runs/reproduced_61_62
```

这里的版本开关表示 Q1-current 相对历史 Q1-v2.1 的显式版本选择。不要执行旧文档中的 `align_q1_current.py`，也不要在旧冻结目录中重跑 01–04。若有意升级 Q1，应另建版本、重新验证依赖并建立新合同。

## 内容与证据边界

| 路径 | 内容 |
|---|---|
| `src/q2/`、`scripts/`、`tests/` | 建模实现、当前阶段入口、数学及快照测试 |
| `real_attachments/B_scaling_laws/` | 19 个原始 CSV，含 8 条 Pythia 轨迹 |
| `imports/Q1-current/` | 命名接口、映射、配方与必要冻结审计快照 |
| `imports/Q1-v2.1/models/` | 唯一旧 NPZ，300 组系数已逐次验证与当前冻结 Q1 指标等价 |
| `runs/q1_current_61_62/` | 冻结参数、审计、CV 表及必要小型清洗 Parquet |
| `runs/q1_current_63_64/` | 关键表、报告、PNG、已完成的不确定性摘要 |

B6/B7 是半合成质量数据；B2 和 B8 的失败/冲突结果保留；B10 仅为估算一致性。QA/QB 标尺、迁移 λ、未知域质量及映射偏差是结构假设，尚未由联合真实观测识别。当前 Q1 的参考重抽表缺少逐域均值列，不能据此传播逐域质量参考不确定性。参数抽样区间与结构情景包络分开解释。本包不包含历史 `outputs_q2_v1/`、`legacy/`，也不提供历史 00–11 全流程入口。
