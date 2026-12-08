# Q4：能力演进与前沿预测（v1.2）

以六项 Benchmark 等权均值衡量能力，用 Q2 可约 Loss 构造规模坐标，按家族等权拟合规模与时间演进模型；通过分布 Shapley 分解历史关联，并在算力放缓、时间阻尼和历史纪录校准条件下预测能力前沿。

## 快速阅读

- [最终建模路线](docs/Q4_最终建模思路说明.md)
- [运行与效果评估报告](results/Q4_v1.2_运行与效果评估报告.md)、[主报告](results/final_report.md)
- [留一家族验证](results/tables/evolution_LOFO_summary.csv)、[未来目标日](results/tables/frontier_target_dates.csv)
- [保存结果核验](results/audit/current_validation.json)、[结果接口](results/q4_named_interface.json)

`results/` 选自原工程 `runs/model_alignment_final`，保留当前 v1.2 的报告、模型、核心表和 PNG 图。`results/comparisons/` 只保留报告直接引用的一张旧版 LOFO 对照表，不携带旧版工程或完整旧输出。

## 环境、输入恢复与完整运行

建议 Python 3.12；依赖锁定在 `requirements.txt`。另需系统命令 `pdftotext`（Poppler 或 TeX Live 提供）用于数据说明 PDF 的原始输入审计。

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
python -s -m pip install -r requirements.txt
python -s scripts/prepare_inputs.py
python -s scripts/00_check_inputs.py --mode raw
python -s -m unittest discover -s tests -v
```

**运行前必须执行 `prepare_inputs.py`。** C8 的 1958 个逐任务 JSON 为主流程必需，发布时无损压缩在 `data/c8_detailed_results.tar.xz`（约 1.8 MiB）；恢复后约 218 MiB。脚本只用 Python 标准库，校验压缩包及每个文件的 SHA-256、数量和大小，拒绝路径穿越、链接成员和覆盖不同内容的已有文件。其余输入由 `INPUT_MANIFEST.json` 校验。无需外部下载。

完整重算（包含 500 次 Bootstrap，耗时明显长于轻量检查）：

```bash
python -s scripts/run_all.py --mode raw --output-dir runs/reproduction
```

阶段依次为审计、Loss 桥接、演进、逐任务分析、前沿、参数 Bootstrap、群体敏感性、历史预测验证、贡献 Bootstrap、敏感性传播、绘图、报告、核验。阶段脚本可单独运行，但要保持同一输出目录和固定种子 20260923。源码按项目目录解析路径；输出保存在 `runs/`，禁止覆盖 `results/` 或输入。发布包不包含完整历史 cache，使用 `raw` 路线。

## 结果口径与版本边界

归档数据截至 **2025-03-13**，不是实时榜单。45 个预训练模型、15 家族的新版留一家族 MAE/RMSE/R² 为 3.601/4.695/0.734。最高纪录回测尚未优于纪录持平；成熟校准窗口不足，正式 12/24 月预测为预训练 **38.44**、对话/微调 **51.23**。46.48、52.83 等是“未收缩结构潜力”，不能替代正式点预测，也不是实测未来成绩。

本问原样消费 `inputs/` 内原交付的 Q1/Q2/Q3 冻结结果。Q2 接口 SHA-256 为 `2de57a34f104ef5278dc9bc7ea3d42d90b67cab41f22f73c3502076088bcf866`，Q3 为 `db9004d7f8d469c1173e7977a42e3635d9e9ef4aa6b49bb5cd15a4fc11e6205f`；源码审计会核对这两个身份。它们并不是自动读取本仓库当前 Q3 重算输出，不能直接互换。

Q1 人工效度仍 pending。High Loss–Benchmark 桥只有 7 对同源记录，其留一表现未胜过常数基线。Q3 配置增分为模型迁移情景，不等于实测效果。归档的 22/22 检查仅涵盖保存结果一致性与选定重拟合，500/500 Bootstrap 成功不等于未来预测获得验证。

## 发布改动与核验

保持数值实现；增加本地输入解包和 `results/` 输出保护。原 `F_Q4_Audit_and_Pilot.zip` 只被旧工程检查是否存在，数值计算直接使用本包已附带的 `Q4-reference/` 审核表，因此不重复携带该历史 ZIP；原文件大小与 SHA-256 保存在 `inputs/ARCHIVE_PROVENANCE.json`，两处库存检查改为读取该记录。没有携带逐叶任务大型派生表、旧缓存、重复 PDF 图或完整日志。旧缓存测试原有的显式 skip 保留。当前轻量检查结果见 [VALIDATION.md](VALIDATION.md)。结果元数据中的本机账号和工作区路径已匿名化；数值输入未修改。
