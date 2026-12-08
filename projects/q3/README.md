# Q3：算力约束下的联合资源配置

在冻结的 Q1 领域质量/配比模型和 Q2 标度律下，优化模型参数量 N、Token 数 D、质量 Q 与 17 域配比 p。上下文长度是外生情景量。预算消元恢复 D，Brent 求解内层 N，外层在 512 配方凸包上用主动集 SLSQP 搜索。

## 快速阅读

- [建模逻辑](docs/01_建模逻辑.md)、[优化流程](docs/02_优化求解流程.md)
- [归档主报告](results/final_report.md)、[归档结果核验](results/audit/refactor_result_checks.md)
- [最优配置表](results/tables/optimal_allocations.csv)、[领域配比](results/tables/optimal_recipes_long.csv)
- [对外模型接口](results/models/q3_optima_interface.json)

`results/` 来自原工程 `runs/q1q2_parallel_20260927`，保留主报告、核心表、模型和 PNG 图；未携带逐迭代 Parquet、大型调试表或旧版工程。它不是完整运行缓存，不能直接拿它替代完整阶段输出。

## 环境与运行

本次发布验证使用 Python 3.12，依赖范围见 `requirements.txt`；历史工程建议版本为 Python 3.11。项目路径相对脚本位置解析。输入审计会读取随包 PDF，需要系统 `pdftotext`（Poppler / TeX Live）或通过 `python -m pip install -r requirements-documents.txt` 安装 pypdf 后备解析器。以下命令在本目录执行；`-s` 隔离用户 site-packages，避免本机不同 NumPy 版本相互干扰。

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
python -s -m pip install -r requirements.txt
python -s scripts/00_check_inputs.py --mode raw --allow-input-version-change
python -s -m unittest discover -s tests -v
```

完整重算（计算量大，包含 1596 配置扫描及重优化抽样）：

```bash
python -s scripts/run_all.py --allow-input-version-change --strict --output-dir runs/reproduction
```

输出进入 `runs/reproduction/`，顺序为输入审计、桥接、预算扫描、邻预算修复、对照、结构转移、敏感性、不确定性、图、接口、报告、结果检查。`results/`、源码和输入受到覆盖保护。文档提取可使用系统 `pdftotext`；数值重算无需重新获取原始文本语料或训练大语言模型。

## 冻结版本与边界

本问直接使用包内 `inputs/Q1-v2.1`、`inputs/Q2-v1.0` 和 C7，并未自动读取仓库中 Q1/Q2 当前重构项目的新输出。14 个数值核心文件齐全；Q1 命名接口是有来源记录的近邻版本，SHA-256 为 `1d21a8ed0bdc2cdd33d4c21b562dd12b7018b230364760d343f6d6053a412eb2`，其余 13 项与历史输入身份一致。因此运行命令明确传入 `--allow-input-version-change`，只允许该接口的历史哈希差异，不跳过数值一致性检查。逐文件校验见 [INPUT_MANIFEST.json](INPUT_MANIFEST.json)。两份历史 Q1 说明文档缺失，仅作为可选来源记录；不伪造它们。

Q4 保留的是另一套原交付冻结输入。Q3 当前输出接口不能直接替换 Q4 输入并声称复现原 Q4 结果。若要统一四问最新版本，应新建实验并重新核对接口与下游结果。

主 exp/2048 情景在 1e19、1e22、1e24 FLOPs 下的 Loss 为 2.94159、2.06484、1.87208。高预算配置超出上游 N/D 实测范围；非凸优化没有全局最优证明，Q1 人工效度仍 pending。归档 23 项保存值核验通过不等于真实训练验证。

## 发布改动与核验

数值公式与求解器保持原样；仅增加 `results/` 输出保护。测试中两项只验证旧代码保存/旧新公式比对的检查明确跳过，因为最小发布不附带 `legacy/`。当前测试与输入检查的实际结果见 [VALIDATION.md](VALIDATION.md)。原报告中的来源记录是历史证据；文件路径中本机账号已作匿名化，不影响数值结果。
