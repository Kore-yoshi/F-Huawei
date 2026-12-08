# Q1：文本质量评价与领域配比预测

本项目用固定规则评价训练文本质量，并从既有配方实验拟合“17 个训练领域配比 → 13 个验证领域 Loss”。它不训练大语言模型。发布包保留当前正式 80% 冲突阈值版本的源码、小型配比数据、冻结模型与关键结果。

克隆后即可完成 **读取随包 CSV → 已保存模型预测 → 对照已保存指标核验**，也可重新拟合配比模型。若要从原始文本重新计算全部质量评分，运行 `python scripts/download_full_data.py`，即可从本仓库 Release 获取 A1/A2/A3/A18 四个原始压缩文件并校验，合计约 295.6 MiB。代码仓库保持精简，大数据作为单独下载附件提供，详见 [DATA.md](DATA.md)。

文档中的“冻结模型/输入”指**已保存并固定版本的回归系数、质量参考、领域顺序等文件**，不是需要另行下载的大语言模型权重。它们已随包提供，使用者无需手工补参数。各问保留当时实际使用的版本，便于重现对应报告。

## 快速开始

在本目录执行，建议使用 Python 3.12 的独立环境：

```powershell
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python scripts/verify_external_data.py
.venv/Scripts/python scripts/verify_release.py
.venv/Scripts/python scripts/predict.py
```

macOS/Linux 将 `.venv/Scripts/python` 换成 `.venv/bin/python`。已有匹配环境时也可使用 `python -s`，禁用用户目录中可能冲突的依赖。所有建模脚本的相对输入/输出路径按本项目根目录解析。

最后一步生成 `runs/quickstart/predictions_test_1m.csv`：256 个配方、13 个逐领域预测与一列等权平均。使用自己的配方时：

```powershell
python -s scripts/predict.py --input your_mixtures.csv --output runs/custom/predictions.csv
```

输入列名参照 [test_mixture_1m.csv](real_attachments/A_data_value/regmix_tables/test_mixture_1m.csv)。17 个 `train_the_pile_<领域>` 列均须存在；程序按名称对齐、将行和归一化，并拒绝负值、非有限值和全零配方。

`verify_release.py` 检查原始复制文件的 SHA-256、五组保留集共 350 个误差/排序指标、冻结方程与标准化系数表示的一致性、列重排不变性和非法输入拒绝。它不会把缺少原文的质量验证写成已完成。

## 重新拟合配比模型

随包已包含 A4–A15 的 12 个 CSV，以及 A16/A17 两个辅助表。这条路线不依赖大文本：

```powershell
python -s scripts/prepare_mixture_data.py
python -s scripts/03_fit_mixture.py --output-dir runs/mixture_reproduction
python -s scripts/verify_release.py --model runs/mixture_reproduction/models/frozen_main_model.json
```

只用 512 个训练配方做五折交叉验证和选参；三个实测保留集及两个估算压力集不参与选参。新产物写入 `runs/mixture_reproduction/`，冻结发布结果在 `reference_results/`。

## 完整质量与配比计算

从本仓库 Release 下载四个原始数据文件；已有相同文件会自动跳过。随后校验并计算：

```powershell
python -s scripts/download_full_data.py
python -s scripts/verify_external_data.py --full
python -s scripts/00_check_inputs.py --mode raw
python -s scripts/run_all.py --output-dir runs/full_reproduction
python -s scripts/check_saved_results.py --output-dir runs/full_reproduction
python -s scripts/verify_quality_conflict.py --output-dir runs/full_reproduction
```

完整计算会生成较大的中间表和重抽样结果。阶段顺序为：审计 → 质量评分 → 配比拟合 → 质量稳健性 → 冲突消解 → 领域映射 → 配比稳健性 → 制图 → 报告；源码和分步入口均保留。`check_saved_results.py` 需要完整运行产生的 Parquet，不适用于精简冻结快照。

## 结果与限制

- 22 项质量指标分为五组，采用 A1 七域等权参考及组内冗余处理，给出基础 Q。按各域 A1 的冲突强度 P95 和正式 80% 来源覆盖阈值进行 A/B/C/D 单标签消解，得到 Q*。
- 261,086 篇去重文档中有 13,312 篇高冲突文档；这些是已保存的全量运行结果，本发布快速验证不重算全部文档。
- 同尺度 1M 保留集综合 RMSE 为 0.077869，R² 为 0.921370。直接迁移到 60M/1B 的绝对 Loss 失配；10B/70B 是估算压力数据，不能当作真实大模型验证。
- 7 域质量只能直接/近似连接 17 配比域中的 6 域，11 域保留未知；**人工评分 pending**，420 条历史复核模板尚未形成有效人工效度证据。
- 后续 Q-direct 与 Q-direct+near 实验没有带来稳定增益，正式配比模型保持原 p→Loss；这里保留该实验的汇总对照，未把实验分支混入主流程。
- Q1 的 Loss 回归与文本 Q/Q* 是不同任务；本模型不直接识别质量提升的因果效应。

具体指标见 [RESULTS.md](RESULTS.md)。

## 目录

| 路径 | 用途 |
| --- | --- |
| `src/q1/` | 当前正式算法，保留原数学实现 |
| `scripts/` | 发布预测/核验入口及完整流程的分步入口 |
| `real_attachments/A_data_value/` | 14 个小型原始 CSV；四个大文件通过下载脚本从 Release 恢复 |
| `reference_results/models/` | 冻结配比模型、质量参考和冲突规则 |
| `reference_results/tables/` | 核心指标、质量/冲突/映射汇总 |
| `provenance/` | 原始数据与复制文件哈希、历史核验记录 |
| `runs/` | 用户生成的输出，不随发布包提交 |

来源和发布验证见 [PROVENANCE.md](PROVENANCE.md)。
