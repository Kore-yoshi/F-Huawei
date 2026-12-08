# 复现指南

## 环境

本次在 Python 3.12 上验证，根 `requirements.txt` 固定经过实际检查的主要依赖版本。推荐独立虚拟环境；Windows/macOS/Linux 的环境 Python 路径见根 README。不要为了本项目更换系统全局依赖。

下文 `python` 指已激活虚拟环境的 Python。使用现有环境时可用 `python -s`；涉及子进程时可设置 `PYTHONNOUSERSITE=1`。Q3/Q4 原始资料审计另需 `pdftotext`，由 Poppler 或 TeX Live 提供，安装后用 `pdftotext -v` 确认可从终端调用。仅运行 Q3 时也可安装该模块的 `requirements-documents.txt`，用 pypdf 作为 PDF 提取的后备方案；Q4 的库存预检仍要求系统 `pdftotext`。

## 先核验发布包

在刚克隆或解压的仓库根执行：

```bash
python scripts/check_release.py
python projects/q1/scripts/verify_release.py
python projects/q1/scripts/predict.py
```

第一步只用 Python 标准库，是发布快照核验，会严格检查额外文件；先运行它，再在仓库内创建 `.venv`、安装依赖、生成结果或解包 Q4 数据。已有运行产物的目录可另外克隆干净副本进行发布快照核验。不要把运行后目录重新打包当作原始发布包。

## Q1：即时预测与小型数据重拟合

从仓库根执行预测即可，脚本不依赖当前工作目录。重新拟合请进入 `projects/q1`：

```bash
python scripts/prepare_mixture_data.py
python scripts/03_fit_mixture.py --output-dir runs/mixture_reproduction
python scripts/verify_release.py --model runs/mixture_reproduction/models/frozen_main_model.json
```

该流程用随包 CSV 完成配比建模闭环。完整逐文本质量评分另需 [四个大输入文件](../projects/q1/DATA.md)，在 `projects/q1` 执行 `python scripts/download_full_data.py` 从本仓库 Release 下载原件，再用 `python scripts/verify_external_data.py --full` 校验，后运行完整路线。缺少原始文本不影响配比预测与重新拟合。

## Q2：冻结模型的效应与验证

进入 `projects/q2`，按顺序执行：

```bash
python scripts/verify_release_snapshot.py --output-dir runs/reproduced_63_64
python runs/q1_current_63_64/audit/verify_q1_bootstrap_equivalence.py --output-dir runs/reproduced_63_64/audit
python -m unittest discover -s tests -v
python scripts/run_frozen_63.py --output-dir runs/reproduced_63_64
python scripts/14_validate_64.py --frozen-dir runs/q1_current_61_62 --output-dir runs/reproduced_63_64
python scripts/15_uncertainty_64.py --output-dir runs/reproduced_63_64/uncertainty --bootstrap-reps 300
```

6.3 的凸包分析比轻量测试耗时更长。300 次传播是正式规模；2 次仅可作烟雾检查。原始 B 数据重建 6.1–6.2 的步骤见 [Q2 README](../projects/q2/README.md)。生成新输出，保留冻结目录。

## Q3：冻结上游的资源配置

进入 `projects/q3`：

```bash
python scripts/00_check_inputs.py --mode raw --allow-input-version-change
python -m unittest discover -s tests -v
python scripts/run_all.py --allow-input-version-change --strict --output-dir runs/reproduction
```

完整运行包含 1596 配置和重优化抽样，不是快速测试。预检与单元测试不等于完整预算扫描重算。需要输入版本开关的原因见 [版本说明](VERSIONS.md)。

## Q4：恢复原始评测后重算

进入 `projects/q4`：

```bash
python scripts/prepare_inputs.py
python scripts/00_check_inputs.py --mode raw
python -m unittest discover -s tests -v
python scripts/run_all.py --mode raw --output-dir runs/reproduction
```

解包使用标准库、校验 SHA-256，并恢复 1958 个原始 JSON（约 218 MiB）。完整运行包括 500 次 Bootstrap。不要选择旧 cache 路线；发布包中的 `results/` 是供阅读的精选结果，不是完整运行缓存。

## 怎样判断复现成功

检查运行退出状态、模块生成的审计/核验报告以及关键数值，而非仅看图是否生成。完整模型重算、保存结果核验、输入身份校验和人工/实测效度是不同层次的证据。当前发布实跑范围见 [VALIDATION.md](VALIDATION.md)。
