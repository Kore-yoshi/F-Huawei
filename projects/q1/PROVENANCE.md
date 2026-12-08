# 来源与验证

正式源码取自原工作目录 `F-Huawei-main/projQ1/code/src/q1`；选定脚本、14 个 CSV 与当前运行 `runs/reproduction` 的冻结产物按字节复制。每个原文件的相对来源、字节数和 SHA-256 记录在 [copied_files.json](provenance/copied_files.json)。这份清单用于追溯复制内容，不包括新增发布说明与发布入口。

发布增加 `predict.py`、`verify_release.py`、`prepare_mixture_data.py`、`verify_external_data.py` 与 `download_full_data.py` 入口，并重新编写 README、结果和数据说明；没有更改原评分/回归公式。下载入口从本项目 Release 取得原始压缩数据，仍使用原输入清单校验。`reference_results/` 不是完整运行目录，中间 Parquet、bootstrap 明细、人工复核模板、重复 PDF 与 ZIP 未包含。

`provenance/historical_checks/` 保存原运行的冲突核验和数据身份记录，属于历史证据；它们不代表本次重新执行逐文本评分。发布快检只覆盖明确列出的轻量闭环。

环境固定为原运行主要依赖版本；PyArrow 14.0.2 是本次可用兼容环境的版本，原 Q1 记录未锁定其精确版本。tabulate 用于完整流程报告输出。请使用独立 Python 3.12 环境，避免系统/用户目录混入不兼容的 NumPy。

发布准备检查结果见 [VALIDATION.md](VALIDATION.md)。
